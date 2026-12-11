"""label.merge：多源标签合并（人工 + 自动，或两个标注批次）。

按**类别名**对齐（避免 class id 错位），策略：
- `union`：全量合并，secondary 中与已有同类框 IoU ≥ dedupe_iou 的重复框丢弃；
- `primary_wins`：以 primary 为权威，secondary 与 primary 同类重叠的框丢弃，其余补入；
- `secondary_wins`：反向，以 secondary 为权威。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill
from ...shared.geometry import iou, weighted_boxes_fusion
from ...shared.labels import ClassMap, Detection, ImageLabels, LabelStore, save_yolo
from .convert import read_store


class MergeParams(BaseModel):
    strategy: Literal["union", "primary_wins", "secondary_wins", "wbf"] = Field(
        "union", description="合并策略：union / primary_wins / secondary_wins / wbf（加权框融合）"
    )
    dedupe_iou: float = Field(0.9, ge=0.0, le=1.0, description="同类框去重/融合 IoU 阈值；0 表示不去重")
    classes: list[str] | None = Field(None, description="只合并这些类别（按类名）；None 表示全部")
    class_agnostic_override: bool = Field(
        False, description="primary_wins/secondary_wins 时是否跨类别抑制权威框同位置的次级框"
    )
    primary_weight: float = Field(1.0, gt=0.0, le=10.0, description="wbf 模式下的主源权重")
    secondary_weight: float = Field(1.0, gt=0.0, le=10.0, description="wbf 模式下的次源权重")


def _remap(det: Detection, src: ClassMap, dst: ClassMap) -> Detection:
    name = src.name_of(det.class_id)
    return Detection(dst.id_of(name, create=True), det.xywh, det.score, name, dict(det.attrs))


def _merge(
    primary: LabelStore,
    secondary: LabelStore,
    strategy: str,
    dedupe_iou: float,
    *,
    class_agnostic_override: bool = False,
    primary_weight: float = 1.0,
    secondary_weight: float = 1.0,
) -> tuple[LabelStore, dict[str, Any]]:
    if strategy == "wbf":
        out = LabelStore(class_map=primary.class_map.copy(), format="yolo", meta=dict(primary.meta))
        for cname in secondary.class_map.names:
            out.class_map.id_of(cname, create=True)
        all_names = sorted(set(primary.images) | set(secondary.images))
        wbf_iou = dedupe_iou if dedupe_iou > 0 else 0.55
        images_added = len(set(secondary.images) - set(primary.images))
        consensus = 0
        single_source = 0
        raw_total = 0
        disagreements: list[dict[str, Any]] = []
        for name in all_names:
            p_item = primary.images.get(name)
            s_item = secondary.images.get(name)
            ref = p_item or s_item
            assert ref is not None
            p_dets = [_remap(d, primary.class_map, out.class_map) for d in (p_item.detections if p_item else [])]
            s_dets = [_remap(d, secondary.class_map, out.class_map) for d in (s_item.detections if s_item else [])]
            raw_total += len(p_dets) + len(s_dets)
            fused = weighted_boxes_fusion(
                [
                    [(d.class_id, d.xywh, 1.0 if d.score is None else d.score) for d in p_dets],
                    [(d.class_id, d.xywh, 1.0 if d.score is None else d.score) for d in s_dets],
                ],
                iou_threshold=wbf_iou,
                weights=[primary_weight, secondary_weight],
            )
            dets_out: list[Detection] = []
            for cid, box, score, support in fused:
                if support >= 2:
                    consensus += 1
                else:
                    single_source += 1
                dets_out.append(Detection(cid, box, score, out.class_map.name_of(cid), {"support": support}))
            if p_dets and s_dets and single_source and len(disagreements) < 50:
                p_only = sum(1 for d in p_dets if not any(iou(d.xywh, sd.xywh) >= wbf_iou and d.class_id == sd.class_id for sd in s_dets))
                s_only = sum(1 for d in s_dets if not any(iou(d.xywh, pd.xywh) >= wbf_iou and d.class_id == pd.class_id for pd in p_dets))
                if p_only or s_only:
                    disagreements.append({"image": name, "primary_only": p_only, "secondary_only": s_only})
            out.images[name] = ImageLabels(name, dets_out, ref.width, ref.height, ref.file_name, dict(ref.extra))
        total_out = out.total_boxes()
        return out, {
            "boxes_added": max(0, total_out - primary.total_boxes()),
            "boxes_dropped": max(0, raw_total - total_out),
            "images_added": images_added,
            "consensus_boxes": consensus,
            "single_source_boxes": single_source,
            "disagreements": disagreements,
        }

    if strategy == "secondary_wins":
        base, extra = secondary, primary
    else:
        base, extra = primary, secondary

    out = LabelStore(class_map=base.class_map.copy(), format="yolo", meta=dict(base.meta))
    for name, item in base.images.items():
        out.images[name] = ImageLabels(
            name,
            [_remap(d, base.class_map, out.class_map) for d in item.detections],
            item.width, item.height, item.file_name, dict(item.extra),
        )

    added = 0
    dropped = 0
    images_added = 0
    for name, item in extra.images.items():
        target = out.images.get(name)
        if target is None:
            target = ImageLabels(name, [], item.width, item.height, item.file_name, dict(item.extra))
            out.images[name] = target
            images_added += 1
        reference = list(target.detections)  # 权威源（primary/secondary）已有的框
        pool = reference if strategy != "union" else target.detections
        # 按置信度降序合入，避免低分框先占坑抑制高分框
        ordered_extra = sorted(
            item.detections,
            key=lambda d: -(1.0 if d.score is None else float(d.score)),
        )
        for det in ordered_extra:
            cand = _remap(det, extra.class_map, out.class_map)
            if dedupe_iou > 0:
                if strategy != "union" and class_agnostic_override and any(
                    iou(cand.xywh, ex.xywh) >= dedupe_iou for ex in reference
                ):
                    dropped += 1
                    continue
                if any(
                    cand.class_id == ex.class_id and iou(cand.xywh, ex.xywh) >= dedupe_iou
                    for ex in pool
                ):
                    dropped += 1
                    continue
            target.detections.append(cand)
            added += 1
    return out, {"boxes_added": added, "boxes_dropped": dropped, "images_added": images_added}


class LabelMerge(Skill):
    """把人工标注与自动标注（或两个批次）按类名对齐后合并。"""

    id = "label.merge"
    name = "多源标签合并"
    category = "label"
    summary = "按类名对齐合并两份标签，支持去重与 primary/secondary 优先策略"
    Inputs = {
        "primary": PortSpec(type="label_set", required=True, description="主标签集合（权威源）"),
        "secondary": PortSpec(type="label_set", required=True, description="待合并的标签集合"),
    }
    Outputs = {
        "labels": PortSpec(type="label_set", description="合并后的 YOLO 标签集合"),
        "summary": PortSpec(type="json", description="合并统计：新增/去重/保留、逐类明细"),
    }
    Params = MergeParams
    Tags = ["label", "merge", "ensemble"]
    TimeoutS = 1800

    def run(self, ctx, inputs: dict[str, Any], params: MergeParams) -> SkillResult:  # type: ignore[override]
        # 允许单侧为空（自动标注一张没出也是常态），但两侧都空就没意义了
        primary = read_store(as_path(inputs["primary"]), allow_empty=True)
        secondary = read_store(as_path(inputs["secondary"]), allow_empty=True)
        if not primary.images and not secondary.images:
            raise InvalidInputError("primary 与 secondary 都是空标签，无法合并")
        warnings: list[str] = []
        if not secondary.images:
            warnings.append("secondary 为空：结果等同于 primary")
        elif not primary.images:
            warnings.append("primary 为空：结果等同于 secondary")

        if params.classes:
            keep = set(params.classes)
            for src_name, store in (("primary", primary), ("secondary", secondary)):
                present = [n for n in store.class_map.names if n in keep]
                if not present:
                    warnings.append(f"{src_name} 里没有指定类别：{', '.join(sorted(keep))}")
            primary = primary.filter(classes=params.classes)
            secondary = secondary.filter(classes=params.classes)

        merged, counters = _merge(
            primary,
            secondary,
            params.strategy,
            params.dedupe_iou,
            class_agnostic_override=params.class_agnostic_override,
            primary_weight=params.primary_weight,
            secondary_weight=params.secondary_weight,
        )

        per_class: dict[str, dict[str, int]] = {}
        for label, store in (("primary", primary), ("secondary", secondary), ("merged", merged)):
            for cname, n in store.class_counts().items():
                per_class.setdefault(cname, {"primary": 0, "secondary": 0, "merged": 0})[label] = n

        unmatched = len(set(primary.images) ^ set(secondary.images))
        if unmatched:
            warnings.append(f"{unmatched} 张图只出现在其中一个来源（已保留，不丢数据）")

        out_dir = ctx.out_dir("labels")
        save_yolo(merged, out_dir, write_classes=True)
        art = ctx.save_artifact(
            out_dir,
            kind="label_set",
            meta={
                "strategy": params.strategy,
                "images": len(merged.images),
                "boxes": merged.total_boxes(),
                "classes": merged.class_map.names,
            },
            name="labels_merged",
        )

        summary = {
            "strategy": params.strategy,
            "dedupe_iou": params.dedupe_iou,
            "classes_filter": params.classes,
            "images_primary": len(primary.images),
            "images_secondary": len(secondary.images),
            "images_merged": len(merged.images),
            "images_added": counters["images_added"],
            "boxes_primary": primary.total_boxes(),
            "boxes_secondary": secondary.total_boxes(),
            "boxes_added": counters["boxes_added"],
            "boxes_dropped": counters["boxes_dropped"],
            "boxes_total": merged.total_boxes(),
            "classes": merged.class_map.names,
            "by_class": dict(sorted(per_class.items(),
                                    key=lambda kv: (-kv[1]["merged"], kv[0]))),
            "consensus_boxes": counters.get("consensus_boxes"),
            "single_source_boxes": counters.get("single_source_boxes"),
            "disagreements": counters.get("disagreements") or [],
            "warnings": warnings,
        }
        ctx.info(
            f"合并完成（{params.strategy}）：+{counters['boxes_added']} 框，"
            f"去重 {counters['boxes_dropped']} 框，共 {merged.total_boxes()} 框"
        )
        return SkillResult(
            outputs={"labels": art, "summary": summary},
            metrics={
                "images": float(len(merged.images)),
                "boxes_added": float(counters["boxes_added"]),
                "boxes_dropped": float(counters["boxes_dropped"]),
                "boxes_total": float(merged.total_boxes()),
            },
            message=(
                f"{params.strategy}：{len(merged.images)} 图 / {merged.total_boxes()} 框"
                f"（+{counters['boxes_added']} / -{counters['boxes_dropped']}）"
            ),
            warnings=warnings,
        )


SKILLS = [LabelMerge]
