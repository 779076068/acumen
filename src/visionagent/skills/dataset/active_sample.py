"""dataset.active_sample：主动学习难例采样（不确定性 + 稀有类加权 + 跨模型分歧 + 视觉多样性）。

用于构建视觉数据闭环：从大批预标注结果中挑出**最值得人工复核或 VLM 精标**的 Top-K 样本，
避免把标注人力浪费在简单样本和连拍重复帧上。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill
from ...shared.geometry import iou
from ...shared.images import resolve_images
from ...shared.labels import LabelStore, load_labels
from .dedupe import compute_dhash, hamming_distance


def _image_uncertainty(dets: list[Any], empty_penalty: float) -> float:
    """单图不确定性分（0~1，越高越不确定）。"""
    if not dets:
        return empty_penalty
    scores = [float(d.score) for d in dets if d.score is not None]
    if not scores:
        # 无置信度时退化为中等不确定性（鼓励结合分歧/稀有类筛选）
        return 0.5
    # 置信度越接近 0.5 或越低，不确定性越高；混合最低分与平均分
    min_unc = 1.0 - min(scores)
    mean_unc = sum(1.0 - s for s in scores) / len(scores)
    margin_unc = max(1.0 - abs(s - 0.5) * 2.0 for s in scores)
    return min(1.0, 0.5 * min_unc + 0.3 * mean_unc + 0.2 * margin_unc)


def _committee_disagreement(dets_a: list[Any], dets_b: list[Any], match_iou: float = 0.5) -> float:
    """两模型预测集合的分歧度（0~1，1=完全不一致，0=完全一致）。"""
    if not dets_a and not dets_b:
        return 0.0
    if not dets_a or not dets_b:
        return 1.0
    matched = 0
    used_b: set[int] = set()
    for da in dets_a:
        best_j = -1
        best_v = -1.0
        for j, db in enumerate(dets_b):
            if j in used_b or da.class_id != db.class_id:
                continue
            val = iou(da.xywh, db.xywh)
            if val >= match_iou and val > best_v:
                best_v = val
                best_j = j
        if best_j >= 0:
            used_b.add(best_j)
            matched += 1
    denom = len(dets_a) + len(dets_b) - matched
    return 1.0 - (matched / float(denom)) if denom > 0 else 0.0


class ActiveSampleParams(BaseModel):
    top_k: int = Field(50, ge=1, le=10000, description="选出多少张最值得复核的难例图片")
    empty_penalty: float = Field(0.65, ge=0.0, le=1.0, description="空检测图片的不确定性基准分（防漏标）")
    rare_class_weight: float = Field(0.25, ge=0.0, le=1.0, description="稀有类别加权系数")
    disagreement_weight: float = Field(0.35, ge=0.0, le=1.0, description="提供双模型预测时的分歧加权系数")
    diversity_hamming: int = Field(
        6, ge=0, le=32, description="视觉多样性去重阈值（dHash 汉明距离 <= 该值的相似图跳过；0=关闭）"
    )


class DatasetActiveSample(Skill):
    """主动学习难例采样：按不确定性、稀有类、跨模型分歧与多样性挑出最值得标注的图片。"""

    id = "dataset.active_sample"
    name = "主动学习难例采样"
    category = "dataset"
    summary = "按预测不确定性、稀有类别、双模型分歧与视觉多样性挑出最值得人工复核的 Top-K 图片"
    Inputs = {
        "pred": PortSpec(type="label_set", required=True, description="主模型预测标签集合"),
        "pred_alt": PortSpec(type="label_set", required=False, description="可选第二模型预测（用于计算委员会分歧）"),
        "images": PortSpec(type="image_set", required=False, description="图片目录/清单（用于视觉多样性去重与补全路径）"),
    }
    Outputs = {
        "selected": PortSpec(type="table", description="按优先级降序排列的难例清单"),
        "summary": PortSpec(type="json", description="采样统计与得分分布"),
    }
    Params = ActiveSampleParams
    Tags = ["dataset", "active-learning", "sampling", "curation"]
    TimeoutS = 1800

    def run(self, ctx, inputs: dict[str, Any], params: ActiveSampleParams) -> SkillResult:  # type: ignore[override]
        pred_store: LabelStore = load_labels(as_path(inputs["pred"]), "auto")
        if not pred_store.images:
            raise InvalidInputError("pred 标签集合为空，无法做主动学习采样")

        alt_store: LabelStore | None = None
        if inputs.get("pred_alt") is not None:
            alt_store = load_labels(as_path(inputs["pred_alt"]), "auto")

        by_stem: dict[str, Path] = {}
        if inputs.get("images") is not None:
            for p in resolve_images(inputs["images"]):
                by_stem.setdefault(p.stem, p)

        # 统计类别频次，用于稀有类加权（越稀有的类权重越接近 1）
        class_counts: dict[int, int] = {}
        for item in pred_store.images.values():
            for d in item.detections:
                class_counts[d.class_id] = class_counts.get(d.class_id, 0) + 1
        max_cnt = max(class_counts.values()) if class_counts else 1

        candidates: list[dict[str, Any]] = []
        all_names = sorted(set(pred_store.images) | (set(alt_store.images) if alt_store else set()))
        for name in all_names:
            p_item = pred_store.images.get(name)
            dets = list(p_item.detections) if p_item else []
            unc = _image_uncertainty(dets, params.empty_penalty)

            if dets and max_cnt > 1:
                rare = max(
                    1.0 - math.log1p(class_counts.get(d.class_id, 0)) / math.log1p(max_cnt)
                    for d in dets
                )
            else:
                rare = 0.0

            dis = 0.0
            if alt_store is not None:
                a_item = alt_store.images.get(name)
                alt_dets = list(a_item.detections) if a_item else []
                dis = _committee_disagreement(dets, alt_dets)

            w_dis = params.disagreement_weight if alt_store is not None else 0.0
            w_rare = params.rare_class_weight
            w_unc = max(0.1, 1.0 - w_rare - w_dis)
            priority = (w_unc * unc + w_rare * rare + w_dis * dis) / (w_unc + w_rare + w_dis)

            img_path = by_stem.get(Path(name).stem)
            min_score = min((float(d.score) for d in dets if d.score is not None), default=None)
            candidates.append({
                "image": name,
                "path": str(img_path) if img_path else "",
                "boxes": len(dets),
                "min_score": round(min_score, 4) if min_score is not None else None,
                "uncertainty": round(unc, 4),
                "rare_boost": round(rare, 4),
                "disagreement": round(dis, 4),
                "priority": round(priority, 4),
            })

        candidates.sort(key=lambda r: (-r["priority"], r["image"]))

        selected: list[dict[str, Any]] = []
        selected_hashes: list[int] = []
        skipped_similar = 0
        for cand in candidates:
            if len(selected) >= params.top_k:
                break
            if params.diversity_hamming > 0 and cand["path"]:
                try:
                    h = compute_dhash(Path(cand["path"]))
                    if any(hamming_distance(h, prev) <= params.diversity_hamming for prev in selected_hashes):
                        skipped_similar += 1
                        continue
                    selected_hashes.append(h)
                except Exception:  # noqa: BLE001
                    pass
            selected.append(cand)

        summary = {
            "total_candidates": len(candidates),
            "selected": len(selected),
            "top_k": params.top_k,
            "skipped_similar": skipped_similar,
            "used_committee": alt_store is not None,
            "mean_priority": round(sum(r["priority"] for r in selected) / max(1, len(selected)), 4),
            "empty_selected": sum(1 for r in selected if r["boxes"] == 0),
        }
        ctx.save_json("selected.json", selected, kind="table")
        ctx.save_json("summary.json", summary)
        ctx.info(
            f"主动学习采样完成：从 {len(candidates)} 图中选出 {len(selected)} 张优先复核"
            + (f"（跳过 {skipped_similar} 张近重复帧）" if skipped_similar else "")
        )
        return SkillResult(
            outputs={"selected": selected, "summary": summary},
            metrics={
                "total_candidates": float(len(candidates)),
                "selected": float(len(selected)),
                "skipped_similar": float(skipped_similar),
                "mean_priority": float(summary["mean_priority"]),
            },
            message=f"已挑出 {len(selected)}/{len(candidates)} 张高价值难例（均分 {summary['mean_priority']:.3f}）",
        )


SKILLS = [DatasetActiveSample]
