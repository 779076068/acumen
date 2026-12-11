"""label.validate：标签体检（合法性校验 + 可选自动修复）。

校验规则复用 `shared.labels.validate_store`：NaN、零面积、中心越界、类别越界、整框、重复框、框数过多。
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill
from ...shared.labels import ImageLabels, LabelStore, attach_image_sizes, save_yolo, validate_store
from .convert import read_store

LEVELS = ("error", "warn", "info")


def _fix_store(store: LabelStore, *, drop_outside: bool = False) -> tuple[LabelStore, dict[str, int]]:
    """丢弃 NaN/零面积框，把越界框裁进图内；drop_outside=True 时丢弃裁后退化为零面积的完全越界框。"""
    out = LabelStore(class_map=store.class_map.copy(), format="yolo", meta=dict(store.meta))
    stats = {"boxes_dropped": 0, "boxes_clipped": 0, "images_changed": 0}
    for name, item in store.images.items():
        kept = []
        changed = False
        for d in item.detections:
            x, y, w, h = d.xywh
            if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
                stats["boxes_dropped"] += 1
                changed = True
                continue
            fixed = d.clipped()
            if drop_outside and (fixed.xywh[2] <= 1e-6 or fixed.xywh[3] <= 1e-6):
                stats["boxes_dropped"] += 1
                changed = True
                continue
            if any(abs(a - b) > 1e-9 for a, b in zip(fixed.xywh, d.xywh)):
                stats["boxes_clipped"] += 1
                changed = True
            kept.append(fixed)
        if changed:
            stats["images_changed"] += 1
        out.images[name] = ImageLabels(name, kept, item.width, item.height, item.file_name,
                                       dict(item.extra))
    return out, stats


class ValidateParams(BaseModel):
    max_boxes_per_image: int = Field(300, ge=1, le=10000, description="单图框数告警阈值")
    strict: bool = Field(False, description="true 时只要出现 error 就抛 InvalidInputError")
    auto_fix: bool = Field(False, description="尝试自动修复（丢非法框、裁越界框）并另存一份 YOLO 目录")
    drop_outside: bool = Field(False, description="auto_fix 时是否丢弃完全在画面外、裁剪后面积为 0 的框")


class LabelValidate(Skill):
    """标签合法性体检：错误/警告/提示分级，可选严格失败与自动修复。"""

    id = "label.validate"
    name = "标签体检"
    category = "label"
    summary = "校验标签（NaN/零面积/越界/类别越界/重复/框数过多），可严格失败或自动修复"
    Inputs = {
        "labels": PortSpec(type="label_set", required=True, description="待校验的标签集合"),
        "images": PortSpec(type="image_set", required=False,
                           description="图片来源（目录/清单/路径列表），用于补齐宽高"),
    }
    Outputs = {
        "issues": PortSpec(type="json", description="问题清单 [{level,image,code,message,box?}]"),
        "summary": PortSpec(type="json", description="汇总 {errors,warnings,infos,images,boxes,by_code}"),
        "valid": PortSpec(type="bool", description="是否无 error"),
    }
    Params = ValidateParams
    Tags = ["label", "validate", "audit"]
    TimeoutS = 1800

    def run(self, ctx, inputs: dict[str, Any], params: ValidateParams) -> SkillResult:  # type: ignore[override]
        src = as_path(inputs["labels"])
        # 空数据集（一张都没标）是合法输入：体检结论就是「没有标签」，不该整步失败
        store = read_store(src, "auto", allow_empty=True)
        warnings: list[str] = []
        if not store.images:
            warnings.append(f"{src} 里没有任何标签文件：这个数据集还没标注过")

        images_value = inputs.get("images")
        if images_value is not None:
            filled = attach_image_sizes(store, images_value)
            if filled:
                ctx.info(f"从图片输入补齐了 {filled} 张图的宽高")

        issues = validate_store(store, max_boxes_per_image=params.max_boxes_per_image)
        counts = {lvl: sum(1 for i in issues if i.get("level") == lvl) for lvl in LEVELS}
        by_code: dict[str, int] = {}
        for issue in issues:
            code = str(issue.get("code", "unknown"))
            by_code[code] = by_code.get(code, 0) + 1

        auto_fix_info: dict[str, Any] | None = None
        extra_artifacts = []
        if params.auto_fix:
            fixed, fix_stats = _fix_store(store, drop_outside=params.drop_outside)
            fix_dir = ctx.out_dir("labels_fixed")
            save_yolo(fixed, fix_dir)
            fix_art = ctx.save_artifact(
                fix_dir, kind="label_set", meta={"auto_fix": fix_stats}, name="labels_fixed"
            )
            auto_fix_info = {**fix_stats, "out_dir": str(fix_dir), "artifact": fix_art.path}
            extra_artifacts.append(fix_art)
            if fix_stats["boxes_dropped"] or fix_stats["boxes_clipped"]:
                ctx.info(
                    f"自动修复：丢弃 {fix_stats['boxes_dropped']} 框，裁剪 {fix_stats['boxes_clipped']} 框"
                )
            else:
                ctx.info("自动修复：没有发现可修复的问题")

        summary: dict[str, Any] = {
            "source": str(src),
            "images": len(store.images),
            "boxes": store.total_boxes(),
            "errors": counts["error"],
            "warnings": counts["warn"],
            "infos": counts["info"],
            "by_code": dict(sorted(by_code.items(), key=lambda kv: (-kv[1], kv[0]))),
            "max_boxes_per_image": params.max_boxes_per_image,
            "strict": params.strict,
            "auto_fix": auto_fix_info,
            "classes": store.class_map.names,
        }
        valid = counts["error"] == 0

        if not valid:
            head = "；".join(
                f"{i.get('image')}:{i.get('code')}" for i in [x for x in issues if x.get("level") == "error"][:5]
            )
            msg = f"标签体检发现 {counts['error']} 个 error。前 5 条：{head}"
            if params.strict:
                raise InvalidInputError(msg)
            ctx.warn(msg)
        elif counts["warn"]:
            ctx.warn(f"标签体检有 {counts['warn']} 个 warning（无 error）")
        else:
            ctx.info("标签体检通过：未发现问题")

        return SkillResult(
            outputs={"issues": issues, "summary": summary, "valid": valid},
            metrics={
                "errors": float(counts["error"]),
                "warnings": float(counts["warn"]),
                "infos": float(counts["info"]),
                "images": float(len(store.images)),
                "boxes": float(store.total_boxes()),
            },
            artifacts=extra_artifacts,
            message=(
                f"{len(store.images)} 图 / {store.total_boxes()} 框："
                f"{counts['error']} error / {counts['warn']} warn / {counts['info']} info"
            ),
            warnings=warnings,
        )


SKILLS = [LabelValidate]
