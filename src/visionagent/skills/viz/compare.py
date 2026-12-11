"""viz.compare —— 两份标签对比（人工 vs 自动、A 版 vs B 版）。

匹配规则：**同类**、IoU ≥ 阈值、贪心（按 IoU 降序一对一）。类别按名称比较，
避免两个标签集合的 class id 编排不同导致错配。
"""

from __future__ import annotations

import csv
import math
from typing import Any

from pydantic import BaseModel, Field, field_validator

from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.skill import Skill
from ...shared.geometry import iou
from ...shared.images import open_rgb, save_image
from ...shared.labels import Detection, LabelStore
from .overlay import StemIndex, fit_max_side, load_label_store, resolve_image_list, safe_stem


# --------------------------------------------------------------------------- #
# 匹配与绘制
# --------------------------------------------------------------------------- #
def _class_name(store: LabelStore, det: Detection) -> str:
    return det.class_name or store.class_map.name_of(det.class_id)


def match_detections(
    dets_a: list[Detection],
    dets_b: list[Detection],
    store_a: LabelStore,
    store_b: LabelStore,
    iou_threshold: float,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """同类贪心匹配，返回 (matches[(ia, ib, iou)], only_a 索引, only_b 索引)。"""
    names_a = [_class_name(store_a, d) for d in dets_a]
    names_b = [_class_name(store_b, d) for d in dets_b]
    candidates: list[tuple[float, int, int]] = []
    for ia, da in enumerate(dets_a):
        for ib, db in enumerate(dets_b):
            if names_a[ia] != names_b[ib]:
                continue
            value = iou(da.xywh, db.xywh)
            if value >= iou_threshold:
                candidates.append((value, ia, ib))
    candidates.sort(key=lambda t: (-t[0], t[1], t[2]))

    used_a: set[int] = set()
    used_b: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for value, ia, ib in candidates:
        if ia in used_a or ib in used_b:
            continue
        used_a.add(ia)
        used_b.add(ib)
        matches.append((ia, ib, value))
    only_a = [i for i in range(len(dets_a)) if i not in used_a]
    only_b = [i for i in range(len(dets_b)) if i not in used_b]
    return matches, only_a, only_b


def _dash_line(draw, x1, y1, x2, y2, color, width: int, dash: int = 10, gap: int = 7) -> None:
    length = math.hypot(x2 - x1, y2 - y1)
    if length <= 0:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    pos = 0.0
    while pos < length:
        end = min(pos + dash, length)
        draw.line(
            [(x1 + ux * pos, y1 + uy * pos), (x1 + ux * end, y1 + uy * end)],
            fill=color,
            width=width,
        )
        pos = end + gap


def _dashed_rect(draw, box, color, width: int) -> None:
    x1, y1, x2, y2 = box
    _dash_line(draw, x1, y1, x2, y1, color, width)
    _dash_line(draw, x2, y1, x2, y2, color, width)
    _dash_line(draw, x2, y2, x1, y2, color, width)
    _dash_line(draw, x1, y2, x1, y1, color, width)


def _draw_pair(img, dets_a, dets_b, color_a, color_b):
    """A 用实线、B 用虚线（粗细 + 线型双重视觉区分）。"""
    from PIL import ImageDraw

    draw = ImageDraw.Draw(img)
    w, h = img.size
    thick = max(2, round(min(w, h) / 320))
    for det in dets_b:
        _dashed_rect(draw, det.pixel_xyxy(w, h), tuple(color_b), max(1, thick - 1))
    for det in dets_a:
        x1, y1, x2, y2 = det.pixel_xyxy(w, h)
        draw.rectangle([x1, y1, x2, y2], outline=tuple(color_a), width=thick)
    return img


def _banner(img, text: str):
    """顶部信息条：优先用 ``shared.draw.draw_banner``，异常时本地兜底。

    shared.draw.draw_banner 目前用 ``img.__class__.new(...)`` 构造图层，而 PIL 的
    ``Image.new`` 是模块级函数、并非 Image 类方法，因此在该环境下会抛
    AttributeError。这里做一次降级，保证对比图始终带 banner（待 shared 修复后自动走回）。
    """
    try:
        from ...shared.draw import draw_banner

        return draw_banner(img, text)
    except Exception:  # noqa: BLE001 - 装饰性元素，绝不因此让整张图失败
        from PIL import Image, ImageDraw

        from ...shared.draw import get_font

        base = img.convert("RGBA")
        layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        font = get_font(max(12, round(min(base.size) / 38)))
        try:
            box = draw.textbbox((0, 0), text, font=font)
            text_h = box[3] - box[1]
        except Exception:  # pragma: no cover
            text_h = int(getattr(font, "size", 14))
        draw.rectangle([0, 0, base.size[0], text_h + 10], fill=(0, 0, 0, 170))
        draw.text((6, 4), text, fill=(255, 255, 255, 255), font=font)
        return Image.alpha_composite(base, layer).convert("RGB")


# --------------------------------------------------------------------------- #
# Skill
# --------------------------------------------------------------------------- #
class CompareParams(BaseModel):
    iou_threshold: float = Field(0.5, ge=0.0, le=1.0, description="同类框匹配的 IoU 阈值")
    max_images: int = Field(100, ge=1, le=5000, description="最多对比多少张图片")
    color_a: list[int] = Field(default_factory=lambda: [255, 59, 48], description="A（真值）颜色 RGB")
    color_b: list[int] = Field(default_factory=lambda: [0, 122, 255], description="B（待评）颜色 RGB")
    only_diff: bool = Field(True, description="只输出存在差异的对比图")
    max_side: int = Field(1600, ge=0, le=8000, description="对比图长边上限（0 表示不缩放）")

    @field_validator("color_a", "color_b")
    @classmethod
    def _check_color(cls, v: list[int]) -> list[int]:
        if len(v) != 3:
            raise ValueError("颜色必须是 [R, G, B] 三个分量")
        out = []
        for c in v:
            try:
                n = int(c)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"颜色分量必须是整数：{c!r}") from exc
            if not 0 <= n <= 255:
                raise ValueError(f"颜色分量必须在 0..255：{n}")
            out.append(n)
        return out


class VizCompare(Skill):
    """以 A 为真值对比 B：同类贪心 IoU 匹配，输出双色对比图与 precision/recall 近似值。

    红色实线 = A，蓝色虚线 = B，顶部 banner 给出 ``A:x B:y matched:z``。
    以 A 为真值时：recall ≈ matched/|A|，precision ≈ matched/|B|（不含未标注图片的
    漏检惩罚，因此是"近似值"）。
    """

    id = "viz.compare"
    name = "标签对比（A vs B）"
    category = "viz"
    summary = "同类 IoU 贪心匹配两份标签，输出双色对比图与 precision/recall 近似值"
    Inputs = {
        "images": PortSpec(type="image_set", required=True,
                           description="图片目录 / 图片路径列表 / dataset.scan 输出"),
        "labels_a": PortSpec(type="label_set", required=True, description="标签 A（作为真值，实线）"),
        "labels_b": PortSpec(type="label_set", required=True, description="标签 B（待评估，虚线）"),
    }
    Outputs = {
        "images": PortSpec(type="image_dir", description="双色对比图目录"),
        "stats": PortSpec(type="json", description="总体 precision/recall 与逐类统计"),
        "diff_table": PortSpec(type="table", description="逐图差异表"),
    }
    Params = CompareParams
    Tags = ["viz", "compare", "audit"]
    TimeoutS = 1800

    def run(self, ctx, inputs: dict[str, Any], params: CompareParams) -> SkillResult:
        store_a = load_label_store(inputs.get("labels_a"), required=True, ctx=ctx)
        store_b = load_label_store(inputs.get("labels_b"), required=True, ctx=ctx)
        index_a, index_b = StemIndex(store_a), StemIndex(store_b)

        files = resolve_image_list(inputs["images"])
        if not files:
            ctx.warn("图片输入为空，未产出对比图")
        if len(files) > params.max_images:
            ctx.info(f"共 {len(files)} 张图片，按 max_images={params.max_images} 截断")
            files = files[: params.max_images]

        out_dir = ctx.out_dir("compare")
        used: dict[str, int] = {}
        diff_table: list[dict[str, Any]] = []
        per_class: dict[str, dict[str, int]] = {}
        totals = {"a": 0, "b": 0, "matched": 0, "only_a": 0, "only_b": 0}
        iou_sum = 0.0
        rendered = 0
        failed = 0
        total = len(files)

        for i, src in enumerate(files, 1):
            ctx.check_cancel()
            dets_a = index_a.detections(src.stem)
            dets_b = index_b.detections(src.stem)
            matches, only_a, only_b = match_detections(
                dets_a, dets_b, store_a, store_b, params.iou_threshold
            )
            totals["a"] += len(dets_a)
            totals["b"] += len(dets_b)
            totals["matched"] += len(matches)
            totals["only_a"] += len(only_a)
            totals["only_b"] += len(only_b)
            iou_sum += sum(m[2] for m in matches)

            names_a = [_class_name(store_a, d) for d in dets_a]
            names_b = [_class_name(store_b, d) for d in dets_b]
            bucket = per_class
            for n in names_a + names_b:
                bucket.setdefault(n, {"a": 0, "b": 0, "matched": 0, "only_a": 0, "only_b": 0})
            for n in names_a:
                bucket[n]["a"] += 1
            for n in names_b:
                bucket[n]["b"] += 1
            for ia, _, _ in matches:
                bucket[names_a[ia]]["matched"] += 1
            for ia in only_a:
                bucket[names_a[ia]]["only_a"] += 1
            for ib in only_b:
                bucket[names_b[ib]]["only_b"] += 1

            diff_table.append({
                "image": src.name,
                "only_a": len(only_a),
                "only_b": len(only_b),
                "matched": len(matches),
            })

            has_diff = bool(only_a or only_b)
            if has_diff or not params.only_diff:
                target = out_dir / f"{safe_stem(src.name, used)}.jpg"
                try:
                    img = fit_max_side(open_rgb(src), params.max_side)
                    _draw_pair(img, dets_a, dets_b, params.color_a, params.color_b)
                    banner = f"A:{len(dets_a)} B:{len(dets_b)} matched:{len(matches)}"
                    img = _banner(img, banner)
                    save_image(img, target)
                    rendered += 1
                except Exception as exc:  # noqa: BLE001 - 单张失败不中断
                    failed += 1
                    ctx.warn(f"对比图渲染失败 {src.name}：{exc}")
                    try:
                        target.unlink()
                    except OSError:
                        pass
            if total and (i % 20 == 0 or i == total):
                ctx.progress(i, total, "标签对比")

        boxes_a, boxes_b, matched = totals["a"], totals["b"], totals["matched"]
        precision = round(matched / boxes_b, 4) if boxes_b else 0.0
        recall = round(matched / boxes_a, 4) if boxes_a else 0.0
        f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) else 0.0
        stats = {
            **totals,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "mean_iou": round(iou_sum / matched, 4) if matched else 0.0,
            "iou_threshold": params.iou_threshold,
            "images_compared": len(files),
            "images_with_diff": sum(1 for r in diff_table if r["only_a"] or r["only_b"]),
            "images_rendered": rendered,
            "failed": failed,
            "per_class": {k: dict(v) for k, v in sorted(per_class.items())},
        }

        art = ctx.save_artifact(out_dir, kind="image_dir",
                                meta={"rendered": rendered, "images": len(files)})
        stats_art = ctx.save_json("stats.json", stats)
        csv_path = ctx.out_dir() / "diff_table.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "only_a", "only_b", "matched"])
            writer.writeheader()
            writer.writerows(diff_table)
        csv_art = ctx.save_artifact(csv_path, kind="file", meta={"rows": len(diff_table)})

        ctx.info(
            f"对比 {len(files)} 张：A={boxes_a} B={boxes_b} matched={matched} "
            f"precision={precision} recall={recall}"
        )
        return SkillResult(
            outputs={"images": art, "stats": stats, "diff_table": diff_table},
            metrics={
                "matched": float(matched),
                "only_a": float(totals["only_a"]),
                "only_b": float(totals["only_b"]),
                "precision": float(precision),
                "recall": float(recall),
            },
            artifacts=[stats_art, csv_art],
            message=f"对比 {len(files)} 张：matched {matched}，precision {precision}，recall {recall}",
        )


SKILLS = [VizCompare]
