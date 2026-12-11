"""viz.histogram —— 类别分布横向条形图（纯 PIL，深色背景 + 中文）。

只依赖 Pillow：无 matplotlib 也能出图；字体走 ``shared.draw.get_font``（优先微软雅黑）。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.skill import Skill
from ...shared.draw import PALETTE, get_font
from ...shared.images import save_image
from .overlay import load_label_store

_BG = (18, 20, 24)
_INK = (232, 234, 240)
_MUTED = (140, 145, 155)
_GRID = (44, 47, 54)


def _font_size(font, fallback: int) -> int:
    return int(getattr(font, "size", fallback))


def _text_width(draw, text: str, font) -> float:
    try:
        return float(draw.textlength(text, font=font))
    except Exception:  # noqa: BLE001
        try:
            box = draw.textbbox((0, 0), text, font=font)
            return float(box[2] - box[0])
        except Exception:  # pragma: no cover
            return float(len(text) * 7)


def _fit_text(draw, text: str, font, max_w: float) -> str:
    if not text or _text_width(draw, text, font) <= max_w:
        return text
    ellipsis = "…"
    s = text
    while s and _text_width(draw, s + ellipsis, font) > max_w:
        s = s[:-1]
    return (s + ellipsis) if s else ""


def _draw_chart(
    items: list[tuple[str, int]],
    total: int,
    *,
    width: int,
    height: int,
    title: str,
    normalize: bool,
    images: int,
    classes_total: int,
):
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(canvas)
    title_font = get_font(max(16, min(28, width // 36)))
    sub_font = get_font(max(11, min(15, width // 72)))
    name_font = get_font(max(11, min(17, width // 62)))
    val_font = get_font(max(10, min(16, width // 68)))

    draw.text((16, 12), title or "类别分布", fill=_INK, font=title_font)
    subtitle = f"{images} 张图片 · {total} 个框 · {classes_total} 个类别"
    sub_y = 12 + _font_size(title_font, 24) + 4
    draw.text((17, sub_y), subtitle, fill=_MUTED, font=sub_font)

    top = max(sub_y + _font_size(sub_font, 13) + 18, 64)
    bottom = 26
    left = max(120, min(int(width * 0.24), 300))
    right = max(96, min(int(width * 0.16), 180))
    bar_area = width - left - right

    if not items:
        f = get_font(18)
        msg = "（没有可统计的标签数据）"
        tw = _text_width(draw, msg, f)
        draw.text(((width - tw) / 2, (height - 24) / 2), msg, fill=_MUTED, font=f)
        return canvas

    slot = max(12.0, (height - top - bottom) / len(items))
    bar_h = max(6, min(30, slot * 0.62))
    max_val = max(c for _, c in items)
    scale = (total if normalize and total else max_val) or 1

    for k in range(5):
        x = left + bar_area * k / 4
        draw.line([(x, top - 8), (x, height - bottom + 4)], fill=_GRID, width=1)

    for i, (name, count) in enumerate(items):
        cy = top + slot * i + slot / 2
        y0 = cy - bar_h / 2
        ratio = (count / scale) if scale else 0.0
        bar_w = max(2.0, bar_area * min(1.0, ratio))
        color = (110, 114, 122) if name.startswith("其他（") else PALETTE[i % len(PALETTE)]
        draw.rounded_rectangle([left, y0, left + bar_w, y0 + bar_h], radius=3, fill=color)

        label = _fit_text(draw, name, name_font, left - 22)
        draw.text((left - 10 - _text_width(draw, label, name_font), cy - name_font.size / 2 - 1),
                  label, fill=_INK, font=name_font)
        pct = (count / total * 100) if total else 0.0
        value = f"{count}（{pct:.1f}%）"
        draw.text((left + bar_w + 8, cy - val_font.size / 2 - 1), value, fill=_MUTED, font=val_font)
    return canvas


class HistogramParams(BaseModel):
    top_k: int = Field(15, ge=1, le=100, description="最多展示多少个类别")
    normalize: bool = Field(False, description="按占比归一化（条形长度以总量为满格）")
    width: int = Field(900, ge=320, le=4000, description="图宽（像素）")
    height: int = Field(420, ge=240, le=4000, description="图高（像素）")
    title: str = Field("类别分布", description="图表标题")


class VizHistogram(Skill):
    """统计标签类别分布并画成横向条形图（含数值与占比标注）。"""

    id = "viz.histogram"
    name = "类别分布图"
    category = "viz"
    summary = "统计各类别框数与占比，用 PIL 画深色横向条形图"
    Inputs = {
        "labels": PortSpec(type="label_set", required=True,
                           description="标签目录/文件（YOLO/COCO/LabelMe/CSV）"),
    }
    Outputs = {
        "chart": PortSpec(type="image", description="类别分布图（png）"),
        "stats": PortSpec(type="json", description="类别计数与占比"),
    }
    Params = HistogramParams
    Tags = ["viz", "chart", "statistics"]
    TimeoutS = 300

    def run(self, ctx, inputs: dict[str, Any], params: HistogramParams) -> SkillResult:
        store = load_label_store(inputs.get("labels"), required=True, ctx=ctx)
        counts = store.class_counts()
        total = sum(counts.values())
        images = len(store)
        ctx.check_cancel()

        items = list(counts.items())[: params.top_k]
        rest = list(counts.items())[params.top_k:]
        if rest:
            items.append((f"其他（{len(rest)} 类）", sum(c for _, c in rest)))

        chart = _draw_chart(
            items,
            total,
            width=params.width,
            height=params.height,
            title=params.title,
            normalize=params.normalize,
            images=images,
            classes_total=len(counts),
        )
        chart_path = ctx.out_dir() / "class_histogram.png"
        save_image(chart, chart_path)

        stats = {
            "total_boxes": total,
            "images": images,
            "classes_present": len(counts),
            "class_counts": counts,
            "class_ratios": (
                {k: round(v / total, 6) for k, v in counts.items()} if total else {}
            ),
            "chart_items": [
                {"name": n, "count": c, "ratio": round(c / total, 6) if total else 0.0}
                for n, c in items
            ],
            "top_k": params.top_k,
            "normalize": params.normalize,
            "title": params.title,
            "chart": "class_histogram.png",
        }
        chart_art = ctx.save_artifact(chart_path, kind="image",
                                      meta={"width": params.width, "height": params.height})
        stats_art = ctx.save_json("stats.json", stats)
        ctx.info(f"类别分布：{len(counts)} 个类别 / {total} 个框")
        return SkillResult(
            outputs={"chart": chart_art, "stats": stats},
            metrics={"classes": float(len(counts)), "boxes": float(total), "images": float(images)},
            artifacts=[stats_art],
            message=f"类别分布图：{len(counts)} 个类别 / {total} 个框",
        )


SKILLS = [VizHistogram]
