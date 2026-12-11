"""viz.contact_sheet —— 九宫格总览（带文件名/框数的缩略图网格）。

自实现网格而不是直接用 ``shared.draw.grid``：需要每格标题栏、空目录占位、
以及"有框优先"的排序，grid() 只接受图片路径列表且空列表会抛错。
格子内的缩略图与叠框仍复用 shared 的 open_rgb / draw_detections / get_font。
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field

from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.skill import Skill
from ...shared.draw import draw_detections, get_font
from ...shared.images import open_rgb, save_image
from ...shared.labels import Detection
from .overlay import StemIndex, load_label_store, mean_score, resolve_image_list

_BG = (24, 24, 28)
_CAPTION_BG = (38, 38, 44)
_INK = (226, 228, 233)
_MUTED = (150, 154, 163)


# --------------------------------------------------------------------------- #
# 绘制辅助
# --------------------------------------------------------------------------- #
def _font_size(font, fallback: int) -> int:
    return int(getattr(font, "size", fallback))


def _text_width(draw, text: str, font) -> float:
    try:
        return float(draw.textlength(text, font=font))
    except Exception:  # noqa: BLE001 - 老版本 Pillow 不支持 textlength
        try:
            box = draw.textbbox((0, 0), text, font=font)
            return float(box[2] - box[0])
        except Exception:  # pragma: no cover
            return float(len(text) * 7)


def _fit_text(draw, text: str, font, max_w: float) -> str:
    if not text:
        return ""
    if _text_width(draw, text, font) <= max_w:
        return text
    ellipsis = "…"
    s = text
    while s and _text_width(draw, s + ellipsis, font) > max_w:
        s = s[:-1]
    return (s + ellipsis) if s else ""


def _render_sheet(
    entries: list[dict[str, Any]],
    *,
    cols: int,
    cell: int,
    title: str,
    show_boxes: bool,
) -> tuple[Any, list[dict[str, Any]], int]:
    """画网格，返回 (PIL Image, index cells, rows)。entries 为空时输出占位图。"""
    from PIL import Image, ImageDraw

    gap = 8
    title_font = get_font(max(18, min(34, cell // 9)))
    cap_font = get_font(max(12, min(22, cell // 18)))
    title_h = (_font_size(title_font, 22) + 18) if title else gap

    rows = max(1, math.ceil(len(entries) / cols))
    cap_h = _font_size(cap_font, 14) + 10
    width = cols * cell + (cols + 1) * gap
    height = title_h + rows * (cap_h + cell + gap) + gap
    canvas = Image.new("RGB", (max(1, width), max(1, height)), _BG)
    draw = ImageDraw.Draw(canvas)

    if title:
        draw.text((gap + 2, gap), title, fill=_INK, font=title_font)

    cells: list[dict[str, Any]] = []
    if not entries:
        msg = "（没有可用图片）"
        f = get_font(22)
        tw = _text_width(draw, msg, f)
        draw.text(
            (max(gap, (width - tw) / 2), title_h + 30),
            msg,
            fill=_MUTED,
            font=f,
        )
        return canvas, cells, rows

    for idx, entry in enumerate(entries):
        row, col = divmod(idx, cols)
        x = gap + col * (cell + gap)
        y = title_h + row * (cap_h + cell + gap)

        draw.rectangle([x, y, x + cell, y + cap_h], fill=_CAPTION_BG)
        caption = f"{idx + 1}. {entry['path'].name}"
        if entry["boxes"]:
            caption += f" · {entry['boxes']} 框"
        draw.text(
            (x + 6, y + 3),
            _fit_text(draw, caption, cap_font, cell - 12),
            fill=_INK,
            font=cap_font,
        )

        box_top = y + cap_h
        draw.rectangle([x, box_top, x + cell, box_top + cell], fill=(16, 16, 18))
        try:
            img = open_rgb(entry["path"])
        except Exception as exc:  # noqa: BLE001 - 单张坏图只占位
            draw.text((x + 8, box_top + cell // 2 - 8), _fit_text(draw, f"读取失败：{exc}", cap_font, cell - 16),
                      fill=_MUTED, font=cap_font)
            img = None
        if img is not None:
            img.thumbnail((cell, cell))
            ox = x + (cell - img.width) // 2
            oy = box_top + (cell - img.height) // 2
            try:
                if show_boxes and entry["det"]:
                    draw_detections(
                        img,
                        entry["det"],
                        entry["class_map"],
                        show_label=False,
                        show_score=False,
                        thickness=max(2, min(4, cell // 160)),
                    )
                canvas.paste(img, (ox, oy))
            except Exception:  # noqa: BLE001
                pass

        cells.append({
            "index": idx,
            "row": row,
            "col": col,
            "image": entry["path"].name,
            "boxes": entry["boxes"],
        })
    return canvas, cells, rows


# --------------------------------------------------------------------------- #
# Skill
# --------------------------------------------------------------------------- #
class ContactSheetParams(BaseModel):
    cols: int = Field(4, ge=1, le=8, description="列数")
    cell: int = Field(320, ge=64, le=1024, description="每格边长（像素）")
    limit: int = Field(48, ge=1, le=400, description="最多放入多少张图片")
    show_boxes: bool = Field(True, description="缩略图上是否画框")
    sort_by: str = Field(
        "boxes_desc",
        pattern="^(boxes_desc|name|score)$",
        description="排序方式：boxes_desc（框数降序）| name（文件名）| score（平均置信度降序）",
    )
    title: str = Field("", description="总览图标题（支持中文）")


class VizContactSheet(Skill):
    """把一批图片拼成带文件名的缩略图网格，用于快速人工巡检。

    labels 可选：提供时"有框优先 + 按框数排序"并在缩略图上叠框；
    未提供时纯按文件名排列。图片数量为 0 时也会输出一张占位图，保证下游不断流。
    """

    id = "viz.contact_sheet"
    name = "九宫格总览"
    category = "viz"
    summary = "把图片拼成带文件名与框数的缩略图网格，支持有框优先排序与叠框"
    Inputs = {
        "images": PortSpec(type="image_set", required=True,
                           description="图片目录 / 图片路径列表 / dataset.scan 输出"),
        "labels": PortSpec(type="label_set", required=False, default=None,
                           description="可选标签集合，用于排序与叠框"),
    }
    Outputs = {
        "sheet": PortSpec(type="image", description="总览图（jpg）"),
        "index": PortSpec(type="json", description="网格位置 → 图片名/框数"),
        "summary": PortSpec(type="json", description="汇总统计"),
    }
    Params = ContactSheetParams
    Tags = ["viz", "contact_sheet", "preview"]
    TimeoutS = 900

    def run(self, ctx, inputs: dict[str, Any], params: ContactSheetParams) -> SkillResult:
        store = load_label_store(inputs.get("labels"), required=False, ctx=ctx)
        index = StemIndex(store)

        files = resolve_image_list(inputs["images"])
        if not files:
            ctx.warn("图片输入为空，将输出占位总览图")
        entries: list[dict[str, Any]] = []
        for src in files:
            dets: list[Detection] = index.detections(src.stem)
            entries.append({
                "path": src,
                "det": dets,
                "boxes": len(dets),
                "score": mean_score(dets),
                "class_map": store.class_map,
            })

        if params.sort_by == "boxes_desc":
            entries.sort(key=lambda e: (-e["boxes"], e["path"].name))
        elif params.sort_by == "score":
            entries.sort(key=lambda e: (-e["score"], e["path"].name))
        else:
            entries.sort(key=lambda e: e["path"].name)
        if len(entries) > params.limit:
            ctx.info(f"共 {len(entries)} 张图片，按 limit={params.limit} 截取前 {params.limit} 张")
            entries = entries[: params.limit]

        ctx.check_cancel()
        sheet, cells, rows = _render_sheet(
            entries,
            cols=params.cols,
            cell=params.cell,
            title=params.title,
            show_boxes=params.show_boxes,
        )
        sheet_path = ctx.out_dir() / "contact_sheet.jpg"
        save_image(sheet, sheet_path, quality=90)

        with_boxes = sum(1 for e in entries if e["boxes"])
        index_payload = {
            "cols": params.cols,
            "rows": rows,
            "cell": params.cell,
            "count": len(entries),
            "with_boxes": with_boxes,
            "cells": cells,
        }
        summary = {
            "images": len(entries),
            "with_boxes": with_boxes,
            "total_boxes": sum(e["boxes"] for e in entries),
            "cols": params.cols,
            "rows": rows,
            "cell": params.cell,
            "sheet": "contact_sheet.jpg",
            "labels_provided": inputs.get("labels") is not None,
        }

        sheet_art = ctx.save_artifact(sheet_path, kind="image",
                                      meta={"cols": params.cols, "rows": rows, "count": len(entries)})
        index_art = ctx.save_json("index.json", index_payload)
        ctx.progress(1, 1, "总览图完成")
        return SkillResult(
            outputs={"sheet": sheet_art, "index": index_payload, "summary": summary},
            metrics={
                "images": float(len(entries)),
                "with_boxes": float(with_boxes),
                "boxes": float(summary["total_boxes"]),
            },
            artifacts=[index_art],
            message=f"总览图：{len(entries)} 张（{with_boxes} 张有框）",
        )


SKILLS = [VizContactSheet]
