"""叠框绘制：给自动标注预览、人工核对、报告配图共用。

PIL 优先（无 numpy 依赖），需要更快时可换 OpenCV 实现；字体自动适配中文。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

from .images import open_rgb, save_image
from .labels import ClassMap, Detection

# 高对比调色板（深浅背景都可见）
PALETTE = [
    (255, 59, 48), (52, 199, 89), (0, 122, 255), (255, 149, 0), (175, 82, 222),
    (255, 45, 85), (90, 200, 250), (255, 204, 0), (48, 209, 88), (94, 92, 230),
    (255, 105, 180), (0, 199, 190), (162, 132, 94), (255, 214, 10), (120, 120, 128),
]

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/PingFang.ttc",
]

_font_cache: dict[int, object] = {}


def get_font(size: int = 14):
    if size in _font_cache:
        return _font_cache[size]
    from PIL import ImageFont

    for cand in _FONT_CANDIDATES:
        if os.path.exists(cand):
            try:
                f = ImageFont.truetype(cand, size)
                _font_cache[size] = f
                return f
            except OSError:
                continue
    f = ImageFont.load_default()
    _font_cache[size] = f
    return f


def color_for(class_id: int) -> tuple[int, int, int]:
    return PALETTE[class_id % len(PALETTE)]


def draw_detections(
    img,
    detections: Iterable[Detection],
    class_map: ClassMap | None = None,
    *,
    show_score: bool = True,
    show_label: bool = True,
    thickness: int | None = None,
    font_size: int | None = None,
    color_by: str = "class",
):
    """在 PIL Image 上原地画框。返回同一对象。"""
    from PIL import ImageDraw

    draw = ImageDraw.Draw(img)
    w, h = img.size
    thick = thickness or max(2, round(min(w, h) / 320))
    fs = font_size or max(12, round(min(w, h) / 42))
    font = get_font(fs)

    for det in detections:
        x1, y1, x2, y2 = det.pixel_xyxy(w, h)
        cls_id = det.class_id
        color = color_for(cls_id if color_by == "class" else hash(str(det.attrs.get("source", ""))) % len(PALETTE))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=thick)
        if not show_label:
            continue
        name = det.class_name or (class_map.name_of(cls_id) if class_map else str(cls_id))
        label = name
        if show_score and det.score is not None:
            label = f"{name} {det.score:.2f}"
        try:
            tb = draw.textbbox((0, 0), label, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
        except Exception:  # pragma: no cover
            tw, th = len(label) * fs * 0.6, fs
        ty = y1 - th - 6
        if ty < 0:
            ty = y1 + 2
        draw.rectangle([x1, ty, x1 + tw + 8, ty + th + 6], fill=color)
        draw.text((x1 + 4, ty + 2), label, fill=(255, 255, 255), font=font)
    return img


def draw_banner(img, text: str, *, font_size: int | None = None, fill=(0, 0, 0), alpha: int = 160):
    from PIL import ImageDraw

    if not text:
        return img
    w, h = img.size
    fs = font_size or max(12, round(min(w, h) / 38))
    font = get_font(fs)
    overlay = img.convert("RGBA")
    layer = img.__class__.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    try:
        tb = d.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
    except Exception:  # pragma: no cover
        tw, th = len(text) * fs * 0.6, fs
    d.rectangle([0, 0, w, th + 10], fill=(*fill, alpha))
    d.text((6, 4), text, fill=(255, 255, 255, 255), font=font)
    return img.__class__.alpha_composite(overlay, layer).convert("RGB")


def render_overlay(
    image_path: str | Path,
    detections: Sequence[Detection],
    out_path: str | Path,
    class_map: ClassMap | None = None,
    *,
    show_score: bool = True,
    banner: str | None = None,
    max_side: int | None = 1600,
) -> Path:
    """把一张图的检测框画出来并保存（可选先缩放，避免预览图过大）。"""
    img = open_rgb(image_path)
    if max_side and max(img.size) > max_side:
        from .images import thumbnail

        img = thumbnail(img, max_side)
    if banner:
        img = draw_banner(img, banner)
    draw_detections(img, detections, class_map, show_score=show_score)
    return save_image(img, out_path)


def grid(images: Sequence[Path], cols: int = 4, cell: int = 320, gap: int = 8, background=(28, 28, 30)):
    """九宫格拼图（图片按 cell 等比缩放居中）。"""
    Image = None
    try:
        from PIL import Image as _Image

        Image = _Image
    except ImportError as exc:  # pragma: no cover
        from ..kernel.errors import MissingDependencyError

        raise MissingDependencyError("Pillow", extra="dev") from exc

    if not images:
        raise ValueError("grid 需要至少一张图片")
    rows = (len(images) + cols - 1) // cols
    W = cols * cell + (cols + 1) * gap
    H = rows * cell + (rows + 1) * gap
    canvas = Image.new("RGB", (W, H), background)
    for idx, p in enumerate(images):
        r, c = divmod(idx, cols)
        try:
            im = open_rgb(p)
        except Exception:
            continue
        im.thumbnail((cell, cell))
        x = gap + c * (cell + gap) + (cell - im.width) // 2
        y = gap + r * (cell + gap) + (cell - im.height) // 2
        canvas.paste(im, (x, y))
    return canvas
