"""用 PIL 画训练/评估图表，不引入 matplotlib。

为什么自己画：matplotlib 只在开发环境有，打包与同事机器上都没有；
而训练曲线、混淆矩阵这类图是「看结果」的最低要求，必须保证任何环境都能出图。

提供三个图：
- `line_chart`        多序列折线（loss、mAP 随 epoch 变化）
- `confusion_matrix`  混淆矩阵热力图
- `pr_curve`          PR 曲线（多类别）
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .draw import get_font

BG = (255, 255, 255)
GRID = (232, 232, 234)
AXIS = (150, 150, 155)
TEXT = (32, 30, 31)
MUTED = (120, 118, 120)
PALETTE = [
    (200, 16, 46),   # 品牌红
    (0, 122, 255),
    (52, 199, 89),
    (255, 149, 0),
    (175, 82, 222),
    (0, 168, 172),
    (255, 45, 85),
    (120, 120, 128),
]


def _text(draw, xy, text, size=14, fill=TEXT, anchor="la"):
    draw.text(xy, str(text), font=get_font(size), fill=fill, anchor=anchor)


def _nice_range(values: Sequence[float]) -> tuple[float, float, int]:
    """把范围取整到好读的刻度，返回 (lo, hi, 小数位)。

    指标大多是 0~1（mAP、precision），loss 可能到几十；
    统一用「1/2/5×10^k」的步长，避免出现 0.365、-0.0004 这种刻度。
    """
    values = [float(v) for v in values if v is not None]
    if not values:
        return 0.0, 1.0, 2
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        lo, hi = lo - 0.5, hi + 0.5
    span = hi - lo
    raw = span / 4.0
    import math

    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1
    for mult in (1, 2, 2.5, 5, 10):
        nice = mult * mag
        if nice >= raw:
            break
    else:
        nice = 10 * mag
    lo = math.floor(lo / nice) * nice
    hi = math.ceil(hi / nice) * nice
    if hi - lo < nice:
        hi = lo + nice
    # 小数位：步长越小，位数越多
    decimals = max(0, min(4, -int(math.floor(math.log10(nice))) if nice < 1 else 0))
    return lo, hi, decimals


def _fmt_tick(value: float, decimals: int) -> str:
    if abs(value) < 1e-12:
        value = 0.0
    return f"{value:.{decimals}f}"


def line_chart(
    series: dict[str, list[float]],
    out_path: str | Path,
    *,
    title: str = "",
    x_label: str = "epoch",
    width: int = 1000,
    height: int = 560,
) -> Path:
    """多序列折线图；series 是 {名称: [y...]}，x 轴按 1..n。"""
    from PIL import Image, ImageDraw

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)

    pad_l, pad_r, pad_t, pad_b = 78, 150, 56 if title else 30, 62
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_values = [v for values in series.values() for v in values if v is not None]
    if not all_values:
        _text(d, (width // 2, height // 2), "没有可绘制的数据", 16, MUTED, anchor="mm")
        img.save(out, format="PNG", optimize=True)
        return out

    lo, hi, decimals = _nice_range(all_values)
    if title:
        _text(d, (pad_l, 24), title, 18)

    # 网格 + y 刻度
    for i in range(5):
        y = pad_t + plot_h * i / 4
        d.line([(pad_l, y), (pad_l + plot_w, y)], fill=GRID, width=1)
        value = hi - (hi - lo) * i / 4
        _text(d, (pad_l - 10, y), _fmt_tick(value, decimals), 11, MUTED, anchor="rm")

    # 坐标轴
    d.line([(pad_l, pad_t + plot_h), (pad_l + plot_w, pad_t + plot_h)], fill=AXIS, width=1)
    d.line([(pad_l, pad_t), (pad_l, pad_t + plot_h)], fill=AXIS, width=1)

    max_len = max((len(v) for v in series.values()), default=0)
    if max_len > 1:
        step = plot_w / (max_len - 1)
    else:
        step = plot_w

    for idx, (name, values) in enumerate(series.items()):
        color = PALETTE[idx % len(PALETTE)]
        points = []
        for i, v in enumerate(values):
            if v is None:
                continue
            x = pad_l + step * i
            y = pad_t + plot_h * (1 - (v - lo) / (hi - lo) if hi > lo else 0.5)
            points.append((x, y))
        if len(points) >= 2:
            d.line(points, fill=color, width=2, joint="curve")
        for x, y in points[:: max(1, len(points) // 24)]:
            d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=color)
        # 图例
        ly = pad_t + 12 + idx * 24
        d.line([(pad_l + plot_w + 16, ly), (pad_l + plot_w + 42, ly)], fill=color, width=3)
        _text(d, (pad_l + plot_w + 48, ly - 7), name, 12)

    # x 轴刻度
    for frac in (0, 0.5, 1):
        i = round((max_len - 1) * frac) if max_len > 1 else 0
        x = pad_l + step * i
        _text(d, (x, pad_t + plot_h + 8), i + 1, 11, MUTED, anchor="ma")
    _text(d, (pad_l + plot_w / 2, height - 24), x_label, 12, MUTED, anchor="ma")

    img.save(out, format="PNG", optimize=True)
    return out


def confusion_matrix(
    matrix: Sequence[Sequence[int]],
    class_names: Sequence[str],
    out_path: str | Path,
    *,
    title: str = "混淆矩阵",
    normalize: bool = False,
    size: int = 960,
) -> Path:
    """混淆矩阵热力图：行=真实，列=预测。"""
    from PIL import Image, ImageDraw

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(matrix)
    if n == 0 or not class_names:
        img = Image.new("RGB", (620, 260), BG)
        d = ImageDraw.Draw(img)
        _text(d, (310, 130), "没有混淆矩阵数据", 16, MUTED, anchor="mm")
        img.save(out, format="PNG", optimize=True)
        return out

    labels = list(class_names)[:n]
    rows = [list(r)[:n] for r in matrix]
    if normalize:
        rows = [
            [c / sum(r) if sum(r) else 0.0 for c in r] for r in rows
        ]
        peak = 1.0
    else:
        peak = max((c for r in rows for c in r), default=1) or 1

    left, top = 170, 92
    cell = max(28, min(96, int((size - left - 60) / max(1, n))))
    grid = cell * n
    width = left + grid + 60
    height = top + grid + 110
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)

    _text(d, (36, 28), title, 20)
    _text(d, (36, top - 26), "行 = 真实类别，列 = 预测类别", 12, MUTED)

    # 白 → 品牌红 渐变（避免出现紫/褐这类与品牌无关的颜色）
    deep = (200, 16, 46)
    for r in range(n):
        for c in range(n):
            value = rows[r][c]
            ratio = value / peak if peak else 0
            color = tuple(
                int(round(255 + (deep[i] - 255) * ratio)) for i in range(3)
            )
            x0, y0 = left + c * cell, top + r * cell
            d.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=color, outline=GRID)
            shown = f"{value:.2f}" if normalize else str(int(value))
            _text(d, (x0 + cell / 2, y0 + cell / 2),
                  shown, 15 if cell >= 60 else 12,
                  (255, 255, 255) if ratio > 0.5 else TEXT, anchor="mm")

    for i in range(n):
        name = labels[i] if i < len(labels) else f"c{i}"
        name = name if len(name) <= 12 else name[:11] + "…"
        cy = top + i * cell + cell / 2
        _text(d, (left - 14, cy), name, 13, MUTED, anchor="rm")
        _text(d, (left + i * cell + cell / 2, top + grid + 12), name, 13, MUTED, anchor="ma")

    img.save(out, format="PNG", optimize=True)
    return out


def bar_chart(
    values: dict[str, float],
    out_path: str | Path,
    *,
    title: str = "",
    value_label: str = "",
    width: int = 900,
    height: int = 480,
    max_value: float | None = None,
    warn_below: float | None = None,
) -> Path:
    """横向条形图：适合「每个类别一个指标」这种对比。

    默认所有条目用品牌红（同一指标就该同色，彩虹色只是噪音）；
    传 `warn_below` 时，低于阈值的条目用灰色标出来，一眼看到短板。
    """
    from PIL import Image, ImageDraw

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)

    items = [(k, float(v)) for k, v in values.items() if v is not None]
    if not items:
        _text(d, (width // 2, height // 2), "没有可绘制的数据", 16, MUTED, anchor="mm")
        img.save(out, format="PNG", optimize=True)
        return out

    pad_l, pad_r, pad_t, pad_b = 150, 110, 56 if title else 30, 34
    plot_w = width - pad_l - pad_r
    row_h = max(26, min(52, (height - pad_t - pad_b) // max(1, len(items))))
    height = pad_t + row_h * len(items) + pad_b
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)
    if title:
        _text(d, (pad_l, 24), title, 18)

    peak = max_value if max_value is not None else max(v for _k, v in items)
    peak = peak or 1.0
    decimals = 4 if peak <= 1.0 else 2
    brand = PALETTE[0]

    for idx, (name, value) in enumerate(items):
        y = pad_t + idx * row_h
        label = name if len(name) <= 14 else name[:13] + "…"
        weak = warn_below is not None and value < warn_below
        _text(d, (pad_l - 14, y + row_h / 2), label, 13,
              (200, 16, 46) if weak else MUTED, anchor="rm")
        bar_w = max(0, min(plot_w, plot_w * (value / peak if peak else 0)))
        d.rectangle([pad_l, y + row_h * 0.22, pad_l + plot_w, y + row_h * 0.78], fill=(246, 246, 247))
        if bar_w > 0:
            d.rectangle([pad_l, y + row_h * 0.22, pad_l + bar_w, y + row_h * 0.78],
                        fill=(178, 176, 180) if weak else brand)
        _text(d, (pad_l + bar_w + 10, y + row_h / 2),
              f"{value:.{decimals}f}" + (f" {value_label}" if value_label else ""),
              12, TEXT, anchor="lm")

    img.save(out, format="PNG", optimize=True)
    return out


def pr_curve(
    curves: dict[str, list[tuple[float, float]]],
    out_path: str | Path,
    *,
    title: str = "PR 曲线",
    width: int = 860,
    height: int = 620,
) -> Path:
    """PR 曲线：curves 是 {类别: [(recall, precision), ...]}。"""
    from PIL import Image, ImageDraw

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)

    pad_l, pad_r, pad_t, pad_b = 78, 170, 56, 62
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    if not any(curves.values()):
        _text(d, (width // 2, height // 2), "没有可绘制的 PR 数据", 16, MUTED, anchor="mm")
        img.save(out, format="PNG", optimize=True)
        return out

    _text(d, (pad_l, 24), title, 18)
    for i in range(5):
        y = pad_t + plot_h * i / 4
        d.line([(pad_l, y), (pad_l + plot_w, y)], fill=GRID, width=1)
        _text(d, (pad_l - 10, y), f"{1 - i / 4:.2f}", 11, MUTED, anchor="rm")
        x = pad_l + plot_w * i / 4
        d.line([(x, pad_t), (x, pad_t + plot_h)], fill=GRID, width=1)
        _text(d, (x, pad_t + plot_h + 8), f"{i / 4:.2f}", 11, MUTED, anchor="ma")

    d.line([(pad_l, pad_t + plot_h), (pad_l + plot_w, pad_t + plot_h)], fill=AXIS, width=1)
    d.line([(pad_l, pad_t), (pad_l, pad_t + plot_h)], fill=AXIS, width=1)

    for idx, (name, pts) in enumerate(curves.items()):
        if not pts:
            continue
        color = PALETTE[idx % len(PALETTE)]
        path = []
        for recall, precision in pts:
            x = pad_l + plot_w * max(0.0, min(1.0, float(recall)))
            y = pad_t + plot_h * (1 - max(0.0, min(1.0, float(precision))))
            path.append((x, y))
        if len(path) >= 2:
            d.line(path, fill=color, width=2)
        ly = pad_t + 12 + idx * 22
        d.line([(pad_l + plot_w + 16, ly), (pad_l + plot_w + 40, ly)], fill=color, width=3)
        label = name if len(name) <= 14 else name[:13] + "…"
        _text(d, (pad_l + plot_w + 46, ly - 7), label, 11)

    _text(d, (pad_l + plot_w / 2, height - 24), "召回率 recall", 12, MUTED, anchor="ma")
    _text(d, (26, pad_t + plot_h / 2), "精确率", 12, MUTED, anchor="mm")

    img.save(out, format="PNG", optimize=True)
    return out
