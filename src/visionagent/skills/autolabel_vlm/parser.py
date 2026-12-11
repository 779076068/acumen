"""VLM 返回结果解析：把各种形态的 JSON 统一成 Detection（归一化中心点 xywh）。

兼容的返回形态：
    - {"objects": [...]} / {"detections": [...]} / {"labels": [...]} / 裸数组
    - bbox 为 [x1, y1, x2, y2]（键名或数值范围启发式判断）或 [cx, cy, w, h]
    - 像素坐标（任一分量 > 1 时按图像宽高归一化）
    - label 为中文/英文类别名或类别 id

容错原则：
    - 单个框非法（非数值、维度不足、完全在画面外、零面积、过小、置信度过低）
      → 丢弃并计入统计，不抛异常；
    - 整个响应结构不可识别 → 抛 InvalidInputError（让上层重试/记失败）；
    - 部分越界的框 → clamp 到 [0,1]（保持中心点语义）。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from ...kernel.errors import InvalidInputError
from ...shared.geometry import clamp01, iou
from ...shared.labels import ClassMap, Detection

# 常见容器键（小写匹配）
_OBJECT_KEYS = (
    "objects", "detections", "labels", "boxes", "annotations",
    "results", "predictions", "items", "elements", "bboxes",
)
# 常见 bbox 键
_BBOX_KEYS = (
    "bbox", "box", "bbox_2d", "box_2d", "xywh", "xyxy", "rect", "rectangle",
    "coords", "coordinates", "position", "bounds", "location",
)
# 常见置信度键
_CONF_KEYS = ("confidence", "score", "conf", "probability", "prob", "certainty")
# 常见类别键
_LABEL_KEYS = ("label", "class_name", "class", "category", "name", "cls", "type", "tag")
# 键名里的坐标格式提示
_XYXY_HINTS = ("xyxy", "x1y1", "x1_y1", "xmin", "corners", "minmax", "left_top", "bbox_2d", "box_2d")
_XYWH_HINTS = ("xywh", "cxcywh", "center", "centre")


class _BadBox(Exception):
    """内部异常：一个框不可用，reason 用于归类统计。"""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class ParseStats:
    """解析过程中的丢弃/新增统计（全部为计数，便于汇总成 metrics）。"""

    raw: int = 0
    kept: int = 0
    dropped_invalid: int = 0
    dropped_out_of_bounds: int = 0
    dropped_zero_area: int = 0
    dropped_small: int = 0
    dropped_low_conf: int = 0
    dropped_unknown_class: int = 0
    dropped_duplicate: int = 0
    missing_conf: int = 0
    added_classes: list[str] = field(default_factory=list)

    def add(self, other: "ParseStats") -> None:
        """累加另一个统计对象（主循环按图汇总用）。"""
        self.raw += other.raw
        self.kept += other.kept
        self.dropped_invalid += other.dropped_invalid
        self.dropped_out_of_bounds += other.dropped_out_of_bounds
        self.dropped_zero_area += other.dropped_zero_area
        self.dropped_small += other.dropped_small
        self.dropped_low_conf += other.dropped_low_conf
        self.dropped_unknown_class += other.dropped_unknown_class
        self.dropped_duplicate += other.dropped_duplicate
        self.missing_conf += other.missing_conf
        for name in other.added_classes:
            if name not in self.added_classes:
                self.added_classes.append(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "kept": self.kept,
            "dropped_invalid": self.dropped_invalid,
            "dropped_out_of_bounds": self.dropped_out_of_bounds,
            "dropped_zero_area": self.dropped_zero_area,
            "dropped_small": self.dropped_small,
            "dropped_low_conf": self.dropped_low_conf,
            "dropped_unknown_class": self.dropped_unknown_class,
            "dropped_duplicate": self.dropped_duplicate,
            "missing_conf": self.missing_conf,
            "added_classes": list(self.added_classes),
        }

    @property
    def dropped_total(self) -> int:
        return (
            self.dropped_invalid + self.dropped_out_of_bounds + self.dropped_zero_area
            + self.dropped_small + self.dropped_low_conf + self.dropped_unknown_class
            + self.dropped_duplicate
        )


@dataclass
class ParseOutcome:
    detections: list[Detection]
    stats: ParseStats


# --------------------------------------------------------------------------- #
# 结构抽取
# --------------------------------------------------------------------------- #
def extract_objects(payload: Any) -> list[Any]:
    """从模型输出中取出对象数组；结构不可识别时抛 InvalidInputError。"""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        lowered = {str(k).lower(): v for k, v in payload.items()}
        for key in _OBJECT_KEYS:
            if key not in lowered:
                continue
            value = lowered[key]
            if isinstance(value, list):
                return value
            if isinstance(value, dict):
                return extract_objects(value)
            raise InvalidInputError(f"字段 `{key}` 不是数组：{type(value).__name__}")
        # 常见再包一层：{"data": {"objects": [...]}} / {"result": [...]}
        for key in ("data", "result", "response", "output", "content", "message"):
            nested = lowered.get(key)
            if isinstance(nested, (dict, list)):
                try:
                    return extract_objects(nested)
                except InvalidInputError:
                    continue
        raise InvalidInputError(
            f"模型输出里找不到对象数组（期望 objects/detections，实际键：{sorted(lowered)[:8]}）"
        )
    raise InvalidInputError(f"模型输出不是 JSON 对象/数组：{type(payload).__name__}")


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #
def parse_response(
    payload: Any,
    class_map: ClassMap,
    *,
    image_size: tuple[int, int] | None = (0, 0),
    conf_threshold: float = 0.4,
    dedupe_iou: float = 0.85,
    min_box_area: float = 0.0005,
    allow_new_classes: bool = False,
) -> ParseOutcome:
    """把模型 JSON 解析成检测框。

    class_map 会按 allow_new_classes 决定是否原地追加新类别；调用方负责串行化。
    image_size 为原图宽高，用于像素坐标归一化（未知时传 None 或 (0, 0)）。
    """
    stats = ParseStats()
    items = extract_objects(payload)
    stats.raw = len(items)
    candidates: list[Detection] = []
    for item in items:
        det = _parse_item(
            item, class_map, image_size, conf_threshold, min_box_area,
            allow_new_classes, stats,
        )
        if det is not None:
            candidates.append(det)
    kept = _dedupe(candidates, dedupe_iou, stats)
    stats.kept = len(kept)
    return ParseOutcome(detections=kept, stats=stats)


def _parse_item(
    item: Any,
    class_map: ClassMap,
    image_size: tuple[int, int] | None,
    conf_threshold: float,
    min_box_area: float,
    allow_new_classes: bool,
    stats: ParseStats,
) -> Detection | None:
    if not isinstance(item, dict):
        stats.dropped_invalid += 1
        return None

    raw_label = _first_value(item, _LABEL_KEYS)
    raw_box, box_key = _first_box(item)
    if raw_label is None or raw_box is None:
        stats.dropped_invalid += 1
        return None

    score, has_conf = _coerce_conf(_first_value(item, _CONF_KEYS))
    if not has_conf:
        stats.missing_conf += 1
    if score < conf_threshold:
        stats.dropped_low_conf += 1
        return None

    try:
        xywh = _to_xywh(raw_box, box_key, image_size, min_box_area)
    except _BadBox as exc:
        _count_drop(stats, exc.reason)
        return None

    class_id, class_name, added = _resolve_class(raw_label, class_map, allow_new_classes)
    if class_id is None:
        stats.dropped_unknown_class += 1
        return None
    if added and class_name not in stats.added_classes:
        stats.added_classes.append(class_name)

    return Detection(class_id=class_id, xywh=xywh, score=score, class_name=class_name)


def _count_drop(stats: ParseStats, reason: str) -> None:
    if reason == "out_of_bounds":
        stats.dropped_out_of_bounds += 1
    elif reason == "zero_area":
        stats.dropped_zero_area += 1
    elif reason == "small":
        stats.dropped_small += 1
    else:
        stats.dropped_invalid += 1


def _first_value(item: dict[str, Any], keys: Sequence[str]) -> Any:
    """按 keys 顺序取第一个非空值（键名大小写不敏感）。"""
    lowered = {str(k).lower(): v for k, v in item.items()}
    for key in keys:
        value = lowered.get(key)
        if value is not None and value != "":
            return value
    return None


def _first_box(item: dict[str, Any]) -> tuple[Any, str | None]:
    """取 bbox 及其键名；若 bbox 键缺失，退化为 {"x": .., "y": .., "w": .., "h": ..}。"""
    lowered = {str(k).lower(): v for k, v in item.items()}
    for key in _BBOX_KEYS:
        value = lowered.get(key)
        if value is not None and value != "":
            return value, key
    if {"x", "y", "w", "h"} <= set(lowered):
        return {"x": lowered["x"], "y": lowered["y"], "w": lowered["w"], "h": lowered["h"]}, None
    return None, None


# --------------------------------------------------------------------------- #
# 置信度
# --------------------------------------------------------------------------- #
def _coerce_conf(value: Any) -> tuple[float, bool]:
    """置信度缺失时给 0.5（中性），并让调用方计入 missing_conf；支持百分数（85 / '85%'）。"""
    if value is None or value == "":
        return 0.5, False
    is_pct = False
    if isinstance(value, str):
        s = value.strip()
        if s.endswith("%"):
            is_pct = True
            s = s[:-1].strip()
        value = s
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.5, False
    if not math.isfinite(score):
        return 0.5, False
    if is_pct or (1.0 < score <= 100.0):
        score = score / 100.0
    return clamp01(score), True


# --------------------------------------------------------------------------- #
# bbox → 归一化 xywh
# --------------------------------------------------------------------------- #
def _to_xywh(
    raw: Any,
    key_hint: str | None,
    image_size: tuple[int, int] | None,
    min_box_area: float,
) -> tuple[float, float, float, float]:
    nums, fmt_hint = _coerce_box(raw)
    width, height = (image_size or (0, 0))
    width, height = int(width or 0), int(height or 0)

    # 坐标尺度判断：
    # 1) <= 1.05 允许归一化坐标轻微越界（交给后面 clamp01 裁剪），不再误当像素坐标压成 0；
    # 2) > 1.05 时，若有图像宽高优先按像素归一化；若无图像宽高且分量 <= 1000（Qwen2-VL/Gemini 常见 0-1000 网格），按 1000 归一化。
    scale_x = scale_y = 1.0
    max_abs = max(abs(v) for v in nums)
    if max_abs > 1.05:
        if width > 0 and height > 0:
            scale_x, scale_y = float(width), float(height)
        elif max_abs <= 1000.0:
            scale_x = scale_y = 1000.0
        else:
            raise _BadBox("invalid")

    fmt = fmt_hint or _guess_format(nums, scale_x, scale_y, key_hint)
    # 统一按 [a,b,c,d] 读音：xyxy 时是 (x1,y1,x2,y2)，xywh 时是 (cx,cy,w,h)
    a, b, c, d = nums
    if fmt == "xyxy":
        x1, y1 = a / scale_x, b / scale_y
        x2, y2 = c / scale_x, d / scale_y
    else:
        cx, cy = a / scale_x, b / scale_y
        w, h = c / scale_x, d / scale_y
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    # 完全在画面外：丢弃（只压到画面边缘不算越界）
    if x2 <= 0 or y2 <= 0 or x1 >= 1 or y1 >= 1:
        raise _BadBox("out_of_bounds")

    x1, y1, x2, y2 = clamp01(x1), clamp01(y1), clamp01(x2), clamp01(y2)
    w, h = x2 - x1, y2 - y1
    if w <= 1e-6 or h <= 1e-6:
        raise _BadBox("zero_area")
    if w * h < min_box_area:
        raise _BadBox("small")
    return ((x1 + x2) / 2, (y1 + y2) / 2, w, h)


def _coerce_box(raw: Any) -> tuple[list[float], str | None]:
    """把 bbox 统一成 4 个数字，并返回键名/结构给出的格式提示（xyxy / xywh / None）。"""
    if isinstance(raw, str):
        parts = [p for p in re.split(r"[,，\s]+", raw.strip()) if p]
        if len(parts) < 4:
            raise _BadBox("invalid")
        raw = parts[:4]

    if isinstance(raw, (list, tuple)):
        if len(raw) < 4:
            raise _BadBox("invalid")
        return _as_numbers(raw[:4]), None

    if isinstance(raw, dict):
        lowered = {str(k).lower(): v for k, v in raw.items()}
        # 显式 xyxy 语义
        for group in (
            ("x1", "y1", "x2", "y2"), ("left", "top", "right", "bottom"),
            ("xmin", "ymin", "xmax", "ymax"), ("x_min", "y_min", "x_max", "y_max"),
        ):
            if all(k in lowered for k in group):
                return _as_numbers([lowered[k] for k in group]), "xyxy"
        # 显式中心点语义
        for cx_key, cy_key in (("cx", "cy"), ("center_x", "center_y"), ("x_center", "y_center")):
            if cx_key in lowered and cy_key in lowered and "w" in lowered and "h" in lowered:
                return _as_numbers([lowered[cx_key], lowered[cy_key], lowered["w"], lowered["h"]]), "xywh"
        # 显式 xywh 语义
        if all(k in lowered for k in ("x", "y", "w", "h")):
            # x/y 在 bbox 字典里通常指左上角；这里按中心点处理有歧义，
            # 因此交给 _guess_format 依据数值范围判断，键名只作弱提示。
            return _as_numbers([lowered["x"], lowered["y"], lowered["w"], lowered["h"]]), None
        values = list(lowered.values())
        if len(values) >= 4:
            return _as_numbers(values[:4]), None
        raise _BadBox("invalid")

    raise _BadBox("invalid")


def _as_numbers(values: Sequence[Any]) -> list[float]:
    nums: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise _BadBox("invalid") from None
        if not math.isfinite(number):
            raise _BadBox("invalid")
        nums.append(number)
    return nums


def _guess_format(
    nums: Sequence[float],
    scale_x: float,
    scale_y: float,
    key_hint: str | None,
) -> str:
    """判断 [a,b,c,d] 是 x1y1x2y2 还是 cxcywh。

    优先级：键名提示 > 只有一种解释落在画面内 > 默认 cxcywh（与提示词约定一致）。
    """
    hint = (key_hint or "").lower()
    if any(h in hint for h in _XYXY_HINTS):
        return "xyxy"
    if any(h in hint for h in _XYWH_HINTS):
        return "xywh"

    a, b, c, d = nums
    # 归一化时容差 0.02；像素时容差 2%（且至少 1 像素）
    tol_x = max(1.0, scale_x * 0.02) if scale_x > 1 else 0.02
    tol_y = max(1.0, scale_y * 0.02) if scale_y > 1 else 0.02

    x1, y1, x2, y2 = a, b, c, d
    xyxy_ok = (0.0 <= x1 < x2 <= scale_x + tol_x) and (0.0 <= y1 < y2 <= scale_y + tol_y)
    cx, cy, w, h = a, b, c, d
    xywh_ok = (
        w > 0 and h > 0
        and (cx - w / 2) >= -tol_x and (cx + w / 2) <= scale_x + tol_x
        and (cy - h / 2) >= -tol_y and (cy + h / 2) <= scale_y + tol_y
    )
    if xyxy_ok and not xywh_ok:
        return "xyxy"
    # 两种解释都成立时，遵循提示词约定（中心点格式）
    return "xywh"


# --------------------------------------------------------------------------- #
# 类别解析
# --------------------------------------------------------------------------- #
def _norm_name(name: str) -> str:
    """类别名归一化：去空白/下划线/连字符，忽略大小写。"""
    return re.sub(r"[\s_\-]+", "", str(name)).strip().casefold()


def _resolve_class(
    label: Any,
    class_map: ClassMap,
    allow_new_classes: bool,
) -> tuple[int | None, str, bool]:
    """把 label（名称/id/嵌套 dict）解析成 class_id；返回 (id, 名称, 是否新增)。"""
    if isinstance(label, bool):
        return None, "", False
    if isinstance(label, (int, float)):
        if float(label).is_integer():
            class_id = int(label)
            if 0 <= class_id < len(class_map):
                return class_id, class_map.name_of(class_id), False
        return None, "", False
    if isinstance(label, dict):
        inner = _first_value(label, (*_LABEL_KEYS, "value"))
        if inner is None:
            return None, "", False
        return _resolve_class(inner, class_map, allow_new_classes)

    text = str(label).strip().strip("\"'").strip()
    if not text:
        return None, "", False

    names = class_map.names
    if re.fullmatch(r"\d+", text):
        class_id = int(text)
        if 0 <= class_id < len(names):
            return class_id, class_map.name_of(class_id), False
        # 数字 id 越界不要当成新类名，避免产生 "7" 这种无意义类别
        return None, "", False

    for idx, name in enumerate(names):
        if name == text:
            return idx, name, False
    folded = {_norm_name(name): idx for idx, name in enumerate(names)}
    hit = folded.get(_norm_name(text))
    if hit is not None:
        return hit, names[hit], False

    if allow_new_classes:
        class_id = class_map.add(text)
        return class_id, text, True
    return None, "", False


# --------------------------------------------------------------------------- #
# 去重
# --------------------------------------------------------------------------- #
def _dedupe(
    candidates: list[Detection],
    dedupe_iou: float,
    stats: ParseStats,
) -> list[Detection]:
    """同图同类别按 IoU 去重：保留 score 更高的框。输出按分数降序，保证确定性。"""
    ordered = sorted(candidates, key=lambda d: (-(d.score or 0.0), d.class_id, d.xywh))
    if dedupe_iou <= 0.0:
        return ordered
    kept: list[Detection] = []
    for det in ordered:
        duplicate = any(
            prev.class_id == det.class_id and iou(prev.xywh, det.xywh) >= dedupe_iou
            for prev in kept
        )
        if duplicate:
            stats.dropped_duplicate += 1
            continue
        kept.append(det)
    return kept


__all__ = [
    "ParseOutcome",
    "ParseStats",
    "extract_objects",
    "parse_response",
]
