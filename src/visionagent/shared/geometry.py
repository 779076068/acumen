"""几何工具：检测框坐标变换、IoU、NMS、面积过滤。

内部统一坐标：**归一化中心点 xywh**（0~1），与 YOLO 标签一致。
像素坐标转换必须显式传图像宽高，避免尺寸混淆。
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

Box = tuple[float, float, float, float]


def clamp01(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    return 0.0 if v < 0 else (1.0 if v > 1 else v)


def xywh_to_xyxy(box: Sequence[float]) -> Box:
    x, y, w, h = box
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def xyxy_to_xywh(box: Sequence[float]) -> Box:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


def to_pixels(box: Sequence[float], width: int, height: int) -> Box:
    x, y, w, h = box
    return (x * width, y * height, w * width, h * height)


def to_normalized(box_px: Sequence[float], width: int, height: int) -> Box:
    if width <= 0 or height <= 0:
        raise ValueError("图像宽高必须为正")
    x1, y1, x2, y2 = box_px
    return ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height,
            abs(x2 - x1) / width, abs(y2 - y1) / height)


def clip_xywh(box: Sequence[float]) -> Box:
    """把归一化框裁进 [0,1]，保持中心点语义。"""
    x, y, w, h = box
    x1, y1, x2, y2 = xywh_to_xyxy((x, y, w, h))
    x1, y1 = clamp01(x1), clamp01(y1)
    x2, y2 = clamp01(x2), clamp01(y2)
    return xyxy_to_xywh((x1, y1, x2, y2))


def area(box: Sequence[float]) -> float:
    _, _, w, h = box
    return max(0.0, w) * max(0.0, h)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = xywh_to_xyxy(a)
    bx1, by1, bx2, by2 = xywh_to_xyxy(b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def iom(a: Sequence[float], b: Sequence[float]) -> float:
    """交集/较小框面积：用于"小框被大框吞并"的重复检测判断。"""
    ax1, ay1, ax2, ay2 = xywh_to_xyxy(a)
    bx1, by1, bx2, by2 = xywh_to_xyxy(b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    smaller = min(area(a), area(b))
    return inter / smaller if smaller > 0 else 0.0


def nms(
    boxes: Iterable[Sequence[float]],
    scores: Iterable[float],
    iou_threshold: float = 0.45,
    class_ids: Iterable[int] | None = None,
) -> list[int]:
    """贪心 NMS，返回保留索引（按分数降序）。class_ids 提供时按类分别抑制。"""
    boxes_l = [tuple(b) for b in boxes]
    scores_l = list(scores)
    classes = list(class_ids) if class_ids is not None else [0] * len(boxes_l)
    order = sorted(range(len(boxes_l)), key=lambda i: scores_l[i], reverse=True)
    kept: list[int] = []
    suppressed: set[int] = set()
    for i in order:
        if i in suppressed:
            continue
        kept.append(i)
        for j in order:
            if j == i or j in suppressed or classes[j] != classes[i]:
                continue
            if iou(boxes_l[i], boxes_l[j]) > iou_threshold:
                suppressed.add(j)
    return kept


def weighted_boxes_fusion(
    sources: Sequence[Sequence[tuple[int, Box, float]]],
    *,
    iou_threshold: float = 0.55,
    weights: Sequence[float] | None = None,
    skip_box_thr: float = 0.0,
) -> list[tuple[int, Box, float, int]]:
    """纯 Python 加权框融合（WBF），用于多模型集成或切片推理合并。

    参数:
        sources: 每个来源（模型/切片）的检测列表 [(class_id, xywh, score), ...]
        iou_threshold: 同一目标聚类的最小 IoU
        weights: 各来源权重，默认全 1.0
        skip_box_thr: 忽略低于此置信度的框

    返回:
        [(class_id, fused_xywh, fused_score, support_count), ...] 按融合置信度降序。
    """
    n_sources = len(sources)
    if n_sources == 0:
        return []
    w_list = [float(w) for w in weights] if weights and len(weights) == n_sources else [1.0] * n_sources
    w_sum = sum(max(w, 0.0) for w in w_list) or 1.0

    # 按类别聚合所有候选框
    by_class: dict[int, list[tuple[Box, float, float]]] = {}
    for src_idx, dets in enumerate(sources):
        sw = max(w_list[src_idx], 0.0)
        if sw <= 0:
            continue
        for cid, box, score in dets:
            sc = clamp01(float(score))
            if sc < skip_box_thr:
                continue
            by_class.setdefault(int(cid), []).append((clip_xywh(box), sc, sw))

    fused_all: list[tuple[int, Box, float, int]] = []
    for cid, items in by_class.items():
        items.sort(key=lambda t: t[1] * t[2], reverse=True)
        clusters: list[list[tuple[Box, float, float]]] = []
        cluster_boxes: list[Box] = []

        for box, score, sw in items:
            best_i = -1
            best_iou = -1.0
            for idx, ref_box in enumerate(cluster_boxes):
                val = iou(box, ref_box)
                if val >= iou_threshold and val > best_iou:
                    best_iou = val
                    best_i = idx
            if best_i >= 0:
                clusters[best_i].append((box, score, sw))
                # 更新加权平均代表框（在 xyxy 空间做加权平均更稳定）
                tw = 0.0
                sx1 = sy1 = sx2 = sy2 = 0.0
                for cb, cs, cw in clusters[best_i]:
                    k = max(cs * cw, 1e-6)
                    x1, y1, x2, y2 = xywh_to_xyxy(cb)
                    sx1 += x1 * k
                    sy1 += y1 * k
                    sx2 += x2 * k
                    sy2 += y2 * k
                    tw += k
                cluster_boxes[best_i] = clip_xywh(xyxy_to_xywh((sx1 / tw, sy1 / tw, sx2 / tw, sy2 / tw)))
            else:
                clusters.append([(box, score, sw)])
                cluster_boxes.append(box)

        for cl, cbox in zip(clusters, cluster_boxes):
            # WBF 融合分数：簇内加权置信度之和 / 总权重（多来源共识越高分数越高）
            conf = sum(cs * cw for _cb, cs, cw in cl) / w_sum
            # 当单来源自身有重复框时，不超过簇内最高分
            max_single = max(cs for _cb, cs, _cw in cl)
            conf = clamp01(min(conf, max_single) if len(cl) == 1 else conf)
            fused_all.append((cid, cbox, round(conf, 6), len(cl)))

    fused_all.sort(key=lambda t: (-t[2], t[0]))
    return fused_all
