"""检测评估的纯函数实现：匹配、AP 曲线、逐类指标。

本模块**不依赖** torch / ultralytics / numpy，只有标准库 + 平台内部的数据模型，
因此可以脱离模型环境单独单测（见 tests/unit/test_eval_skills.py）。

简化点（相对标准 COCO 评估，权衡“无依赖 + 可解释”）：
1. 逐图逐类**贪心匹配**：预测按置信度降序，每条预测取「尚未匹配且 IoU 最大」的 GT，
   一对一匹配，不做 Hungarian / 多阈值分配；
2. AP 采用 **101 点 recall 插值**（与 COCO 口径一致）；`compute_ap` 假定输入的
   TP 标记已按置信度降序排列；
3. mAP50-95 为 0.5:0.05:0.95 共 10 个 IoU 阈值下 AP 的算术平均；
   匹配在每个阈值下重算，但**不区分 small / medium / large**，也不处理 iscrowd/ignore；
4. 整体 P/R/F1 取「全局置信度扫描下 F1 最高」的工作点（micro 汇总），
   逐类 P/R/F1 取该类自己的最佳工作点，二者口径不同，报告中已注明。
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

# 标准 10 个 IoU 阈值：0.50, 0.55, ..., 0.95
STD_IOU_THRESHOLDS: tuple[float, ...] = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
DEFAULT_N_POINTS = 101


# --------------------------------------------------------------------------- #
# 基础几何
# --------------------------------------------------------------------------- #
def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """归一化中心点 xywh 的 IoU（与 shared.geometry.iou 同口径，这里自带实现保持零依赖）。"""
    ax1, ay1 = a[0] - a[2] / 2.0, a[1] - a[3] / 2.0
    ax2, ay2 = a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    bx1, by1 = b[0] - b[2] / 2.0, b[1] - b[3] / 2.0
    bx2, by2 = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _get(det: Any, key: str) -> Any:
    """同时兼容 Detection 对象与 dict（便于纯函数单测）。"""
    if isinstance(det, dict):
        return det.get(key)
    return getattr(det, key)


def _class_id(det: Any) -> int:
    return int(_get(det, "class_id"))


def _xywh(det: Any) -> tuple[float, float, float, float]:
    box = _get(det, "xywh")
    return (float(box[0]), float(box[1]), float(box[2]), float(box[3]))


def _score(det: Any) -> float:
    """缺失 score 的预测按 1.0 处理（与 COCO 评估前先排序的语义一致）。"""
    s = _get(det, "score")
    return 1.0 if s is None else float(s)


# --------------------------------------------------------------------------- #
# 匹配
# --------------------------------------------------------------------------- #
@dataclass
class PredRecord:
    """一条预测的匹配结果（按置信度降序排列后使用）。"""

    class_id: int
    score: float
    tp: bool
    gt_index: int = -1


@dataclass
class MatchResult:
    records: list[PredRecord] = field(default_factory=list)
    tp: int = 0
    fp: int = 0
    fn: int = 0
    per_class: dict[int, dict[str, int]] = field(default_factory=dict)


def match_detections(
    gt: Iterable[Any],
    pred: Iterable[Any],
    iou_threshold: float = 0.5,
    *,
    class_agnostic: bool = False,
    max_dets: int = 100,
) -> MatchResult:
    """对单张图做贪心一对一匹配。

    - `pred` 先按 score 降序，最多保留 `max_dets` 条（模拟 COCO 的 maxDets 截断）；
    - 每条预测在同类（或 class_agnostic 时任意类）未匹配 GT 里找 IoU 最大者，
      `IoU >= iou_threshold` 记为 TP，否则 FP；
    - 未被匹配的 GT 记为 FN。
    """
    gt_list = list(gt)
    pred_list = list(pred)
    order = sorted(range(len(pred_list)), key=lambda i: (-_score(pred_list[i]), i))
    if max_dets is not None and max_dets > 0:
        order = order[:max_dets]

    used: set[int] = set()
    result = MatchResult()
    per_class: dict[int, dict[str, int]] = {}
    threshold = float(iou_threshold) - 1e-12

    for idx in order:
        det = pred_list[idx]
        pc = -1 if class_agnostic else _class_id(det)
        pbox = _xywh(det)
        best_iou = -1.0
        best_gt = -1
        for j, g in enumerate(gt_list):
            if j in used:
                continue
            if not class_agnostic and _class_id(g) != pc:
                continue
            value = box_iou(pbox, _xywh(g))
            if value >= threshold and value > best_iou:
                best_iou = value
                best_gt = j
        bucket = per_class.setdefault(pc, {"tp": 0, "fp": 0, "fn": 0})
        if best_gt >= 0:
            used.add(best_gt)
            result.records.append(PredRecord(pc, _score(det), True, best_gt))
            bucket["tp"] += 1
            result.tp += 1
        else:
            result.records.append(PredRecord(pc, _score(det), False))
            bucket["fp"] += 1
            result.fp += 1

    for j, g in enumerate(gt_list):
        if j in used:
            continue
        gc = -1 if class_agnostic else _class_id(g)
        bucket = per_class.setdefault(gc, {"tp": 0, "fp": 0, "fn": 0})
        bucket["fn"] += 1
        result.fn += 1

    result.per_class = per_class
    return result


# --------------------------------------------------------------------------- #
# 混淆矩阵
# --------------------------------------------------------------------------- #
def confusion_matrix_from_stores(
    gt,
    pred,
    class_names: Sequence[str],
    *,
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.25,
    max_dets: int = 100,
) -> dict[str, Any]:
    """类别无关匹配后统计「真实类别 × 预测类别」，得到混淆矩阵。

    与 `match_detections` 的区别：那里要求同类才算 TP（AP 的定义），
    而混淆矩阵恰恰要看**错分成哪一类**，所以这里不限制类别，只按 IoU 选最佳 GT。

    矩阵最后一维是「背景」：
    - 行=背景、列=类别：误检（没有对应 GT，却预测出框）
    - 行=类别、列=背景：漏检
    """
    n = len(class_names)
    size = n + 1
    matrix = [[0 for _ in range(size)] for _ in range(size)]
    bg = n

    def _name(cid: int) -> int:
        return cid if 0 <= cid < n else -1

    image_names = sorted(set(gt.images) | set(pred.images))
    for name in image_names:
        g = gt.images.get(name)
        p = pred.images.get(name)
        gt_list = list(g.detections) if g is not None else []
        pred_list = [
            d for d in (p.detections if p is not None else [])
            if _score(d) >= conf_threshold
        ]
        pred_list.sort(key=lambda d: -_score(d))
        pred_list = pred_list[:max_dets]

        used: set[int] = set()
        for det in pred_list:
            pc = _name(_class_id(det))
            if pc < 0:
                continue  # 越界预测类不污染 matrix[bg][bg]
            pbox = _xywh(det)
            # 优先匹配同类 GT（避免重叠多类 GT 时把正确检测误计入跨类混淆）
            best_same_iou, best_same_j = -1.0, -1
            best_any_iou, best_any_j = -1.0, -1
            for j, gdet in enumerate(gt_list):
                if j in used:
                    continue
                value = box_iou(pbox, _xywh(gdet))
                if value >= iou_threshold - 1e-12:
                    if _name(_class_id(gdet)) == pc and value > best_same_iou:
                        best_same_iou, best_same_j = value, j
                    if value > best_any_iou:
                        best_any_iou, best_any_j = value, j
            best_j = best_same_j if best_same_j >= 0 else best_any_j
            if best_j >= 0:
                used.add(best_j)
                gc = _name(_class_id(gt_list[best_j]))
                matrix[gc if gc >= 0 else bg][pc] += 1
            else:
                matrix[bg][pc] += 1

        for j, gdet in enumerate(gt_list):
            if j not in used:
                gc = _name(_class_id(gdet))
                if gc >= 0:
                    matrix[gc][bg] += 1

    labels = list(class_names)[:n] + ["背景"]
    per_class_accuracy = []
    for i in range(n):
        row = matrix[i]
        total = sum(row)
        col_total = sum(matrix[r][i] for r in range(size))
        rec_val = _round(row[i] / total) if total else None
        prec_val = _round(row[i] / col_total) if col_total else None
        per_class_accuracy.append({
            "class": labels[i],
            "total": total,
            "correct": row[i],
            "accuracy": rec_val,
            "recall": rec_val,
            "precision": prec_val,
        })

    return {
        "classes": labels,
        "matrix": matrix,
        "iou_threshold": float(iou_threshold),
        "conf_threshold": float(conf_threshold),
        "per_class_accuracy": per_class_accuracy,
        "total": sum(sum(r) for r in matrix),
    }


# --------------------------------------------------------------------------- #
# AP / PR
# --------------------------------------------------------------------------- #
def compute_ap(tp_flags: Sequence[bool], n_gt: int, n_points: int = DEFAULT_N_POINTS) -> float:
    """101 点插值 AP。

    参数
    ----
    tp_flags: 按**置信度降序**排列的 TP 标记（True=命中，False=误检）。
    n_gt:     该类 GT 总数；为 0 时返回 0.0（无可召回目标）。
    n_points: 采样点数，COCO 用 101（recall = 0, 0.01, ..., 1.0）。

    实现为 all-points 插值：p_interp(r) = max_{r' >= r} p(r')，
    再对 101 个 recall 采样点求平均。
    """
    flags = [bool(f) for f in tp_flags]
    if n_gt <= 0 or not flags:
        return 0.0

    precisions: list[float] = []
    recalls: list[float] = []
    tp = 0
    fp = 0
    for flag in flags:
        if flag:
            tp += 1
        else:
            fp += 1
        precisions.append(tp / (tp + fp))
        recalls.append(min(1.0, tp / float(n_gt)))

    # 从右往左做 precision 包络
    envelope = [0.0] * len(precisions)
    best = 0.0
    for i in range(len(precisions) - 1, -1, -1):
        best = max(best, precisions[i])
        envelope[i] = best

    total = 0.0
    for k in range(n_points):
        r = k / (n_points - 1) if n_points > 1 else 1.0
        idx = bisect.bisect_left(recalls, r - 1e-12)
        total += envelope[idx] if idx < len(envelope) else 0.0
    return total / n_points


def curve_points(
    records: Sequence[PredRecord], n_gt: int
) -> dict[str, list[float]]:
    """把按置信度降序的预测记录转成 PR 曲线数组（供前端直接画图）。"""
    recalls: list[float] = []
    precisions: list[float] = []
    scores: list[float] = []
    tp = 0
    fp = 0
    for rec in sorted(records, key=lambda r: (-r.score, r.class_id)):
        if rec.tp:
            tp += 1
        else:
            fp += 1
        precisions.append(round(tp / (tp + fp), 6) if (tp + fp) else 0.0)
        recalls.append(round(min(1.0, tp / float(n_gt)), 6) if n_gt > 0 else 0.0)
        scores.append(round(rec.score, 6))
    return {"recall": recalls, "precision": precisions, "scores": scores}


def best_f1_point(
    records: Sequence[PredRecord], n_gt: int
) -> dict[str, float | None]:
    """在置信度扫描中取 F1 最高的工作点（返回 precision / recall / f1 / 阈值）。"""
    ordered = sorted(records, key=lambda r: (-r.score, r.class_id))
    tp = 0
    fp = 0
    best: dict[str, float | None] = {
        "precision": 0.0, "recall": 0.0, "f1": 0.0, "score_threshold": None,
    }
    best_f1 = -1.0
    n_rec = len(ordered)
    for i, rec in enumerate(ordered):
        if rec.tp:
            tp += 1
        else:
            fp += 1
        # 同分预测必须在同一阈值组末尾统一评估，避免截取同分前缀造成乐观偏差
        if i + 1 < n_rec and abs(ordered[i + 1].score - rec.score) <= 1e-12:
            continue
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = min(1.0, tp / float(n_gt)) if n_gt > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        if f1 > best_f1 + 1e-12:
            best_f1 = f1
            best = {
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
                "score_threshold": round(rec.score, 6),
            }
    return best


# --------------------------------------------------------------------------- #
# 整个数据集
# --------------------------------------------------------------------------- #
def _round(value: float, ndigits: int = 6) -> float:
    return round(float(value), ndigits)


def _is_generic_class_map(names: Sequence[str]) -> bool:
    return not names or all(n.startswith("class_") and n[6:].isdigit() for n in names)


def _align_pred_class_id(
    det: Any,
    gt_names: Sequence[str],
    pred_names: Sequence[str],
    gt_by_norm: dict[str, int],
) -> tuple[int, bool]:
    """按类名把 pred 类别对齐到 gt.class_map（仅在两侧都有真实类名且存在差异时生效）。"""
    cid = _class_id(det)
    if _is_generic_class_map(gt_names) or _is_generic_class_map(pred_names):
        return cid, True
    if list(gt_names) == list(pred_names):
        return cid, True
    pname = getattr(det, "class_name", None) or (pred_names[cid] if 0 <= cid < len(pred_names) else "")
    norm = str(pname).strip().lower()
    if norm in gt_by_norm:
        return gt_by_norm[norm], True
    return cid, False


def _tide_error_breakdown(
    per_image: list[tuple[str, list[Any], list[Any], int | None, int | None]],
    *,
    iou_threshold: float,
    conf_threshold: float = 0.25,
    max_dets: int = 100,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """TIDE 风格检测错误归因：正确(tp)/分类错(cls)/定位偏(loc)/重复框(dup)/背景误检(bg)/漏检(fn)。"""
    counts = {"tp": 0, "cls": 0, "loc": 0, "dup": 0, "bg": 0, "fn": 0}
    per_image_err: list[dict[str, Any]] = []
    loc_floor = 0.1
    for name, gt_dets, pred_dets, _w, _h in per_image:
        preds = [d for d in pred_dets if _score(d) >= conf_threshold]
        preds.sort(key=lambda d: -_score(d))
        preds = preds[:max_dets]
        used_gt: set[int] = set()
        img_err = 0
        for det in preds:
            pc = _class_id(det)
            pbox = _xywh(det)
            best_same_unmatched = (-1.0, -1)
            best_same_any = -1.0
            best_other_any = -1.0
            for j, g in enumerate(gt_dets):
                val = box_iou(pbox, _xywh(g))
                if _class_id(g) == pc:
                    if val > best_same_any:
                        best_same_any = val
                    if j not in used_gt and val > best_same_unmatched[0]:
                        best_same_unmatched = (val, j)
                elif val > best_other_any:
                    best_other_any = val
            if best_same_unmatched[0] >= iou_threshold - 1e-12:
                used_gt.add(best_same_unmatched[1])
                counts["tp"] += 1
            elif best_same_any >= iou_threshold - 1e-12:
                counts["dup"] += 1
                img_err += 1
            elif best_same_any >= loc_floor:
                counts["loc"] += 1
                img_err += 1
            elif best_other_any >= iou_threshold - 1e-12:
                counts["cls"] += 1
                img_err += 1
            else:
                counts["bg"] += 1
                img_err += 1
        fn = len(gt_dets) - len(used_gt)
        counts["fn"] += fn
        img_err += fn
        if img_err > 0:
            per_image_err.append({"image": name, "errors": img_err, "fn": fn, "gt": len(gt_dets), "pred": len(preds)})
    per_image_err.sort(key=lambda x: (-x["errors"], x["image"]))
    return counts, per_image_err[:50]


def _scale_ap(
    per_image: list[tuple[str, list[Any], list[Any], int | None, int | None]],
    *,
    iou_threshold: float,
    max_dets: int,
    class_agnostic: bool,
) -> dict[str, float | None]:
    """COCO 尺度分桶 AP（小 < 32^2，中 32^2..96^2，大 >= 96^2 像素面积）。"""
    sized = [(n, g, p, w, h) for n, g, p, w, h in per_image if w and h]
    if not sized:
        return {"small": None, "medium": None, "large": None}
    buckets = {
        "small": (0.0, 32.0 * 32.0),
        "medium": (32.0 * 32.0, 96.0 * 96.0),
        "large": (96.0 * 96.0, float("inf")),
    }
    out: dict[str, float | None] = {}
    for label, (lo, hi) in buckets.items():
        recs: list[PredRecord] = []
        n_gt = 0
        for _n, gt_dets, pred_dets, w, h in sized:
            scale = float(w) * float(h)
            g_sub = [d for d in gt_dets if lo <= (d.xywh[2] * d.xywh[3] * scale) < hi]
            p_sub = [d for d in pred_dets if lo <= (d.xywh[2] * d.xywh[3] * scale) < hi]
            n_gt += len(g_sub)
            matched = match_detections(g_sub, p_sub, iou_threshold, class_agnostic=class_agnostic, max_dets=max_dets)
            recs.extend(matched.records)
        if n_gt == 0:
            out[label] = None
        else:
            ordered = sorted(recs, key=lambda r: (-r.score, r.class_id))
            out[label] = _round(compute_ap([r.tp for r in ordered], n_gt))
    return out


def evaluate_store(
    gt,
    pred,
    *,
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.001,
    max_dets: int = 100,
    class_agnostic: bool = False,
    iou_thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """在 LabelStore 级别评估，返回 mAP / P/R/F1 / per_class / pr_curve / scale_ap / error_breakdown。

    `gt` / `pred` 需要提供 `.images`（dict[name -> ImageLabels]）与 `.class_map`，
    即 shared.labels.LabelStore 的接口。图片按名字取并集：只在 pred 出现的图里的
    预测全部记为 FP，只在 gt 出现的图全部记为 FN。
    """
    from ...shared.labels import Detection

    thresholds = sorted({
        round(float(t), 4)
        for t in ([float(iou_threshold)] + list(STD_IOU_THRESHOLDS) + list(iou_thresholds or []))
    })
    warnings: list[str] = []
    image_names = sorted(set(gt.images) | set(pred.images))
    gt_names = list(getattr(getattr(gt, "class_map", None), "names", None) or [])
    pred_names = list(getattr(getattr(pred, "class_map", None), "names", None) or [])
    gt_by_norm = {n.strip().lower(): i for i, n in enumerate(gt_names)}
    remapped_count = 0
    unmapped_classes: set[str] = set()

    # 预过滤：低置信度预测丢弃；缺失 score 按 1.0 并给出 warning；自动按类名对齐 pred→gt
    per_image: list[tuple[str, list[Any], list[Any], int | None, int | None]] = []
    unscored = 0
    for name in image_names:
        g = gt.images.get(name)
        p = pred.images.get(name)
        gt_dets = list(g.detections) if g is not None else []
        w = getattr(g, "width", None) or getattr(p, "width", None)
        h = getattr(g, "height", None) or getattr(p, "height", None)
        pred_dets: list[Any] = []
        for det in (p.detections if p is not None else []):
            score = _score(det)
            orig_cid = _class_id(det)
            aligned_cid, mapped_ok = _align_pred_class_id(det, gt_names, pred_names, gt_by_norm)
            if not mapped_ok:
                pname = getattr(det, "class_name", None) or (
                    pred_names[orig_cid] if 0 <= orig_cid < len(pred_names) else f"class_{orig_cid}"
                )
                unmapped_classes.add(str(pname))
                continue
            if aligned_cid != orig_cid:
                remapped_count += 1
            if getattr(det, "score", None) is None:
                unscored += 1
                det = Detection(aligned_cid, det.xywh, score, gt_names[aligned_cid] if 0 <= aligned_cid < len(gt_names) else det.class_name, dict(det.attrs))
            elif aligned_cid != orig_cid:
                det = Detection(aligned_cid, det.xywh, score, gt_names[aligned_cid] if 0 <= aligned_cid < len(gt_names) else det.class_name, dict(det.attrs))
            if score < conf_threshold:
                continue
            pred_dets.append(det)
        per_image.append((name, gt_dets, pred_dets, w, h))
    if unscored:
        warnings.append(f"{unscored} 条预测缺少 score，已按 1.0 处理（会影响 PR 曲线排序）")
    if remapped_count:
        warnings.append(f"已按类别名将 {remapped_count} 条预测的 class_id 自动对齐到 GT 类别表")
    if unmapped_classes:
        warnings.append(f"预测中包含 GT 未定义的类别（已忽略）：{', '.join(sorted(unmapped_classes)[:8])}")

    # 逐 IoU 阈值累计
    per_threshold: dict[float, dict[str, Any]] = {}
    for thr in thresholds:
        by_class: dict[int, list[PredRecord]] = {}
        gt_counts: dict[int, int] = {}
        all_records: list[PredRecord] = []
        for _name, gt_dets, pred_dets, _w, _h in per_image:
            matched = match_detections(
                gt_dets, pred_dets, thr,
                class_agnostic=class_agnostic, max_dets=max_dets,
            )
            for rec in matched.records:
                by_class.setdefault(rec.class_id, []).append(rec)
                all_records.append(rec)
            for cid, bucket in matched.per_class.items():
                gt_counts[cid] = gt_counts.get(cid, 0) + bucket["tp"] + bucket["fn"]
        ap_by_class = {
            cid: compute_ap([r.tp for r in sorted(recs, key=lambda r: (-r.score, r.class_id))],
                            gt_counts.get(cid, 0))
            for cid, recs in by_class.items()
        }
        for cid, count in gt_counts.items():
            ap_by_class.setdefault(cid, 0.0)
        per_threshold[thr] = {
            "ap": ap_by_class,
            "gt_counts": gt_counts,
            "records": all_records,
        }

    def _closest_threshold(value: float) -> float:
        return min(per_threshold, key=lambda t: abs(t - value))

    key_05 = _closest_threshold(0.5)
    key_op = _closest_threshold(float(iou_threshold))
    ref_05 = per_threshold[key_05]
    ref_op = per_threshold[key_op]
    gt_counts_op: dict[int, int] = ref_op["gt_counts"]

    # 所有出现过的类别（GT 或预测）
    class_ids = sorted(set(gt_counts_op) | {r.class_id for r in ref_op["records"]})
    classes_with_gt = [c for c in class_ids if gt_counts_op.get(c, 0) > 0]

    # 每类 AP50 / mAP50-95
    ap50_by_class = {c: ref_05["ap"].get(c, 0.0) for c in class_ids}
    ap_op_by_class = {c: ref_op["ap"].get(c, 0.0) for c in class_ids}
    ap_mean_by_class = {
        c: sum(per_threshold[_closest_threshold(t)]["ap"].get(c, 0.0) for t in STD_IOU_THRESHOLDS) / len(STD_IOU_THRESHOLDS)
        for c in class_ids
    }
    map50 = (sum(ap50_by_class[c] for c in classes_with_gt) / len(classes_with_gt)) if classes_with_gt else 0.0
    map_5095 = (sum(ap_mean_by_class[c] for c in classes_with_gt) / len(classes_with_gt)) if classes_with_gt else 0.0

    # 整体 P/R/F1：按用户指定 iou_threshold 的工作点计算（默认 0.50）
    micro = best_f1_point(ref_op["records"], sum(gt_counts_op.values()))

    def class_name(cid: int) -> str:
        if cid < 0:
            return "all"
        try:
            if cid < len(gt.class_map):
                return gt.class_map.name_of(cid)
            if cid < len(pred.class_map):
                return pred.class_map.name_of(cid)
        except Exception:  # pragma: no cover - 防御性
            pass
        return f"class_{cid}"

    per_class: list[dict[str, Any]] = []
    pr_curve: dict[str, Any] = {}
    for cid in class_ids:
        records = [r for r in ref_op["records"] if r.class_id == cid]
        point = best_f1_point(records, gt_counts_op.get(cid, 0))
        name = class_name(cid)
        per_class.append({
            "class": name,
            "class_id": cid,
            "ap50": _round(ap50_by_class.get(cid, 0.0)),
            "ap_at_iou": _round(ap_op_by_class.get(cid, 0.0)),
            "ap": _round(ap_mean_by_class.get(cid, 0.0)),
            "precision": point["precision"],
            "recall": point["recall"],
            "f1": point["f1"],
            "gt_boxes": int(gt_counts_op.get(cid, 0)),
            "pred_boxes": len(records),
        })
        curve = curve_points(records, gt_counts_op.get(cid, 0))
        curve["ap50"] = _round(ap50_by_class.get(cid, 0.0))
        curve["ap_at_iou"] = _round(ap_op_by_class.get(cid, 0.0))
        curve["num_gt"] = int(gt_counts_op.get(cid, 0))
        pr_curve[name] = curve

    error_breakdown, worst_images = _tide_error_breakdown(
        per_image,
        iou_threshold=float(iou_threshold),
        conf_threshold=max(0.25, float(conf_threshold)),
        max_dets=max_dets,
    )
    scale_ap = _scale_ap(
        per_image,
        iou_threshold=float(iou_threshold),
        max_dets=max_dets,
        class_agnostic=class_agnostic,
    )

    if not classes_with_gt:
        warnings.append("GT 中没有任何标注框，mAP 无定义（按 0 处理）")

    return {
        "map50": _round(map50),
        "map": _round(map_5095),
        "precision": micro["precision"],
        "recall": micro["recall"],
        "f1": micro["f1"],
        "per_class": per_class,
        "pr_curve": pr_curve,
        "scale_ap": scale_ap,
        "error_breakdown": error_breakdown,
        "worst_images": worst_images,
        "images": len(image_names),
        "gt_boxes": int(sum(gt_counts_op.values())),
        "pred_boxes": int(len(ref_op["records"])),
        "iou_threshold": float(iou_threshold),
        "iou_thresholds": list(STD_IOU_THRESHOLDS),
        "class_agnostic": bool(class_agnostic),
        "warnings": warnings,
        "note": (
            "COCO 风格评估：类别名对齐 + 101 点 AP 插值 + mAP50-95 十阈值平均 + "
            "小/中/大目标分尺度 AP + TIDE 错误归因（分类/定位/重复/误检/漏检）。"
        ),
    }


SKILLS: list[Any] = []  # 本模块只放纯函数，不注册 skill
