"""eval.detect 与 metrics 纯函数的离线单测。

用例里的数值都按 101 点 AP 手算过，注释写清推导过程。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from visionagent.kernel.config import load_config
from visionagent.kernel.errors import InvalidInputError
from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct
from visionagent.shared.labels import Detection
from visionagent.skills.eval.metrics import (
    best_f1_point,
    box_iou,
    compute_ap,
    evaluate_store,
    match_detections,
)

PACKAGES = [
    "visionagent.skills.train",
    "visionagent.skills.export",
    "visionagent.skills.convert",
    "visionagent.skills.eval",
]
CAT, DOG = 0, 1


# --------------------------------------------------------------------------- #
# fixtures / 数据构造
# --------------------------------------------------------------------------- #
@pytest.fixture()
def reg() -> SkillRegistry:
    return SkillRegistry(packages=PACKAGES)


@pytest.fixture()
def cfg(tmp_path):
    return load_config(home=tmp_path)


def write_labels(root: Path, mapping: dict[str, list[str]], classes=("cat", "dog")) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    for name, lines in mapping.items():
        (root / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return root


def make_eval_case(root: Path) -> tuple[Path, Path]:
    """2 图 × 2 类：cat 2 GT / 3 预测（2 TP + 1 FP），dog 2 GT / 2 预测（1 TP + 1 FP，漏 1）。"""
    gt = write_labels(root / "gt", {
        "img1": ["0 0.200000 0.200000 0.100000 0.100000",
                 "1 0.200000 0.700000 0.100000 0.100000"],
        "img2": ["0 0.600000 0.600000 0.100000 0.100000",
                 "1 0.600000 0.200000 0.100000 0.100000"],
    })
    pred = write_labels(root / "pred", {
        "img1": ["0 0.200000 0.200000 0.100000 0.100000 0.900000",  # cat TP
                 "0 0.900000 0.900000 0.100000 0.100000 0.500000",  # cat FP（远处）
                 "1 0.900000 0.100000 0.100000 0.100000 0.400000"],  # dog FP（远处）
        "img2": ["0 0.600000 0.600000 0.100000 0.100000 0.800000",  # cat TP
                 "1 0.600000 0.200000 0.100000 0.100000 0.700000"],  # dog TP
    })
    return gt, pred


def run_eval(reg, cfg, tmp_path, inputs, params=None, tag="eval"):
    workdir = tmp_path / f"work-{tag}"
    workdir.mkdir(parents=True, exist_ok=True)
    return run_skill_direct("eval.detect", inputs=inputs, params=params or {},
                            workdir=workdir, config=cfg, registry=reg)


# --------------------------------------------------------------------------- #
# 纯函数：IoU / 匹配
# --------------------------------------------------------------------------- #
def test_box_iou_basics():
    assert box_iou((0.5, 0.5, 0.2, 0.2), (0.5, 0.5, 0.2, 0.2)) == pytest.approx(1.0)
    assert box_iou((0.1, 0.1, 0.1, 0.1), (0.9, 0.9, 0.1, 0.1)) == 0.0
    # a: x∈[0.4,0.6], b: x∈[0.5,0.7]，交集 0.1×0.2=0.02，并集 0.04+0.04-0.02=0.06 → 1/3
    assert box_iou((0.5, 0.5, 0.2, 0.2), (0.6, 0.5, 0.2, 0.2)) == pytest.approx(1 / 3)


def test_match_detections_one_to_one():
    gt = [
        {"class_id": CAT, "xywh": (0.5, 0.5, 0.2, 0.2), "score": None},
        {"class_id": CAT, "xywh": (0.8, 0.8, 0.2, 0.2), "score": None},
    ]
    pred = [
        {"class_id": CAT, "xywh": (0.5, 0.5, 0.2, 0.2), "score": 0.9},   # 命中第一个
        {"class_id": CAT, "xywh": (0.5, 0.5, 0.2, 0.2), "score": 0.8},   # 重合但已被占用 → FP
        {"class_id": CAT, "xywh": (0.1, 0.1, 0.05, 0.05), "score": 0.7},  # 远处 → FP
    ]
    res = match_detections(gt, pred, 0.5)
    assert res.tp == 1 and res.fp == 2 and res.fn == 1
    assert [r.tp for r in res.records] == [True, False, False]

    # 类别不同不匹配
    res2 = match_detections(gt, [{"class_id": DOG, "xywh": (0.5, 0.5, 0.2, 0.2), "score": 0.9}], 0.5)
    assert res2.tp == 0 and res2.fp == 1 and res2.fn == 2

    # IoU 恰好等于阈值（1/3）时，用 0.33 阈值应命中
    res3 = match_detections(
        [{"class_id": CAT, "xywh": (0.5, 0.5, 0.2, 0.2), "score": None}],
        [{"class_id": CAT, "xywh": (0.6, 0.5, 0.2, 0.2), "score": 0.9}],
        0.33,
    )
    assert res3.tp == 1


def test_match_detections_accepts_detection_objects():
    gt = [Detection(CAT, (0.5, 0.5, 0.2, 0.2))]
    pred = [Detection(CAT, (0.5, 0.5, 0.2, 0.2), score=0.9)]
    res = match_detections(gt, pred, 0.5)
    assert res.tp == 1 and res.fn == 0


# --------------------------------------------------------------------------- #
# 纯函数：101 点 AP
# --------------------------------------------------------------------------- #
def test_compute_ap_boundaries():
    # 1 个 GT 全命中：所有 recall 采样点都能插值到 precision=1 → AP=1
    assert compute_ap([True], 1) == pytest.approx(1.0)
    # 1 个 GT 全误检：AP=0
    assert compute_ap([False], 1) == pytest.approx(0.0)
    # 空预测 / 无 GT：都返回 0，不崩
    assert compute_ap([], 3) == pytest.approx(0.0)
    assert compute_ap([True], 0) == pytest.approx(0.0)


def test_compute_ap_101_point_interpolation():
    # 2 个 GT：1 TP 后 1 FP ⇒ recall 只到 0.5，precision 包络在 r<=0.5 时为 1，r>0.5 时为 0
    # 101 个采样点里 r=0.00..0.50 共 51 个得 1 分 ⇒ AP = 51/101
    assert compute_ap([True, False], 2) == pytest.approx(51 / 101, rel=1e-9)
    # 2 个 GT 全命中：AP=1
    assert compute_ap([True, True], 2) == pytest.approx(1.0)
    # 先 FP 再 TP（2 GT）：r=0 时 p=0，r=0.5 时 p=0.5 ⇒ 插值包络 r<=0.5 时为 0.5
    # ⇒ AP = 51 * 0.5 / 101
    assert compute_ap([False, True], 2) == pytest.approx(0.5 * 51 / 101, rel=1e-9)


def test_best_f1_point():
    gt = [Detection(CAT, (0.5, 0.5, 0.1, 0.1)) for _ in range(2)]
    pred = [Detection(CAT, (0.5, 0.5, 0.1, 0.1), score=0.9),
            Detection(CAT, (0.5, 0.5, 0.1, 0.1), score=0.8)]
    res = match_detections(gt, pred, 0.5)
    point = best_f1_point(res.records, 2)
    assert point["precision"] == pytest.approx(1.0)
    assert point["recall"] == pytest.approx(1.0)
    assert point["f1"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# eval.detect：主用例（数值手算）
# --------------------------------------------------------------------------- #
def test_eval_detect_hand_computed(reg, cfg, tmp_path):
    gt_dir, pred_dir = make_eval_case(tmp_path)
    res = run_eval(reg, cfg, tmp_path, {"gt": str(gt_dir), "pred": str(pred_dir)},
                   {"iou_threshold": 0.5}, tag="hand")

    # cat: 2 GT，按分数 0.9(TP) 0.8(TP) 0.5(FP) ⇒ 每个 recall 点 p=1 ⇒ AP50=1
    # dog: 2 GT，按分数 0.7(TP) 0.4(FP) ⇒ recall 只到 0.5 ⇒ AP50=51/101
    # mAP50 = (1 + 51/101) / 2 = 76/101
    expected_map = 76 / 101
    assert res.metrics["mAP50"] == pytest.approx(expected_map, rel=1e-6)
    # 所有 TP 的 IoU 都是 1.0，FP 与 GT 无交集 ⇒ 十个 IoU 阈值下 AP 相同
    assert res.metrics["mAP50_95"] == pytest.approx(expected_map, rel=1e-6)
    # 全局最佳 F1 工作点：阈值 0.7 时 tp=3 fp=0（4 个 GT）⇒ P=1, R=0.75, F1=6/7
    assert res.metrics["precision"] == pytest.approx(1.0)
    assert res.metrics["recall"] == pytest.approx(0.75)
    assert res.metrics["f1"] == pytest.approx(6 / 7, rel=1e-6)
    assert res.metrics["images"] == 2
    assert res.metrics["gt_boxes"] == 4
    assert res.metrics["pred_boxes"] == 5

    per_class = {row["class"]: row for row in res.outputs["per_class"]}
    assert per_class["cat"]["ap50"] == pytest.approx(1.0)
    assert per_class["cat"]["gt_boxes"] == 2 and per_class["cat"]["pred_boxes"] == 3
    assert per_class["cat"]["precision"] == pytest.approx(1.0)
    assert per_class["cat"]["recall"] == pytest.approx(1.0)
    assert per_class["dog"]["ap50"] == pytest.approx(51 / 101, rel=1e-6)
    assert per_class["dog"]["gt_boxes"] == 2 and per_class["dog"]["pred_boxes"] == 2
    assert per_class["dog"]["recall"] == pytest.approx(0.5)

    curve = json.loads(res.outputs["pr_curve"].abs_path().read_text(encoding="utf-8"))
    cat_curve = curve["classes"]["cat"]
    assert cat_curve["recall"] == pytest.approx([0.5, 1.0, 1.0])
    assert cat_curve["precision"] == pytest.approx([1.0, 1.0, 2 / 3])
    assert "简化版" in curve["note"]

    metrics_doc = json.loads(res.outputs["metrics"].abs_path().read_text(encoding="utf-8"))
    assert metrics_doc["mAP50"] == pytest.approx(expected_map, rel=1e-6)
    summary = json.loads(res.outputs["summary"].abs_path().read_text(encoding="utf-8"))
    assert summary["inferred"] is False and summary["pred_source"] == "input"


def test_eval_detect_empty_predictions(reg, cfg, tmp_path):
    gt_dir, _ = make_eval_case(tmp_path)
    empty_pred = tmp_path / "pred_empty"
    empty_pred.mkdir()
    (empty_pred / "classes.txt").write_text("cat\ndog\n", encoding="utf-8")
    for name in ("img1", "img2"):
        (empty_pred / f"{name}.txt").write_text("", encoding="utf-8")

    res = run_eval(reg, cfg, tmp_path, {"gt": str(gt_dir), "pred": str(empty_pred)},
                   {"iou_threshold": 0.5}, tag="empty")
    assert res.metrics["mAP50"] == 0.0
    assert res.metrics["mAP50_95"] == 0.0
    assert res.metrics["recall"] == 0.0
    assert res.metrics["precision"] == 0.0
    assert res.metrics["gt_boxes"] == 4 and res.metrics["pred_boxes"] == 0
    for row in res.outputs["per_class"]:
        assert row["ap50"] == 0.0 and row["recall"] == 0.0


def test_eval_detect_missing_score_warns(reg, cfg, tmp_path):
    gt_dir, _ = make_eval_case(tmp_path)
    pred_dir = write_labels(tmp_path / "pred_noscore", {
        "img1": ["0 0.200000 0.200000 0.100000 0.100000",
                 "0 0.900000 0.900000 0.100000 0.100000"],
        "img2": ["0 0.600000 0.600000 0.100000 0.100000"],
    })
    res = run_eval(reg, cfg, tmp_path, {"gt": str(gt_dir), "pred": str(pred_dir)},
                   {"iou_threshold": 0.5}, tag="noscore")
    assert any("score" in w for w in res.warnings)
    # 缺 score 按 1.0 处理：cat 三个预测全部排序在最前，仍有 2 TP
    assert res.metrics["pred_boxes"] == 3
    assert 0.0 < res.metrics["mAP50"] <= 1.0


def test_eval_detect_requires_pred_or_model(reg, cfg, tmp_path):
    gt_dir, _ = make_eval_case(tmp_path)
    with pytest.raises(InvalidInputError) as exc:
        run_eval(reg, cfg, tmp_path, {"gt": str(gt_dir)}, tag="missing")
    assert "pred" in str(exc.value)


def test_eval_detect_min_images(reg, cfg, tmp_path):
    gt_dir, pred_dir = make_eval_case(tmp_path)
    with pytest.raises(InvalidInputError) as exc:
        run_eval(reg, cfg, tmp_path, {"gt": str(gt_dir), "pred": str(pred_dir)},
                 {"min_images": 5}, tag="minimg")
    assert "min_images" in str(exc.value)


def test_eval_detect_model_mode_mock(reg, cfg, tmp_path):
    """model 模式 + mock 推理：预测由 GT 抖动生成，应得满分（4 个 GT 全命中）。"""
    gt_dir, _ = make_eval_case(tmp_path)
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    for name in ("img1", "img2"):
        Image.new("RGB", (100, 100), (30, 60, 90)).save(images_dir / f"{name}.png")
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"FAKE")

    res = run_eval(reg, cfg, tmp_path,
                   {"gt": str(gt_dir), "images": str(images_dir), "model": str(model_path)},
                   {"backend": "mock"}, tag="modelmode")
    assert res.metrics["mAP50"] == pytest.approx(1.0)
    assert res.data["summary"]["inferred"] is True
    assert res.data.get("pred_labels") is not None
    assert res.data["pred_labels"].abs_path().is_dir()
    assert any("mock" in w.lower() for w in res.warnings)


# --------------------------------------------------------------------------- #
# 直接测 evaluate_store（不经过 skill / 产物）
# --------------------------------------------------------------------------- #
def test_evaluate_store_direct(tmp_path):
    from visionagent.shared.labels import ClassMap, Detection, LabelStore

    gt = LabelStore(class_map=ClassMap(["cat", "dog"]))
    pred = LabelStore(class_map=ClassMap(["cat", "dog"]))
    gt.add("a", [Detection(CAT, (0.5, 0.5, 0.2, 0.2))])
    pred.add("a", [Detection(CAT, (0.5, 0.5, 0.2, 0.2), score=0.9)])
    result = evaluate_store(gt, pred)
    assert result["map50"] == pytest.approx(1.0)
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)
    assert result["gt_boxes"] == 1 and result["pred_boxes"] == 1
