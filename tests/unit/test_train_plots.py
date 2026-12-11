"""训练与评估的可视化产物 + 混淆矩阵计算。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from visionagent.skills.eval.metrics import confusion_matrix_from_stores
from visionagent.shared.labels import ClassMap, Detection, LabelStore


def _store(names: list[str], entries: dict[str, list[tuple[int, float]]]) -> LabelStore:
    store = LabelStore(class_map=ClassMap(names), format="yolo")
    for image, dets in entries.items():
        store.add(image, [Detection(cid, (0.5, 0.5, 0.2, 0.2), score)
                          for cid, score in dets])
    return store


# --------------------------------------------------------------------------- #
# 混淆矩阵
# --------------------------------------------------------------------------- #
def test_confusion_matrix_counts_cross_class():
    """真实=划痕、预测=脏污，要落在 [划痕][脏污] 这一格，而不是算成漏检+误检。"""
    gt = _store(["划痕", "脏污"], {"a": [(0, None)]})
    pred = _store(["划痕", "脏污"], {"a": [(1, 0.9)]})

    cm = confusion_matrix_from_stores(gt, pred, ["划痕", "脏污"], conf_threshold=0.3)

    assert cm["classes"] == ["划痕", "脏污", "背景"]
    assert cm["matrix"][0][1] == 1, "划痕被判成脏污，应记在第 0 行第 1 列"
    assert cm["matrix"][0][0] == 0
    assert cm["matrix"][0][2] == 0


def test_confusion_matrix_true_positive():
    gt = _store(["a"], {"x": [(0, None)]})
    pred = _store(["a"], {"x": [(0, 0.9)]})
    cm = confusion_matrix_from_stores(gt, pred, ["a"], conf_threshold=0.3)
    assert cm["matrix"][0][0] == 1
    assert cm["per_class_accuracy"][0]["accuracy"] == 1.0


def test_confusion_matrix_false_positive_and_miss():
    gt = _store(["a"], {"x": [(0, None)]})
    pred = _store(["a"], {"x": [(0, 0.9), (0, 0.8)]})
    cm = confusion_matrix_from_stores(gt, pred, ["a"], conf_threshold=0.3)
    # 一个 TP，多出来的那个是背景→a 的误检
    assert cm["matrix"][0][0] == 1
    assert cm["matrix"][1][0] == 1, "多余预测应记在背景行"

    empty_pred = _store(["a"], {"x": []})
    cm2 = confusion_matrix_from_stores(gt, empty_pred, ["a"], conf_threshold=0.3)
    assert cm2["matrix"][0][1] == 1, "没预测到应记在背景列（漏检）"


def test_confusion_matrix_respects_conf_threshold():
    gt = _store(["a"], {"x": [(0, None)]})
    pred = _store(["a"], {"x": [(0, 0.1)]})
    cm = confusion_matrix_from_stores(gt, pred, ["a"], conf_threshold=0.5)
    # 低分预测被过滤 → 变成漏检
    assert cm["matrix"][0][0] == 0
    assert cm["matrix"][0][1] == 1


def test_confusion_matrix_empty():
    gt = _store(["a"], {})
    pred = _store(["a"], {})
    cm = confusion_matrix_from_stores(gt, pred, ["a"])
    assert cm["total"] == 0


# --------------------------------------------------------------------------- #
# 训练：曲线产物
# --------------------------------------------------------------------------- #
def _run_train_mock(tmp_path, epochs=4):
    from visionagent.kernel.registry import SkillRegistry
    from visionagent.kernel.runner import run_skill_direct

    ds = tmp_path / "ds"
    (ds / "images").mkdir(parents=True)
    (ds / "labels").mkdir()
    (ds / "classes.txt").write_text("cat\ndog\n", encoding="utf-8")
    import numpy as np
    from PIL import Image

    for i in range(4):
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        Image.fromarray(arr).save(ds / "images" / f"i{i}.png")
        (ds / "labels" / f"i{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (ds / "data.yaml").write_text(
        "path: .\ntrain: images\nval: images\nnc: 2\nnames: [cat, dog]\n", encoding="utf-8"
    )

    reg = SkillRegistry()
    return run_skill_direct(
        "train.yolo",
        inputs={"dataset": str(ds)},
        params={"epochs": epochs, "imgsz": 320, "batch": 2, "backend": "mock",
                "name": "t1", "seed": 7},
        workdir=tmp_path, registry=reg,
        run_dir=tmp_path / "runs" / "train-case", run_id="train-case", step_id="train",
    )


def test_train_registers_curve_image(tmp_path):
    res = _run_train_mock(tmp_path)
    assert res.message, "训练应返回消息"

    arts = [a for a in res.artifacts if getattr(a, "kind", "") == "image"]
    assert arts, "训练应登记至少一张图（曲线）"
    names = [Path(a.path).name for a in arts]
    assert any("training_curves" in n for n in names), names

    png = Path(arts[0].abs_path())
    assert png.is_file() and png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_train_summary_reports_plot_count(tmp_path):
    res = _run_train_mock(tmp_path)
    summary = (res.data or {}).get("summary") or {}
    assert summary.get("plots", 0) >= 1
