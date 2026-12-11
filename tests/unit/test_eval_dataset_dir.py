"""评估数据集目录：划分过就只看 val，别把训练集算进 mAP。"""

from __future__ import annotations

from pathlib import Path

from visionagent.skills.eval.detect import _descend_dataset


def _dataset(root: Path, *, split: bool) -> Path:
    import numpy as np
    from PIL import Image

    root.mkdir(parents=True, exist_ok=True)
    (root / "classes.txt").write_text("mask\n", encoding="utf-8")
    (root / "images").mkdir(parents=True, exist_ok=True)
    if split:
        (root / "images" / "val").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    if split:
        (root / "labels" / "val").mkdir(parents=True, exist_ok=True)
    arr = np.zeros((8, 8, 3), dtype=np.uint8)
    Image.fromarray(arr).save(root / "images" / "a.png")
    if split:
        Image.fromarray(arr).save(root / "images" / "val" / "a.png")
        (root / "labels" / "val" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return root


def test_root_classes_txt_does_not_look_like_flat_labels(tmp_path):
    """数据集根目录的 classes.txt 不能被误当成「标签就在根目录」。"""
    ds = _dataset(tmp_path / "ds", split=True)
    assert _descend_dataset(ds, "labels") == ds / "labels" / "val"
    assert _descend_dataset(ds, "images") == ds / "images" / "val"


def test_unsplit_dataset_uses_root(tmp_path):
    ds = _dataset(tmp_path / "plain", split=False)
    assert _descend_dataset(ds, "labels") == ds / "labels"
    assert _descend_dataset(ds, "images") == ds / "images"


def test_plain_label_dir_passes_through(tmp_path):
    labels = tmp_path / "labels_only"
    labels.mkdir()
    (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    assert _descend_dataset(labels, "labels") == labels
