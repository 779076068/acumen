"""训练包导出：结构识别、data.yaml 补全、zip 打包。"""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import pytest

from visionagent.shared.yolo_pack import build_bundle, detect_layout, ensure_data_yaml


def _make_flat_dataset(root: Path, n: int = 4, classes: int = 2) -> Path:
    ds = root / "flat-ds"
    (ds / "images").mkdir(parents=True)
    (ds / "labels").mkdir()
    (ds / "classes.txt").write_text("\n".join(f"c{i}" for i in range(classes)) + "\n", encoding="utf-8")
    for i in range(n):
        (ds / "images" / f"img{i}.jpg").write_bytes(b"\xff\xd8\xff" + bytes([i]) * 32)
        (ds / "labels" / f"img{i}.txt").write_text(f"{i % classes} 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return ds


def _make_split_dataset(root: Path) -> Path:
    """模拟 dataset.split 的 copy 模式：原图留在 images/ 根下，另存一份到 split 子目录。"""
    ds = _make_flat_dataset(root, n=6)
    for split, names in (("train", ["img0", "img1", "img2"]),
                         ("val", ["img3", "img4"]),
                         ("test", ["img5"])):
        (ds / "images" / split).mkdir(parents=True)
        (ds / "labels" / split).mkdir(parents=True)
        for nm in names:
            for base in ("images", "labels"):
                ext = ".jpg" if base == "images" else ".txt"
                src = ds / base / f"{nm}{ext}"
                shutil.copy2(src, ds / base / split / f"{nm}{ext}")
    return ds


def test_detect_flat_layout(tmp_path):
    ds = _make_flat_dataset(tmp_path)
    layout = detect_layout(ds)
    assert layout.image_count == 4
    assert layout.label_count == 4
    assert layout.splits == []
    assert layout.class_names == ["c0", "c1"]
    assert layout.has_data_yaml is False


def test_detect_split_layout(tmp_path):
    ds = _make_split_dataset(tmp_path)
    layout = detect_layout(ds)
    assert layout.splits == ["train", "val", "test"]
    # 划分后 images/ 下还有原始图，但统计只算 split 子目录，不能翻倍
    assert layout.image_count == 6
    assert layout.label_count == 6


def test_detect_split_layout_not_double_counted(tmp_path):
    """回归：划分时 copy 模式会保留原图，统计不能把原图也算进去。"""
    ds = _make_split_dataset(tmp_path)
    # 确认原图确实还在 images/ 根下
    assert (ds / "images" / "img0.jpg").exists()
    assert (ds / "images" / "train" / "img0.jpg").exists()
    layout = detect_layout(ds)
    assert layout.image_count == 6, "只应统计 train/val/test 里的图，不是原始+副本"


def test_ensure_data_yaml_generates_for_flat(tmp_path):
    ds = _make_flat_dataset(tmp_path)
    path, payload, notes = ensure_data_yaml(ds)
    assert path.is_file()
    assert payload["nc"] == 2
    assert payload["names"] == ["c0", "c1"]
    assert payload["train"] == "images"
    # 未划分必须给出提示，不能假装指标可信
    assert any("未划分" in n for n in notes)


def test_ensure_data_yaml_uses_splits(tmp_path):
    ds = _make_split_dataset(tmp_path)
    path, payload, notes = ensure_data_yaml(ds)
    assert payload["train"] == "images/train"
    assert payload["val"] == "images/val"
    assert payload["test"] == "images/test"
    assert path.read_text(encoding="utf-8").startswith("# 由 Acumen 自动生成")


def test_ensure_data_yaml_keeps_existing(tmp_path):
    """已经是绝对路径的 data.yaml 不该被动。"""
    ds = _make_flat_dataset(tmp_path)
    original = ds / "data.yaml"
    original.write_text(
        f"path: {ds.resolve().as_posix()}\ntrain: images\nnc: 2\nnames: [a, b]\n",
        encoding="utf-8",
    )
    before = original.read_text(encoding="utf-8")
    path, payload, notes = ensure_data_yaml(ds)
    assert path == original
    assert original.read_text(encoding="utf-8") == before
    assert payload["names"] == ["a", "b"]
    assert not notes


def test_ensure_data_yaml_repairs_relative_path(tmp_path):
    """`path: .` 必须修成绝对路径。

    Ultralytics 解析相对 path 时按**当前工作目录**算，而训练子进程的 cwd 在
    run 的 out/ 下，会去找 <run>/out/images/val，直接 images not found。
    """
    ds = _make_flat_dataset(tmp_path)
    original = ds / "data.yaml"
    original.write_text("path: .\ntrain: images\nnc: 2\nnames: [a, b]\n", encoding="utf-8")

    path, payload, notes = ensure_data_yaml(ds)
    assert path == original
    text = original.read_text(encoding="utf-8")
    assert "path: ." not in text, "相对路径没被修掉"
    assert ds.resolve().as_posix() in text
    assert payload["names"] == ["a", "b"]
    assert notes and "绝对路径" in notes[0]


def test_ensure_data_yaml_requires_classes(tmp_path):
    ds = tmp_path / "no-classes"
    (ds / "images").mkdir(parents=True)
    (ds / "images" / "a.jpg").write_bytes(b"\xff\xd8\xff")
    with pytest.raises(ValueError, match="类别"):
        ensure_data_yaml(ds)


def test_build_bundle_contains_trainable_layout(tmp_path):
    ds = _make_split_dataset(tmp_path)
    out = tmp_path / "bundle.zip"
    info = build_bundle(ds, out, name="my-ds")

    assert out.is_file()
    assert info["files"] >= 13  # 6 图 + 6 标签 + data.yaml(+classes/README)
    assert info["splits"] == ["train", "val", "test"]
    assert info["classes"] == 2

    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        assert "my-ds/data.yaml" in names
        assert "my-ds/classes.txt" in names
        assert "my-ds/README.md" in names
        assert "my-ds/images/train/img0.jpg" in names
        assert "my-ds/labels/val/img3.txt" in names
        # data.yaml 必须是相对路径，换目录不用改
        text = zf.read("my-ds/data.yaml").decode("utf-8")
        assert "path: ." in text
        assert "images/train" in text
        # 说明里要有可直接复制的训练命令
        readme = zf.read("my-ds/README.md").decode("utf-8")
        assert "yolo detect train" in readme


def test_build_bundle_skips_unlabeled_when_asked(tmp_path):
    ds = _make_flat_dataset(tmp_path, n=4)
    (ds / "images" / "extra.jpg").write_bytes(b"\xff\xd8\xff")
    out = tmp_path / "b.zip"
    info = build_bundle(ds, out, include_unlabeled=False)
    assert info["skipped"] == 1
    with zipfile.ZipFile(out) as zf:
        assert not any("extra.jpg" in n for n in zf.namelist())


def test_build_bundle_reports_no_split(tmp_path):
    ds = _make_flat_dataset(tmp_path)
    out = tmp_path / "b.zip"
    info = build_bundle(ds, out)
    assert info["has_split"] is False
    assert any("未划分" in n for n in info["notes"])
