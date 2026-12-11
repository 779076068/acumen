"""train.yolo 能直接吃项目里的扁平数据集（无 data.yaml 时自动补）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from visionagent.kernel.errors import InvalidInputError


def _make_flat_dataset(root: Path, n: int = 4, classes: int = 2) -> Path:
    ds = root / "flat"
    (ds / "images").mkdir(parents=True)
    (ds / "labels").mkdir()
    (ds / "classes.txt").write_text("\n".join(f"c{i}" for i in range(classes)) + "\n", encoding="utf-8")
    for i in range(n):
        (ds / "images" / f"img{i}.jpg").write_bytes(b"\xff\xd8\xff" + bytes([i]) * 16)
        (ds / "labels" / f"img{i}.txt").write_text(f"{i % classes} 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return ds


def test_read_data_yaml_autogenerates_for_flat_dataset(tmp_path):
    from visionagent.skills.train.yolo import _read_data_yaml

    ds = _make_flat_dataset(tmp_path)
    assert not (ds / "data.yaml").exists()

    path, data = _read_data_yaml(ds)

    assert path == ds / "data.yaml"
    assert path.is_file(), "应该就地补一份 data.yaml，而不是直接报错"
    assert data["nc"] == 2
    assert data["names"] == ["c0", "c1"]
    assert data["train"] == "images"


def test_read_data_yaml_prefers_existing(tmp_path):
    from visionagent.skills.train.yolo import _read_data_yaml

    ds = _make_flat_dataset(tmp_path)
    custom = ds / "data.yaml"
    custom.write_text("path: .\ntrain: images\nval: images\nnc: 2\nnames: [x, y]\n", encoding="utf-8")
    path, data = _read_data_yaml(ds)
    assert path == custom
    assert data["names"] == ["x", "y"]


def test_read_data_yaml_errors_without_classes(tmp_path):
    from visionagent.skills.train.yolo import _read_data_yaml

    ds = tmp_path / "broken"
    (ds / "images").mkdir(parents=True)
    (ds / "images" / "a.jpg").write_bytes(b"\xff\xd8\xff")

    with pytest.raises(InvalidInputError, match="data.yaml"):
        _read_data_yaml(ds)


def test_inspect_dataset_accepts_flat_dataset(tmp_path):
    """inspect_dataset 是训练前校验入口，必须能吃扁平数据集。"""
    from visionagent.skills.train.yolo import inspect_dataset

    ds = _make_flat_dataset(tmp_path, n=6)
    summary = inspect_dataset(ds)
    assert summary["nc"] == 2
    assert summary["names"] == ["c0", "c1"]
    assert "train" in summary["splits"]
