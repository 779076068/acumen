"""数据集发布进项目后，data.yaml 不能还指着运行目录。"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from visionagent.server.projects import ProjectStore


def _make_dataset(root: Path) -> Path:
    """模拟运行产出的数据集：path 指向 runs/...，names 为空。"""
    import numpy as np
    from PIL import Image

    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "classes.txt").write_text("mask\n", encoding="utf-8")
    arr = np.zeros((8, 8, 3), dtype=np.uint8)
    Image.fromarray(arr).save(root / "images" / "a.png")
    (root / "data.yaml").write_text(
        f"path: {root.as_posix()}\ntrain: images\nval: images\nnc: 0\nnames: []\n",
        encoding="utf-8",
    )
    return root


def test_import_repairs_yaml_path_and_names(tmp_path):
    store = ProjectStore(tmp_path / "projects").ensure()
    pid = getattr(store.create("测试项目"), "id", None) or "p-test01"

    source = _make_dataset(tmp_path / "runs" / "run-1" / "datasets" / "mask-demo")
    store.import_asset(pid, "dataset", source, name="mask-demo", copy=True)

    target = tmp_path / "projects" / pid / "datasets" / "mask-demo"
    data = yaml.safe_load((target / "data.yaml").read_text(encoding="utf-8"))
    assert data["path"] == target.as_posix(), "path 要指向项目里的副本"
    assert data["names"] == ["mask"], "类别为空时从 classes.txt 补齐"
    assert data["nc"] == 1


def test_repair_is_idempotent(tmp_path):
    store = ProjectStore(tmp_path / "projects")
    ds = _make_dataset(tmp_path / "ds")
    store._repair_copied_yaml(ds)
    first = (ds / "data.yaml").read_text(encoding="utf-8")
    store._repair_copied_yaml(ds)
    assert (ds / "data.yaml").read_text(encoding="utf-8") == first
