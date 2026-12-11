"""数据集还没标过时：抽样/统计/体检都应该「报警但不失败」。"""

from __future__ import annotations

from pathlib import Path

import pytest

from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct
from visionagent.shared.labels import load_labels


def _unlabeled_dataset(root: Path, n: int = 6) -> Path:
    """有图、有 labels 目录、但一个标签文件都没有。"""
    import numpy as np
    from PIL import Image

    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir(parents=True)
    (root / "classes.txt").write_text("ok\nng\n", encoding="utf-8")
    for i in range(n):
        arr = np.zeros((24, 24, 3), dtype=np.uint8)
        arr[0, i, :] = 200
        Image.fromarray(arr).save(root / "images" / f"p{i}.png")
    return root


def _run(tmp_path, skill, inputs, params=None, tag="x"):
    return run_skill_direct(
        skill, inputs=inputs, params=params or {},
        workdir=tmp_path, registry=SkillRegistry(),
        run_dir=tmp_path / "runs" / tag, run_id=tag, step_id=tag,
    )


# -- 底层读取 ---------------------------------------------------------------- #
def test_load_labels_allow_empty_returns_empty_store(tmp_path):
    ds = _unlabeled_dataset(tmp_path / "ds")
    store = load_labels(ds / "labels", allow_empty=True)
    assert store.images == {}
    assert store.total_boxes() == 0


def test_load_labels_still_raises_without_flag(tmp_path):
    ds = _unlabeled_dataset(tmp_path / "ds")
    with pytest.raises(Exception):
        load_labels(ds / "labels")


# -- 技能：报警而不是失败 ---------------------------------------------------- #
def test_statistics_on_unlabeled_dataset_warns(tmp_path):
    ds = _unlabeled_dataset(tmp_path / "ds")
    result = _run(tmp_path, "label.statistics", {"labels": str(ds / "labels")}, {}, "stats")
    assert result.metrics["images"] == 0
    assert any("没有任何标签" in w for w in result.warnings), result.warnings


def test_validate_on_unlabeled_dataset_warns(tmp_path):
    ds = _unlabeled_dataset(tmp_path / "ds")
    result = _run(tmp_path, "label.validate", {"labels": str(ds / "labels")}, {}, "val")
    assert any("还没标注" in w for w in result.warnings), result.warnings


def test_ingest_accepts_image_list_without_labels(tmp_path):
    """images 传的是文件列表时，类别表探测不能因为目录是 None 就崩。"""
    ds = _unlabeled_dataset(tmp_path / "ds")
    images = sorted(str(p) for p in (ds / "images").glob("*.png"))
    result = _run(
        tmp_path, "dataset.ingest",
        {"images": images, "labels": str(ds / "labels")},
        {"name": "sample", "copy": True}, "ing",
    )
    assert result.metrics["images"] == len(images)
    assert any("没有任何标签文件" in w for w in result.warnings), result.warnings
