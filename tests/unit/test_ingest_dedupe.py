"""数据集去重：同一张图在根目录和 split 里各有一份时，只该收一次。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct


def _dup_dataset(root: Path) -> Path:
    """造一个"翻倍"的数据集：images/ 根有 4 张，images/train 里又有一模一样的 4 张。"""
    import numpy as np
    from PIL import Image

    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    (root / "classes.txt").write_text("ok\nng\n", encoding="utf-8")
    for i in range(4):
        arr = np.zeros((24, 24, 3), dtype=np.uint8)
        arr[0, i, :] = 180
        img = root / "images" / f"a{i}.png"
        Image.fromarray(arr).save(img)
        Image.fromarray(arr).save(root / "images" / "train" / f"a{i}.png")   # 同一份内容
        (root / "labels" / f"a{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        (root / "labels" / "train" / f"a{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n",
                                                             encoding="utf-8")
    return root


def _run(tmp_path: Path, inputs: dict, params: dict):
    return run_skill_direct(
        "dataset.ingest", inputs=inputs, params=params,
        workdir=tmp_path, registry=SkillRegistry(),
        run_dir=tmp_path / "runs" / "dup", run_id="dup", step_id="ingest",
    )


def test_ingest_dedupes_identical_images(tmp_path):
    ds = _dup_dataset(tmp_path / "src")
    result = _run(tmp_path, {"images": str(ds)},
                  {"name": "dedup", "include_unlabeled": True, "dedupe": True})

    summary = result.outputs["summary"]
    out = Path(summary["dir"])
    files = sorted(p.name for p in (out / "images").glob("*.png"))
    assert len(files) == 4, f"8 个文件里只有 4 张不同的图，实际收进 {files}"

    assert summary["skipped_duplicate"] == 4
    assert any("重复图片" in w for w in result.warnings), result.warnings


def test_dedupe_can_be_turned_off(tmp_path):
    ds = _dup_dataset(tmp_path / "src")
    result = _run(tmp_path, {"images": str(ds)},
                  {"name": "nodup", "include_unlabeled": True, "dedupe": False})

    summary = result.outputs["summary"]
    out = Path(summary["dir"])
    files = list((out / "images").glob("*.png"))
    assert len(files) == 8, "关掉去重就该原样收 8 个文件"
    assert summary["skipped_duplicate"] == 0


def test_meta_records_duplicate_count(tmp_path):
    ds = _dup_dataset(tmp_path / "src")
    result = _run(tmp_path, {"images": str(ds)},
                  {"name": "meta", "include_unlabeled": True})
    out = Path(result.outputs["summary"]["dir"])
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["stats"]["skipped_duplicate"] == 4
