"""划分用硬链接：原图保留、副本不额外占磁盘。"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from visionagent.kernel.registry import SkillRegistry
from visionagent.skills.dataset.split import _link_or_copy
from visionagent.kernel.runner import run_skill_direct


def test_link_or_copy_shares_inode(tmp_path):
    src = tmp_path / "src" / "a.jpg"
    src.parent.mkdir()
    src.write_bytes(b"\xff\xd8\xff" + b"x" * 100)
    dst = tmp_path / "dst" / "a.jpg"

    _link_or_copy(src, dst)

    assert dst.is_file()
    assert src.read_bytes() == dst.read_bytes()
    if os.stat(src).st_ino != os.stat(dst).st_ino:
        pytest.skip("当前文件系统不支持硬链接，已回退复制")


def test_link_or_copy_overwrites_existing(tmp_path):
    src = tmp_path / "src.jpg"
    src.write_bytes(b"new")
    dst = tmp_path / "out" / "dst.jpg"
    dst.parent.mkdir()
    dst.write_bytes(b"old" * 100)

    _link_or_copy(src, dst)

    assert dst.read_bytes() == b"new"


def test_split_keeps_originals_without_double_disk(tmp_path):
    """copy 模式下原图还在，但和副本共用数据块。"""
    import numpy as np
    from PIL import Image

    reg = SkillRegistry()
    ds = tmp_path / "ds"
    (ds / "images").mkdir(parents=True)
    (ds / "labels").mkdir()
    (ds / "classes.txt").write_text("cat\n", encoding="utf-8")
    for i in range(4):
        arr = np.zeros((48, 48, 3), dtype=np.uint8)
        arr[:, :, i % 3] = 180
        Image.fromarray(arr).save(ds / "images" / f"img{i}.png")
        (ds / "labels" / f"img{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    run_skill_direct(
        "dataset.split",
        inputs={"dataset": str(ds)},
        params={"val_ratio": 0.5, "seed": 1, "copy_mode": "copy"},
        workdir=tmp_path,
        registry=reg,
        run_dir=tmp_path / "runs" / "hardlink-case",
        run_id="hardlink-case",
        step_id="split",
    )

    assert (ds / "images" / "img0.png").is_file(), "copy 模式要保留原图"
    split_files = list((ds / "images" / "train").glob("*.png")) + \
        list((ds / "images" / "val").glob("*.png"))
    assert len(split_files) == 4

    origins = {p.name: p for p in (ds / "images").glob("*.png")}
    shared = sum(
        1 for f in split_files
        if f.name in origins and os.stat(origins[f.name]).st_ino == os.stat(f).st_ino
    )
    if shared == 0:
        pytest.skip("当前文件系统不支持硬链接，已回退复制")
    assert shared == len(split_files), "划分副本应与原图共用同一份数据"
