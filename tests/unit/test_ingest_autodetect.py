"""dataset.ingest：只填 images 也能自动收进同级 labels/（标准 YOLO 布局）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct
from visionagent.shared.labels import load_yolo


def _yolo_dataset(root: Path, n: int = 4, nested: bool = False) -> Path:
    """造一个标准 YOLO 布局：<root>/images + <root>/labels + <root>/classes.txt。"""
    import numpy as np
    from PIL import Image

    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "classes.txt").write_text("scratch\nstain\n", encoding="utf-8")
    for i in range(n):
        sub = ("train" if i % 2 == 0 else "val") if nested else ""
        img_dir = root / "images" / sub
        lab_dir = root / "labels" / sub
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        arr[:, :, i % 3] = 150
        # 每张图内容必须不同：ingest 会按内容去重，字节一样会被当成重复图片
        arr[0, i, :] = 200
        Image.fromarray(arr).save(img_dir / f"img{i}.png")
        (lab_dir / f"img{i}.txt").write_text(f"{i % 2} 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return root


def _run(tmp_path: Path, inputs: dict, params: dict | None = None):
    reg = SkillRegistry()
    return run_skill_direct(
        "dataset.ingest",
        inputs=inputs,
        params=params or {"name": "auto"},
        workdir=tmp_path,
        registry=reg,
        run_dir=tmp_path / "runs" / "ingest-case",
        run_id="ingest-case",
        step_id="ingest",
    )


def test_ingest_autodetects_sibling_labels(tmp_path):
    """关键用例：只给 images/，labels/ 要自动认出来。"""
    src = _yolo_dataset(tmp_path / "src", n=4)

    res = _run(tmp_path, {"images": str(src / "images")})

    ds = Path(res.outputs["dataset"].abs_path())
    labels = [p for p in (ds / "labels").glob("*.txt") if p.name != "classes.txt"]
    assert len(labels) == 4, f"应自动导入 4 个标签，实际 {len(labels)}"
    assert (ds / "classes.txt").read_text(encoding="utf-8").strip().splitlines() == ["scratch", "stain"]
    # 有提示说明是自动识别的，用户能知道发生了什么
    assert any("自动识别" in w for w in res.warnings), res.warnings


def test_ingest_autodetect_works_when_given_root(tmp_path):
    """给数据集根目录（含 images/ 与 labels/）也应当识别。"""
    src = _yolo_dataset(tmp_path / "src2", n=4)

    res = _run(tmp_path, {"images": str(src)}, {"name": "auto-root"})

    ds = Path(res.outputs["dataset"].abs_path())
    assert len([p for p in (ds / "labels").glob("*.txt") if p.name != "classes.txt"]) == 4


def test_ingest_autodetect_nested_split_labels(tmp_path):
    """划分过的数据：标签在 labels/train、labels/val 里，也要全部读到。"""
    src = _yolo_dataset(tmp_path / "src3", n=4, nested=True)

    res = _run(tmp_path, {"images": str(src / "images")}, {"name": "auto-nested"})

    ds = Path(res.outputs["dataset"].abs_path())
    assert len([p for p in (ds / "labels").glob("*.txt") if p.name != "classes.txt"]) == 4


def test_ingest_explicit_labels_still_wins(tmp_path):
    """显式传 labels 时不走自动识别。"""
    src = _yolo_dataset(tmp_path / "src4", n=2)
    other = tmp_path / "other-labels"
    other.mkdir()
    (other / "img0.txt").write_text("1 0.4 0.4 0.1 0.1\n", encoding="utf-8")

    res = _run(tmp_path, {"images": str(src / "images"), "labels": str(other)},
               {"name": "explicit", "include_unlabeled": False})

    ds = Path(res.outputs["dataset"].abs_path())
    # 只导入了 img0（other 里只有一个标签）
    assert len(list((ds / "images").glob("*"))) == 1
    assert not any("自动识别" in w for w in res.warnings)


def test_load_yolo_reads_nested_dirs(tmp_path):
    root = _yolo_dataset(tmp_path / "y", n=4, nested=True)
    store = load_yolo(root / "labels")
    assert len(store.images) >= 2, "train/ 与 val/ 下的标签都要能读到"
    st = store
    assert st.total_boxes() == 4


def test_load_yolo_keeps_same_stem_in_different_splits(tmp_path):
    """train/x.txt 与 val/x.txt 不能互相覆盖。"""
    labels = tmp_path / "labels"
    for split, body in (("train", "0 0.5 0.5 0.2 0.2\n"),
                        ("val", "1 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")):
        d = labels / split
        d.mkdir(parents=True)
        (d / "same.txt").write_text(body, encoding="utf-8")
    (tmp_path / "classes.txt").write_text("a\nb\n", encoding="utf-8")

    store = load_yolo(labels)
    assert store.total_boxes() == 3, "两个同名文件的框都要保留"
