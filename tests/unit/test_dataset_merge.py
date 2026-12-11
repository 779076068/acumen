"""数据集合并：类别并集、索引重映射、重名处理、硬链接。"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from visionagent.kernel.config import load_config
from visionagent.server.app import create_app
from visionagent.server.dataset_merge import MergeSource, merge_datasets


def _jpg(color=(80, 90, 100)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, format="JPEG")
    return buf.getvalue()


def _make_ds(base: Path, name: str, classes: list[str], items: list[tuple[str, list[int]]]) -> Path:
    """items: [(图片名, [(类别索引, cx, cy, w, h)...])]"""
    ds = base / "datasets" / name
    (ds / "images").mkdir(parents=True, exist_ok=True)
    (ds / "labels").mkdir(parents=True, exist_ok=True)
    (ds / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    for img_name, boxes in items:
        (ds / "images" / img_name).write_bytes(_jpg())
        stem = Path(img_name).stem
        lines = [f"{c} {cx} {cy} {w} {h}" for c, cx, cy, w, h in boxes]
        (ds / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return ds


@pytest.fixture()
def project(home):
    (home.home / "projects").mkdir(parents=True, exist_ok=True)
    return home


def test_merge_union_classes_and_remap(project, tmp_path):
    base = tmp_path / "p"
    a = _make_ds(base, "a", ["scratch", "stain"], [("a1.jpg", [(0, .5, .5, .2, .2)]),
                                                   ("a2.jpg", [(1, .4, .4, .1, .1)])])
    b = _make_ds(base, "b", ["stain", "bubble"], [("b1.jpg", [(0, .5, .5, .2, .2)]),
                                                   ("b2.jpg", [(1, .3, .3, .2, .2)])])
    out = merge_datasets(
        [MergeSource("a", a), MergeSource("b", b)],
        base / "datasets" / "merged",
        name="merged",
    )
    # 类别并集去重，保持首次出现顺序
    assert out["classes"] == ["scratch", "stain", "bubble"]
    assert out["images"] == 4
    assert out["boxes"] == 4

    merged = base / "datasets" / "merged"
    assert (merged / "classes.txt").read_text(encoding="utf-8").split() == ["scratch", "stain", "bubble"]
    # a: 0->0, 1->1；b: 0(stain)->1, 1(bubble)->2
    assert (merged / "labels" / "a1.txt").read_text(encoding="utf-8").split()[0] == "0"
    assert (merged / "labels" / "a2.txt").read_text(encoding="utf-8").split()[0] == "1"
    assert (merged / "labels" / "b1.txt").read_text(encoding="utf-8").split()[0] == "1"
    assert (merged / "labels" / "b2.txt").read_text(encoding="utf-8").split()[0] == "2"
    # 清单可追溯
    manifest = json.loads((merged / "merge_manifest.json").read_text(encoding="utf-8"))
    assert manifest["totals"]["images"] == 4
    assert len(manifest["sources"]) == 2


def test_merge_name_conflict_prefix(project, tmp_path):
    base = tmp_path / "p"
    a = _make_ds(base, "a", ["x"], [("same.jpg", [(0, .5, .5, .2, .2)])])
    b = _make_ds(base, "b", ["x"], [("same.jpg", [(0, .4, .4, .1, .1)])])
    out = merge_datasets([MergeSource("a", a), MergeSource("b", b)],
                         base / "datasets" / "m", name="m", on_conflict="prefix")
    assert out["renamed"] == 1
    merged = base / "datasets" / "m"
    names = sorted(p.name for p in (merged / "images").iterdir())
    assert names == ["b-same.jpg", "same.jpg"]
    # 标签一一对应
    assert (merged / "labels" / "b-same.txt").is_file()


def test_merge_skip_conflict(project, tmp_path):
    base = tmp_path / "p"
    a = _make_ds(base, "a", ["x"], [("same.jpg", [(0, .5, .5, .2, .2)])])
    b = _make_ds(base, "b", ["x"], [("same.jpg", [(0, .5, .5, .2, .2)])])
    out = merge_datasets([MergeSource("a", a), MergeSource("b", b)],
                         base / "datasets" / "m", name="m", on_conflict="skip")
    assert out["images"] == 1 and out["skipped"] == 1


def test_merge_dry_run_writes_nothing(project, tmp_path):
    base = tmp_path / "p"
    a = _make_ds(base, "a", ["x"], [("a.jpg", [(0, .5, .5, .2, .2)])])
    b = _make_ds(base, "b", ["y"], [("b.jpg", [(0, .5, .5, .2, .2)])])
    target = base / "datasets" / "m"
    out = merge_datasets([MergeSource("a", a), MergeSource("b", b)], target, name="m", dry_run=True)
    assert out["dry_run"] is True
    assert not target.exists()
    assert out["classes"] == ["x", "y"]


def test_merge_uses_hardlink(project, tmp_path):
    """同卷应使用硬链接，不额外占空间。"""
    base = tmp_path / "p"
    a = _make_ds(base, "a", ["x"], [("a.jpg", [(0, .5, .5, .2, .2)])])
    b = _make_ds(base, "b", ["x"], [("b.jpg", [(0, .5, .5, .2, .2)])])
    out = merge_datasets([MergeSource("a", a), MergeSource("b", b)],
                         base / "datasets" / "m", name="m")
    assert out["linked"] == 2, out


def test_merge_api(project, home):
    base = Path(home.home) / "projects" / "p1"
    (base / "datasets").mkdir(parents=True, exist_ok=True)
    _make_ds(base, "d1", ["cat", "dog"], [("x1.jpg", [(0, .5, .5, .2, .2)])])
    _make_ds(base, "d2", ["dog", "bird"], [("x2.jpg", [(1, .5, .5, .2, .2)])])

    app = create_app(load_config(home=home.home))
    with TestClient(app) as c:
        # 需要项目存在：直接建目录即可（ProjectStore.get 会读 project.json）
        (base / "project.json").write_text(json.dumps({
            "id": "p1", "name": "P1", "description": "", "color": "#6366f1",
            "created_at": "2026-01-01T00:00:00+00:00", "updated_at": "2026-01-01T00:00:00+00:00",
            "archived": False,
        }, ensure_ascii=False), encoding="utf-8")

        res = c.post("/api/projects/p1/datasets/merge", json={
            "name": "all", "sources": ["d1", "d2"],
        })
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["classes"] == ["cat", "dog", "bird"]
        assert body["images"] == 2
        assert body["dataset"]["name"] == "all"

        # 重名冲突
        again = c.post("/api/projects/p1/datasets/merge", json={"name": "all", "sources": ["d1", "d2"]})
        assert again.status_code == 409

        # 少于 2 个源
        bad = c.post("/api/projects/p1/datasets/merge", json={"name": "x", "sources": ["d1"]})
        assert bad.status_code == 422 or bad.status_code == 400

        # 源不存在
        missing = c.post("/api/projects/p1/datasets/merge", json={"name": "y", "sources": ["d1", "nope"]})
        assert missing.status_code == 404

        # dry-run
        dry = c.post("/api/projects/p1/datasets/merge", json={
            "name": "preview", "sources": ["d1", "d2"], "dry_run": True})
        assert dry.status_code == 200
        assert dry.json()["dry_run"] is True
