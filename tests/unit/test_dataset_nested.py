"""数据集嵌套结构：快照/统计/列表都必须认 images/train 这类子目录。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from visionagent.server.app import create_app
from visionagent.server.dataset_files import (
    ambiguous_stems,
    iter_images,
    label_path_for,
)


@pytest.fixture()
def client(home):
    app = create_app(home)
    with TestClient(app) as c:
        yield c


def _ds_dir(client, pid: str, name: str):
    from pathlib import Path

    cfg = client.app.state.va.config
    return Path(cfg.projects_dir) / pid / "datasets" / name


def _make_flat(client, name="d1", n=4):
    pid = (client.post("/api/projects", json={"name": "嵌套测试"}).json()
           .get("project", {}).get("id"))
    client.post(f"/api/projects/{pid}/datasets", json={"name": name, "classes": ["a", "b"]})
    ds = _ds_dir(client, pid, name)
    (ds / "images").mkdir(parents=True, exist_ok=True)
    (ds / "labels").mkdir(exist_ok=True)
    for i in range(n):
        (ds / "images" / f"img{i}.jpg").write_bytes(b"\xff\xd8\xff" + bytes([i]) * 8)
        (ds / "labels" / f"img{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return pid, ds


def _add_split(ds, split: str, names: list[str]):
    (ds / "images" / split).mkdir(parents=True, exist_ok=True)
    (ds / "labels" / split).mkdir(parents=True, exist_ok=True)
    for nm in names:
        (ds / "images" / split / f"{nm}.jpg").write_bytes(b"\xff\xd8\xff" + nm.encode() * 4)
        (ds / "labels" / split / f"{nm}.txt").write_text("1 0.4 0.4 0.1 0.1\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# 纯函数
# --------------------------------------------------------------------------- #
def test_iter_images_recursive(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "val").mkdir()
    (tmp_path / "train" / "a.jpg").write_bytes(b"x")
    (tmp_path / "val" / "b.jpg").write_bytes(b"x")
    (tmp_path / "c.jpg").write_bytes(b"x")

    rels = [rel.as_posix() for rel, _ in iter_images(tmp_path)]
    assert rels == ["c.jpg", "train/a.jpg", "val/b.jpg"]


def test_iter_images_skips_hidden(tmp_path):
    (tmp_path / ".trash").mkdir()
    (tmp_path / ".trash" / "old.jpg").write_bytes(b"x")
    (tmp_path / "keep.jpg").write_bytes(b"x")
    rels = [rel.as_posix() for rel, _ in iter_images(tmp_path)]
    assert rels == ["keep.jpg"]


def test_label_path_prefers_nested_then_flat(tmp_path):
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    (images / "train").mkdir(parents=True)
    (labels / "train").mkdir(parents=True)
    (labels / "train" / "a.txt").write_text("", encoding="utf-8")
    assert label_path_for(images, labels, Path := __import__("pathlib").Path("train/a.jpg")) == labels / "train" / "a.txt"

    # 扁平兼容：labels/a.txt 也能被 images/train/a.jpg 找到
    (labels / "b.txt").write_text("", encoding="utf-8")
    assert label_path_for(images, labels, __import__("pathlib").Path("train/b.jpg")) == labels / "b.txt"


def test_ambiguous_stems_detected(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "val").mkdir()
    (tmp_path / "train" / "same.jpg").write_bytes(b"x")
    (tmp_path / "val" / "same.jpg").write_bytes(b"x")
    amb = ambiguous_stems(tmp_path)
    assert "same" in amb
    assert len(amb["same"]) == 2


# --------------------------------------------------------------------------- #
# 接口
# --------------------------------------------------------------------------- #
def test_stats_counts_nested_images(client):
    pid, ds = _make_flat(client, n=2)
    _add_split(ds, "train", ["t1", "t2"])
    _add_split(ds, "val", ["v1"])

    info = client.get(f"/api/projects/{pid}/datasets/d1").json()
    # 2 张扁平 + 3 张划分后的，全部要算进来
    assert info["images"] == 5, f"应统计到全部 5 张，实际 {info['images']}"
    assert info["labeled"] == 5


def test_snapshot_copies_nested_structure(client):
    """核心回归：划分过的数据集打快照，不能做出一个空版本。"""
    pid, ds = _make_flat(client, n=2)
    _add_split(ds, "train", ["t1", "t2"])
    _add_split(ds, "val", ["v1"])

    res = client.post(f"/api/projects/{pid}/datasets/d1/snapshot", json={"reason": "回归测试"})
    assert res.status_code == 200
    snap_name = res.json().get("version", {}).get("name")
    assert snap_name

    versions = client.get(f"/api/projects/{pid}/datasets/d1/versions").json()
    names = [v.get("name") for v in versions.get("versions", [])]
    target = next(n for n in names if n != "d1")

    snap_dir = ds.parent / target
    assert (snap_dir / "images" / "train" / "t1.jpg").is_file(), "子目录图片没被快照"
    assert (snap_dir / "images" / "val" / "v1.jpg").is_file()
    assert (snap_dir / "labels" / "train" / "t1.txt").is_file()

    snap_info = client.get(f"/api/projects/{pid}/datasets/{target}").json()
    assert snap_info["images"] == 5, f"快照版本应有 5 张图，实际 {snap_info['images']}"


def test_image_list_distinguishes_same_stem_in_splits(client):
    pid, ds = _make_flat(client, n=1)
    (ds / "images" / "train").mkdir(parents=True, exist_ok=True)
    (ds / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (ds / "images" / "val").mkdir(parents=True, exist_ok=True)
    (ds / "labels" / "val").mkdir(parents=True, exist_ok=True)
    (ds / "images" / "train" / "dup.jpg").write_bytes(b"x")
    (ds / "images" / "val" / "dup.jpg").write_bytes(b"y")
    (ds / "labels" / "train" / "dup.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (ds / "labels" / "val" / "dup.txt").write_text("1 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n", encoding="utf-8")

    res = client.get(f"/api/projects/{pid}/datasets/d1/images?with_stats=true&limit=50").json()
    names = {item["name"]: item["boxes"] for item in res["images"]}
    assert "train/dup.jpg" in names and "val/dup.jpg" in names, "同名不同 split 必须能区分"
    assert names["train/dup.jpg"] == 1
    assert names["val/dup.jpg"] == 2


def test_append_keeps_structure_for_nested_source(client, tmp_path):
    """从划分过的目录追加图片时，保留子目录，避免 train/x 与 val/x 撞名。"""
    pid, ds = _make_flat(client, n=1)

    src = tmp_path / "src"
    (src / "images" / "train").mkdir(parents=True)
    (src / "images" / "val").mkdir(parents=True)
    (src / "labels" / "train").mkdir(parents=True)
    (src / "labels" / "val").mkdir(parents=True)
    for split in ("train", "val"):
        (src / "images" / split / "same.jpg").write_bytes(b"\xff\xd8\xff" + split.encode())
        (src / "labels" / split / "same.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    res = client.post(f"/api/projects/{pid}/datasets/d1/append", json={
        "source": str(src / "images"),
        "labels": str(src / "labels"),
        "snapshot": False,
    })
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["added"] == 2, f"两张同名图都应导入，实际 {body['added']}"
    assert body["kept_structure"] is True
    assert body["labels"] == 2

    assert (ds / "images" / "train" / "same.jpg").is_file()
    assert (ds / "images" / "val" / "same.jpg").is_file()
