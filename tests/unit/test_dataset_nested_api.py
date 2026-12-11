"""嵌套结构的标注读写与删除：路径带子目录也要正常。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from visionagent.server.app import create_app


@pytest.fixture()
def client(home):
    app = create_app(home)
    with TestClient(app) as c:
        yield c


def _make_nested(client):
    from io import BytesIO
    from pathlib import Path

    from PIL import Image as PILImage

    def jpeg(color):
        buf = BytesIO()
        PILImage.new("RGB", (32, 24), color).save(buf, format="JPEG")
        return buf.getvalue()

    pid = (client.post("/api/projects", json={"name": "嵌套标注"}).json()
           .get("project", {}).get("id"))
    client.post(f"/api/projects/{pid}/datasets", json={"name": "s1", "classes": ["a", "b"]})
    ds = Path(client.app.state.va.config.projects_dir) / pid / "datasets" / "s1"
    colors = {"train": (200, 30, 40), "val": (30, 60, 200)}
    for split in ("train", "val"):
        (ds / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds / "labels" / split).mkdir(parents=True, exist_ok=True)
        (ds / "images" / split / "same.jpg").write_bytes(jpeg(colors[split]))
        (ds / "labels" / split / "same.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n" if split == "train" else "1 0.4 0.4 0.1 0.1\n1 0.6 0.6 0.1 0.1\n",
            encoding="utf-8",
        )
    return pid, ds


def test_get_image_by_nested_path(client):
    pid, _ = _make_nested(client)
    res = client.get(f"/api/projects/{pid}/datasets/s1/images/train/same.jpg")
    assert res.status_code == 200
    assert res.content[:3] == b"\xff\xd8\xff", "返回的应该是一张 JPEG"
    # 与 val 里同名的那张必须是不同内容（证明路径真的区分开了）
    other = client.get(f"/api/projects/{pid}/datasets/s1/images/val/same.jpg")
    assert other.status_code == 200
    assert other.content != res.content


def test_get_image_rejects_traversal(client):
    pid, _ = _make_nested(client)
    res = client.get(f"/api/projects/{pid}/datasets/s1/images/../../../etc/passwd")
    assert res.status_code in (400, 404)


def test_labels_read_write_nested(client):
    pid, _ = _make_nested(client)
    got = client.get(f"/api/projects/{pid}/datasets/s1/labels/train/same.txt")
    assert got.status_code == 200
    assert len(got.json().get("boxes", [])) == 1

    got2 = client.get(f"/api/projects/{pid}/datasets/s1/labels/val/same.txt")
    assert len(got2.json().get("boxes", [])) == 2, "val 的标签不能被 train 的同名文件顶掉"

    put = client.put(f"/api/projects/{pid}/datasets/s1/labels/val/same.txt",
                     json={"boxes": [{"cls": 0, "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.2}]})
    assert put.status_code == 200
    again = client.get(f"/api/projects/{pid}/datasets/s1/labels/train/same.txt")
    assert len(again.json().get("boxes", [])) == 1, "改 val 不应该动到 train"


def test_delete_nested_image_moves_to_trash_with_structure(client):
    pid, ds = _make_nested(client)
    res = client.request("DELETE", f"/api/projects/{pid}/datasets/s1/images",
                         json={"files": ["train/same.jpg"], "snapshot": False})
    assert res.status_code == 200, res.text

    assert not (ds / "images" / "train" / "same.jpg").exists()
    assert (ds / "images" / "val" / "same.jpg").exists(), "不能误删 val 里的同名图"

    trashed = list((ds / ".trash").rglob("same.jpg"))
    assert trashed, "删掉的图应该在回收站里"
    assert "train" in str(trashed[0]), "回收站要保留子目录结构"


def test_thumbnails_dont_collide_for_same_stem(client):
    pid, ds = _make_nested(client)
    r1 = client.get(f"/api/projects/{pid}/datasets/s1/images/train/same.jpg?thumb=64")
    r2 = client.get(f"/api/projects/{pid}/datasets/s1/images/val/same.jpg?thumb=64")
    assert r1.status_code == 200 and r2.status_code == 200

    thumbs = list((ds / ".thumbs").glob("*same*"))
    assert len(thumbs) == 2, f"两张同名图应有独立缩略图，实际 {[t.name for t in thumbs]}"
