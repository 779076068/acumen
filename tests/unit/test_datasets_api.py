"""数据集上传 + YOLO 标注 API。"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from visionagent.kernel.config import load_config
from visionagent.server.app import create_app


@pytest.fixture()
def client(home):
    app = create_app(load_config(home=home.home))
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def pid(client):
    return client.post("/api/projects", json={"name": "标注测试"}).json()["project"]["id"]


def _jpg(size=(64, 48), color=(120, 30, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _zip_with_images() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("nested/a.jpg", _jpg((40, 30), (10, 100, 30)))
        zf.writestr("b.png", _jpg((50, 50), (200, 10, 10)))
        zf.writestr("readme.txt", "ignore me")
        zf.writestr("../evil.jpg", _jpg())
    return buf.getvalue()


def test_create_dataset(client, pid):
    res = client.post(f"/api/projects/{pid}/datasets", json={"name": "demo"})
    assert res.status_code == 200, res.text
    ds = res.json()["dataset"]
    assert ds["images"] == 0 and ds["labeled"] == 0
    # 重名 409
    assert client.post(f"/api/projects/{pid}/datasets", json={"name": "demo"}).status_code == 409
    # 非法名 400
    assert client.post(f"/api/projects/{pid}/datasets", json={"name": "../x"}).status_code == 400


def test_upload_images(client, pid):
    client.post(f"/api/projects/{pid}/datasets", json={"name": "up"})
    res = client.post(
        f"/api/projects/{pid}/datasets/up/upload",
        files=[
            ("files", ("a.jpg", _jpg(), "image/jpeg")),
            ("files", ("b.jpg", _jpg((32, 32)), "image/jpeg")),
            ("files", ("notes.txt", b"hello", "text/plain")),
        ],
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["saved"] == 2
    assert body["dataset"]["images"] == 2
    assert "notes.txt" in body["skipped"]


def test_upload_zip(client, pid):
    client.post(f"/api/projects/{pid}/datasets", json={"name": "zp"})
    res = client.post(
        f"/api/projects/{pid}/datasets/zp/upload",
        files=[("files", ("batch.zip", _zip_with_images(), "application/zip"))],
    )
    assert res.status_code == 200, res.text
    names = {i["name"] for i in client.get(f"/api/projects/{pid}/datasets/zp/images").json()["images"]}
    assert names == {"a.jpg", "b.png"}
    # zip-slip 被过滤（../evil.jpg 只取 basename，仍会进 images，但不会写出目录）
    assert not (Path(res.json()["dataset"]["path"]).parent.parent / "evil.jpg").exists()


def test_labels_roundtrip(client, pid):
    client.post(f"/api/projects/{pid}/datasets", json={"name": "lb"})
    client.post(
        f"/api/projects/{pid}/datasets/lb/upload",
        files=[("files", ("img1.jpg", _jpg(), "image/jpeg"))],
    )
    client.put(f"/api/projects/{pid}/datasets/lb/classes", json={"classes": ["cat", "dog"]})
    boxes = [
        {"cls": 0, "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.3},
        {"cls": 1, "cx": 0.25, "cy": 0.75, "w": 0.1, "h": 0.1},
    ]
    put = client.put(f"/api/projects/{pid}/datasets/lb/labels/img1.jpg", json={"boxes": boxes})
    assert put.status_code == 200, put.text
    got = client.get(f"/api/projects/{pid}/datasets/lb/labels/img1.jpg").json()
    assert len(got["boxes"]) == 2
    assert got["classes"] == ["cat", "dog"]
    assert abs(got["boxes"][0]["cx"] - 0.5) < 1e-6

    # 列表里标记为已标注
    lst = client.get(f"/api/projects/{pid}/datasets/lb/images?filter=labeled").json()
    assert lst["total"] == 1 and lst["images"][0]["boxes"] == 2
    unlabeled = client.get(f"/api/projects/{pid}/datasets/lb/images?filter=unlabeled").json()
    assert unlabeled["total"] == 0

    info = client.get(f"/api/projects/{pid}/datasets/lb").json()
    assert info["labeled"] == 1 and info["boxes"] == 2


def test_label_rejects_bad_class(client, pid):
    client.post(f"/api/projects/{pid}/datasets", json={"name": "bad"})
    client.post(f"/api/projects/{pid}/datasets/bad/upload",
                files=[("files", ("x.jpg", _jpg(), "image/jpeg"))])
    client.put(f"/api/projects/{pid}/datasets/bad/classes", json={"classes": ["only"]})
    res = client.put(f"/api/projects/{pid}/datasets/bad/labels/x.jpg",
                     json={"boxes": [{"cls": 3, "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1}]})
    assert res.status_code == 400


def test_label_rejects_out_of_range(client, pid):
    client.post(f"/api/projects/{pid}/datasets", json={"name": "rng"})
    client.post(f"/api/projects/{pid}/datasets/rng/upload",
                files=[("files", ("y.jpg", _jpg(), "image/jpeg"))])
    client.put(f"/api/projects/{pid}/datasets/rng/classes", json={"classes": ["a"]})
    res = client.put(f"/api/projects/{pid}/datasets/rng/labels/y.jpg",
                     json={"boxes": [{"cls": 0, "cx": 1.5, "cy": 0.5, "w": 0.1, "h": 0.1}]})
    assert res.status_code == 422


def test_classes_duplicate_rejected(client, pid):
    client.post(f"/api/projects/{pid}/datasets", json={"name": "cls"})
    res = client.put(f"/api/projects/{pid}/datasets/cls/classes", json={"classes": ["a", "a"]})
    assert res.status_code == 400


def test_get_image_and_traversal(client, pid):
    client.post(f"/api/projects/{pid}/datasets", json={"name": "img"})
    client.post(f"/api/projects/{pid}/datasets/img/upload",
                files=[("files", ("view.jpg", _jpg(), "image/jpeg"))])
    ok = client.get(f"/api/projects/{pid}/datasets/img/images/view.jpg")
    assert ok.status_code == 200
    assert ok.headers["content-type"].startswith("image/")
    bad = client.get(f"/api/projects/{pid}/datasets/img/images/..%2F..%2Fusers.json")
    assert bad.status_code in (400, 404)


def test_delete_dataset(client, pid):
    client.post(f"/api/projects/{pid}/datasets", json={"name": "del"})
    assert client.delete(f"/api/projects/{pid}/datasets/del").status_code == 200
    assert client.get(f"/api/projects/{pid}/datasets/del").status_code == 404


def test_labels_clamped_to_image(client, pid):
    """越界框必须被夹进 [0,1]：YOLO 训练不接受溢出图像。"""
    client.post(f"/api/projects/{pid}/datasets", json={"name": "clamp"})
    client.post(f"/api/projects/{pid}/datasets/clamp/upload",
                files=[("files", ("c.jpg", _jpg(), "image/jpeg"))])
    client.put(f"/api/projects/{pid}/datasets/clamp/classes", json={"classes": ["a", "b"]})

    # cx=0.9 + w=0.5 → 右边界 1.15，越界
    res = client.put(f"/api/projects/{pid}/datasets/clamp/labels/c.jpg", json={"boxes": [
        {"cls": 0, "cx": 0.9, "cy": 0.5, "w": 0.5, "h": 0.2},
        {"cls": 1, "cx": 0.5, "cy": 0.95, "w": 0.2, "h": 0.4},
    ]})
    assert res.status_code == 200, res.text
    assert res.json()["clamped"] == 2
    for b in res.json()["items"]:
        assert b["cx"] - b["w"] / 2 >= -1e-9
        assert b["cx"] + b["w"] / 2 <= 1 + 1e-9
        assert b["cy"] - b["h"] / 2 >= -1e-9
        assert b["cy"] + b["h"] / 2 <= 1 + 1e-9

    got = client.get(f"/api/projects/{pid}/datasets/clamp/labels/c.jpg").json()
    for b in got["boxes"]:
        assert b["cx"] + b["w"] / 2 <= 1 + 1e-9
    # 落盘的 txt 也必须合法（每行 5 个字段，坐标在 [0,1]）
    info = client.get(f"/api/projects/{pid}/datasets/clamp").json()
    txt = Path(info["path"]) / "labels" / "c.txt"
    assert txt.is_file()
    for line in txt.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        assert len(parts) == 5
        cx, cy, w, h = (float(x) for x in parts[1:])
        assert 0 <= cx - w / 2 + 1e-9 and cx + w / 2 <= 1 + 1e-9
        assert 0 <= cy - h / 2 + 1e-9 and cy + h / 2 <= 1 + 1e-9


def test_labels_read_clamps_legacy_dirty_data(client, pid):
    """历史上已写坏的越界标签，读出来也要是合法的。"""
    client.post(f"/api/projects/{pid}/datasets", json={"name": "legacy"})
    client.post(f"/api/projects/{pid}/datasets/legacy/upload",
                files=[("files", ("old.jpg", _jpg(), "image/jpeg"))])
    info = client.get(f"/api/projects/{pid}/datasets/legacy").json()
    label_file = Path(info["path"]) / "labels" / "old.txt"
    label_file.write_text("0 0.95 0.5 0.5 0.2\n", encoding="utf-8")
    got = client.get(f"/api/projects/{pid}/datasets/legacy/labels/old.jpg").json()
    assert len(got["boxes"]) == 1
    b = got["boxes"][0]
    assert b["cx"] + b["w"] / 2 <= 1 + 1e-9



def test_dataset_isolation_between_projects(client):
    p1 = client.post("/api/projects", json={"name": "P1"}).json()["project"]["id"]
    p2 = client.post("/api/projects", json={"name": "P2"}).json()["project"]["id"]
    client.post(f"/api/projects/{p1}/datasets", json={"name": "only-p1"})
    assert client.get(f"/api/projects/{p1}/datasets/only-p1").status_code == 200
    assert client.get(f"/api/projects/{p2}/datasets/only-p1").status_code == 404
