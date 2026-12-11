"""删除数据集是否真的从磁盘抹除：默认软删除 + 回收站恢复。"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from visionagent.kernel.config import load_config
from visionagent.server.app import create_app


def _jpg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (90, 60, 30)).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture()
def client(home):
    app = create_app(load_config(home=home.home))
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def ds_with_images(client):
    pid = client.post("/api/projects", json={"name": "回收站测试"}).json()["project"]["id"]
    client.post(f"/api/projects/{pid}/datasets", json={"name": "demo"})
    client.post(
        f"/api/projects/{pid}/datasets/demo/upload",
        files=[("files", ("a.jpg", _jpg(), "image/jpeg")), ("files", ("b.jpg", _jpg(), "image/jpeg"))],
    )
    client.put(f"/api/projects/{pid}/datasets/demo/classes", json={"classes": ["x"]})
    info = client.get(f"/api/projects/{pid}/datasets/demo").json()
    return pid, Path(info["path"])


def test_delete_is_soft_by_default(client, ds_with_images, home):
    pid, path = ds_with_images
    assert path.is_dir()

    res = client.delete(f"/api/projects/{pid}/datasets/demo")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["purged"] is False
    assert body["trash_name"]

    # 原位置没了，但数据还在项目回收站里
    assert not path.exists()
    trash = client.get(f"/api/projects/{pid}/trash").json()
    assert trash["count"] == 1
    item = trash["items"][0]
    assert item["name"] == "demo"
    assert item["type"] == "dataset"
    assert Path(item["path"]).is_dir()
    assert (Path(item["path"]) / "images" / "a.jpg").is_file()


def test_restore_from_trash(client, ds_with_images):
    pid, path = ds_with_images
    trash_name = client.delete(f"/api/projects/{pid}/datasets/demo").json()["trash_name"]

    res = client.post(f"/api/projects/{pid}/trash/{trash_name}/restore")
    assert res.status_code == 200, res.text
    assert res.json()["name"] == "demo"
    # 数据回来了，图片还在
    back = client.get(f"/api/projects/{pid}/datasets/demo").json()
    assert back["images"] == 2
    assert (Path(back["path"]) / "images" / "b.jpg").is_file()
    # 回收站空了
    assert client.get(f"/api/projects/{pid}/trash").json()["count"] == 0


def test_purge_really_deletes(client, ds_with_images):
    pid, path = ds_with_images
    trash_name = client.delete(f"/api/projects/{pid}/datasets/demo").json()["trash_name"]
    item = client.get(f"/api/projects/{pid}/trash").json()["items"][0]
    trash_path = Path(item["path"])

    res = client.delete(f"/api/projects/{pid}/trash/{trash_name}")
    assert res.status_code == 200
    assert not trash_path.exists()
    assert client.get(f"/api/projects/{pid}/trash").json()["count"] == 0


def test_delete_with_purge_flag(client, ds_with_images):
    pid, path = ds_with_images
    res = client.delete(f"/api/projects/{pid}/datasets/demo?purge=true")
    assert res.status_code == 200
    assert res.json()["purged"] is True
    assert not path.exists()
    assert client.get(f"/api/projects/{pid}/trash").json()["count"] == 0


def test_asset_delete_also_soft(client, ds_with_images):
    """模型/数据集走同一个接口时也应软删除。"""
    pid, path = ds_with_images
    res = client.delete(f"/api/projects/{pid}/assets/dataset/demo")
    assert res.status_code == 200
    assert res.json()["purged"] is False
    assert client.get(f"/api/projects/{pid}/trash").json()["count"] == 1
    assert not path.exists()


def test_restore_conflict_renames(client, ds_with_images):
    """恢复时若同名已存在，自动改名而不是覆盖。"""
    pid, path = ds_with_images
    trash_name = client.delete(f"/api/projects/{pid}/datasets/demo").json()["trash_name"]
    client.post(f"/api/projects/{pid}/datasets", json={"name": "demo"})   # 占位
    res = client.post(f"/api/projects/{pid}/trash/{trash_name}/restore")
    assert res.status_code == 200
    assert res.json()["name"].startswith("demo-restored-")
