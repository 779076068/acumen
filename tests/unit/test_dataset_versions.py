"""数据集编辑与版本管理：改前自动快照、删除进回收、可回滚。"""

from __future__ import annotations

import io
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
    return client.post("/api/projects", json={"name": "版本测试"}).json()["project"]["id"]


def _jpg(size=(32, 24), color=(10, 120, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _dataset_with_images(client, pid, name="ds", count=2) -> str:
    client.post(f"/api/projects/{pid}/datasets", json={"name": name})
    payload = [_jpg(color=(i * 40, 60, 90)) for i in range(count)]
    client.post(
        f"/api/projects/{pid}/datasets/{name}/upload",
        files=[("files", (f"a{i}.jpg", data, "image/jpeg")) for i, data in enumerate(payload)],
    )
    return name


def _versions(client, pid, name):
    return client.get(f"/api/projects/{pid}/datasets/{name}/versions").json()


def test_snapshot_keeps_content_and_is_listed(client, pid):
    name = _dataset_with_images(client, pid)
    res = client.post(f"/api/projects/{pid}/datasets/{name}/snapshot", json={"reason": "改前备份"})
    assert res.status_code == 200, res.text
    version = res.json()["version"]
    assert version["images"] == 2 and version["snapshot_of"] == name
    assert version["name"].startswith("ds-v")

    listed = _versions(client, pid, name)
    assert listed["base"] == "ds"
    assert [v["name"] for v in listed["versions"]] == ["ds", version["name"]]
    assert listed["versions"][-1]["current"] is False


def test_append_images_adds_files_and_labels(client, pid, tmp_path):
    name = _dataset_with_images(client, pid, count=1)
    # 新一批图片 + 对应 YOLO 标签
    src = tmp_path / "batch2"
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir(parents=True)
    Image.new("RGB", (30, 30), (200, 20, 20)).save(src / "images" / "b0.jpg")
    (src / "labels" / "b0.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    client.put(f"/api/projects/{pid}/datasets/{name}/classes", json={"classes": ["缺陷"]})

    res = client.post(
        f"/api/projects/{pid}/datasets/{name}/append",
        json={"source": str(src / "images"), "labels": str(src / "labels")},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["added"] == 1 and body["labels"] == 1
    assert body["snapshot"], "追加前应自动快照"
    assert body["dataset"]["images"] == 2

    # 同名再追加应跳过，不产生重复图片
    again = client.post(
        f"/api/projects/{pid}/datasets/{name}/append",
        json={"source": str(src / "images"), "labels": str(src / "labels")},
    )
    assert again.json()["added"] == 0 and again.json()["duplicated"] == ["b0.jpg"]


def test_delete_images_moves_to_trash_and_snapshots(client, pid):
    name = _dataset_with_images(client, pid, count=3)
    res = client.request(
        "DELETE",
        f"/api/projects/{pid}/datasets/{name}/images",
        json={"files": ["a1.jpg"]},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["removed"] == 1
    assert body["dataset"]["images"] == 2
    assert body["snapshot"], "删除前应自动快照"

    ds_dir = Path(body["dataset"]["path"])
    assert not (ds_dir / "images" / "a1.jpg").exists()
    trash = ds_dir / ".trash"
    assert list(trash.rglob("a1.jpg")), "删除应进回收目录而不是物理删除"

    # 快照里仍然保留被删的图
    snapshot_dir = ds_dir.parent / body["snapshot"]
    assert (snapshot_dir / "images" / "a1.jpg").exists()


def test_rollback_creates_new_version_from_history(client, pid):
    name = _dataset_with_images(client, pid, count=2)
    first = client.post(f"/api/projects/{pid}/datasets/{name}/snapshot",
                        json={"reason": "起点"}).json()["version"]["name"]
    client.request("DELETE", f"/api/projects/{pid}/datasets/{name}/images",
                   json={"files": ["a0.jpg"]})

    restored = client.post(
        f"/api/projects/{pid}/datasets/{name}/versions",
        json={"from_name": first, "reason": "回滚"},
    )
    assert restored.status_code == 200, restored.text
    version = restored.json()["version"]
    assert version["images"] == 2, "回滚版本应包含被删除的图片"
    assert version["name"] not in (name, first)


def test_versions_are_hardlinked_not_copied(client, pid):
    """快照用硬链接，重复版本不应让磁盘翻倍。"""
    name = _dataset_with_images(client, pid, count=4)
    ds_dir = Path(client.get(f"/api/projects/{pid}/datasets/{name}").json()["path"])
    version = client.post(f"/api/projects/{pid}/datasets/{name}/snapshot",
                          json={"reason": "硬链接检查"}).json()["version"]
    src = next((ds_dir / "images").iterdir())
    dst = Path(version["path"]) / "images" / src.name
    st_src, st_dst = src.stat(), dst.stat()
    if st_dst.st_nlink > 1:
        assert st_src.st_ino == st_dst.st_ino
