"""训练包导出接口：结构检查 + zip 下载。"""

from __future__ import annotations

import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from visionagent.server.app import create_app


@pytest.fixture()
def client(home):
    app = create_app(home)
    with TestClient(app) as c:
        yield c


def _make_project_dataset(client, name="ds1", n=6, classes=2, split=False):
    created = client.post("/api/projects", json={"name": "导出测试", "description": "export"}).json()
    pid = created.get("project", {}).get("id") or created.get("id")
    client.post(f"/api/projects/{pid}/datasets", json={"name": name, "classes": [f"c{i}" for i in range(classes)]})

    # 直接往目录塞图片与标签，绕开上传接口（单测不关心上传逻辑）
    import json
    from pathlib import Path

    cfg = client.app.state.va.config
    ds_dir = Path(cfg.projects_dir) / pid / "datasets" / name
    (ds_dir / "images").mkdir(parents=True, exist_ok=True)
    (ds_dir / "labels").mkdir(exist_ok=True)
    (ds_dir / "classes.txt").write_text("\n".join(f"c{i}" for i in range(classes)) + "\n", encoding="utf-8")
    for i in range(n):
        sub_img = ds_dir / "images" / ("train" if split and i < n - 2 else ("val" if split else ""))
        sub_lab = ds_dir / "labels" / ("train" if split and i < n - 2 else ("val" if split else ""))
        sub_img.mkdir(parents=True, exist_ok=True)
        sub_lab.mkdir(parents=True, exist_ok=True)
        (sub_img / f"img{i}.jpg").write_bytes(b"\xff\xd8\xff" + bytes([i]) * 16)
        (sub_lab / f"img{i}.txt").write_text(f"{i % classes} 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return pid, ds_dir


def test_export_info_warns_when_not_split(client):
    pid, _ = _make_project_dataset(client)
    info = client.get(f"/api/projects/{pid}/datasets/ds1/export/info").json()
    assert info["images"] == 6
    assert info["has_split"] is False
    assert info["splits"] == []
    assert any("划分" in n for n in info["notes"])


def test_export_info_detects_split(client):
    pid, _ = _make_project_dataset(client, split=True)
    info = client.get(f"/api/projects/{pid}/datasets/ds1/export/info").json()
    assert info["has_split"] is True
    assert set(info["splits"]) == {"train", "val"}


def test_export_returns_trainable_zip(client):
    pid, _ = _make_project_dataset(client, split=True)
    res = client.get(f"/api/projects/{pid}/datasets/ds1/export")
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/zip"
    assert "ds1-train.zip" in res.headers.get("content-disposition", "")

    zf = zipfile.ZipFile(io.BytesIO(res.content))
    names = zf.namelist()
    assert "ds1/data.yaml" in names
    assert "ds1/classes.txt" in names
    assert "ds1/README.md" in names
    assert any(n.startswith("ds1/images/train/") for n in names)

    data_yaml = zf.read("ds1/data.yaml").decode("utf-8")
    assert "path: ." in data_yaml
    assert "images/train" in data_yaml


def test_export_unknown_dataset_404(client):
    created = client.post("/api/projects", json={"name": "空项目"}).json()
    pid = created.get("project", {}).get("id") or created.get("id")
    res = client.get(f"/api/projects/{pid}/datasets/nope/export")
    assert res.status_code in (400, 404)
