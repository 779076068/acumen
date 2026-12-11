"""项目模型可以直接下载：单个权重给原文件，多文件打包。"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from visionagent.server.app import create_app


@pytest.fixture()
def client(home):
    with TestClient(create_app(home)) as c:
        yield c


def _project(client, name: str = "下载测试") -> str:
    return client.post("/api/projects", json={"name": name}).json()["project"]["id"]


def _put_model(client, pid: str, asset: str, files: dict[str, int]) -> Path:
    cfg = client.app.state.va.config
    root = Path(cfg.projects_dir) / pid / "models" / asset
    root.mkdir(parents=True, exist_ok=True)
    for filename, size in files.items():
        (root / filename).write_bytes(b"w" * size)
    (root / "asset.json").write_text(json.dumps({"name": asset, "type": "model"}), encoding="utf-8")
    return root


def test_single_weight_downloads_as_named_file(client):
    pid = _project(client)
    _put_model(client, pid, "mask-demo-pt", {"best.pt": 1024})
    resp = client.get(f"/api/projects/{pid}/assets/model/mask-demo-pt/download")
    assert resp.status_code == 200
    assert len(resp.content) == 1024
    # 下载回来叫资产名，不是 best (1).pt
    assert "mask-demo-pt.pt" in resp.headers.get("content-disposition", "")


def test_multiple_weights_are_zipped(client):
    pid = _project(client)
    _put_model(client, pid, "multi", {"best.pt": 16, "best.onnx": 32})
    resp = client.get(f"/api/projects/{pid}/assets/model/multi/download")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/zip"
    assert resp.content[:2] == b"PK"
    # 解出来能看到两个权重
    import io

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = set(zf.namelist())
    assert {"best.pt", "best.onnx"} <= names


def test_unknown_model_is_404(client):
    pid = _project(client)
    resp = client.get(f"/api/projects/{pid}/assets/model/nope/download")
    assert resp.status_code == 404


def test_illegal_name_rejected(client):
    pid = _project(client)
    resp = client.get(f"/api/projects/{pid}/assets/model/..%2Fsecret/download")
    assert resp.status_code in (400, 404)
