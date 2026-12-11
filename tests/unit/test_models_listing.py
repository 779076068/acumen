"""模型清单：/api/models 要同时给出模型库和当前项目的模型。"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from visionagent.server.app import create_app


@pytest.fixture()
def client(home):
    app = create_app(home)
    with TestClient(app) as c:
        yield c


def _dataset_project(client) -> str:
    pid = client.post("/api/projects", json={"name": "模型清单"}).json()["project"]["id"]
    return pid


def test_models_lists_repo_and_project(client, tmp_path):
    from pathlib import Path

    cfg = client.app.state.va.config
    repo = Path(cfg.data_dir) / "models"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "yolo26s.pt").write_bytes(b"x" * 1024)

    pid = _dataset_project(client)
    proj = Path(cfg.projects_dir) / pid / "models" / "exported"
    proj.mkdir(parents=True, exist_ok=True)
    (proj / "best.onnx").write_bytes(b"y" * 2048)
    (proj / "asset.json").write_text(json.dumps({"name": "exported"}), encoding="utf-8")

    data = client.get("/api/models", params={"project": pid}).json()
    by_source = {}
    for m in data["models"]:
        by_source.setdefault(m["source"], []).append(m)

    assert data["total"] == 2
    assert by_source["repo"][0]["name"] == "yolo26s.pt"
    assert by_source["project"][0]["name"] == "best.onnx"
    assert by_source["project"][0]["display"] == "exported"
    assert by_source["project"][0]["size"] == 2048


def test_models_without_project_skips_project_models(client):
    from pathlib import Path

    cfg = client.app.state.va.config
    repo = Path(cfg.data_dir) / "models"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "a.pt").write_bytes(b"x")

    pid = _dataset_project(client)
    proj = Path(cfg.projects_dir) / pid / "models" / "mine"
    proj.mkdir(parents=True, exist_ok=True)
    (proj / "b.onnx").write_bytes(b"y")

    data = client.get("/api/models").json()
    assert [m["name"] for m in data["models"]] == ["a.pt"]
