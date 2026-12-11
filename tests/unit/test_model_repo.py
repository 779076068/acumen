"""模型库：固定目录上传、列表、重名与格式校验。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from visionagent.server.app import create_app


def test_model_repo_upload_and_list(home):
    with TestClient(create_app(home)) as client:
        empty = client.get("/api/models").raise_for_status().json()
        assert empty["models"] == []
        assert Path(empty["dir"]) == Path(home.data_dir) / "models"

        first = client.post("/api/models/upload", files={
            "file": ("demo.pt", b"fake-weights", "application/octet-stream"),
        }).raise_for_status().json()
        saved = Path(first["model"]["path"])
        assert saved.is_file() and saved.parent == Path(home.data_dir) / "models"
        assert first["model"]["name"] == "demo.pt"

        second = client.post("/api/models/upload", files={
            "file": ("demo.pt", b"another", "application/octet-stream"),
        }).raise_for_status().json()
        assert second["model"]["name"] == "demo-2.pt"

        listing = client.get("/api/models").raise_for_status().json()
        assert {item["name"] for item in listing["models"]} == {"demo.pt", "demo-2.pt"}


def test_model_repo_rejects_other_extensions(home):
    with TestClient(create_app(home)) as client:
        response = client.post("/api/models/upload", files={
            "file": ("notes.txt", b"not a model", "text/plain"),
        })
        assert response.status_code == 400
        assert "pt" in response.json()["message"]
