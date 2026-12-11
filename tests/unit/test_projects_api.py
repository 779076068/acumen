"""项目管理 API：CRUD、资产导入、隔离、运行归属。"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from visionagent.kernel.config import load_config
from visionagent.server.app import create_app

ROOT = Path(__file__).resolve().parents[2]
HELLO = ROOT / "config" / "workflows" / "hello.yaml"


@pytest.fixture()
def client(home):
    shutil.copy(HELLO, home.workflows_dir / "hello.yaml")
    app = create_app(load_config(home=home.home))
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def dataset_dir(tmp_path):
    d = tmp_path / "raw-data"
    (d / "images").mkdir(parents=True)
    (d / "labels").mkdir(parents=True)
    for i in range(3):
        (d / "images" / f"a{i}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        (d / "labels" / f"a{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (d / "classes.txt").write_text("cat\ndog\n", encoding="utf-8")
    return d


def test_create_and_list_projects(client):
    res = client.post("/api/projects", json={"name": "风机巡检", "description": "叶片缺陷"})
    assert res.status_code == 200, res.text
    pid = res.json()["project"]["id"]
    assert pid
    listed = client.get("/api/projects").json()
    assert listed["count"] == 1
    assert listed["projects"][0]["datasets"] == 0
    # 同名再加 → 新 id，不覆盖
    again = client.post("/api/projects", json={"name": "风机巡检"})
    assert again.status_code == 200
    assert again.json()["project"]["id"] != pid


def test_project_requires_name(client):
    assert client.post("/api/projects", json={"name": "  "}).status_code == 400


def test_import_dataset_and_isolation(client, dataset_dir):
    a = client.post("/api/projects", json={"name": "项目A"}).json()["project"]["id"]
    b = client.post("/api/projects", json={"name": "项目B"}).json()["project"]["id"]

    res = client.post(f"/api/projects/{a}/assets", json={
        "type": "dataset", "name": "batch1", "source_path": str(dataset_dir),
    })
    assert res.status_code == 200, res.text
    asset = res.json()["asset"]
    assert asset["files"] >= 6
    assert asset["images"] == 3
    assert asset["classes"] == 2
    assert Path(asset["path"]).is_dir()

    # 源目录仍在（复制而非移动）
    assert (dataset_dir / "classes.txt").exists()

    # 隔离：B 看不到 A 的数据集
    assert client.get(f"/api/projects/{b}/assets").json()["datasets"] == []
    assert client.get(f"/api/projects/{a}/assets").json()["datasets"][0]["name"] == "batch1"


def test_import_rejects_relative_and_missing(client, tmp_path):
    pid = client.post("/api/projects", json={"name": "P"}).json()["project"]["id"]
    rel = client.post(f"/api/projects/{pid}/assets", json={
        "type": "dataset", "name": "x", "source_path": "relative/path",
    })
    assert rel.status_code == 400
    missing = client.post(f"/api/projects/{pid}/assets", json={
        "type": "dataset", "name": "x", "source_path": str(tmp_path / "nope"),
    })
    assert missing.status_code in (400, 404)


def test_import_same_name_gets_suffix(client, dataset_dir):
    pid = client.post("/api/projects", json={"name": "P2"}).json()["project"]["id"]
    first = client.post(f"/api/projects/{pid}/assets", json={
        "type": "dataset", "name": "dup", "source_path": str(dataset_dir)}).json()["asset"]
    second = client.post(f"/api/projects/{pid}/assets", json={
        "type": "dataset", "name": "dup", "source_path": str(dataset_dir)}).json()["asset"]
    assert first["name"] == "dup"
    assert second["name"] == "dup-2"


def test_delete_asset(client, dataset_dir):
    pid = client.post("/api/projects", json={"name": "P3"}).json()["project"]["id"]
    client.post(f"/api/projects/{pid}/assets", json={
        "type": "model", "name": "w1", "source_path": str(dataset_dir / "classes.txt")})
    assets = client.get(f"/api/projects/{pid}/assets").json()
    assert len(assets["models"]) == 1
    res = client.delete(f"/api/projects/{pid}/assets/model/w1")
    assert res.status_code == 200
    assert client.get(f"/api/projects/{pid}/assets").json()["models"] == []


def test_delete_project_requires_name(client):
    pid = client.post("/api/projects", json={"name": "可删项目"}).json()["project"]["id"]
    assert client.delete(f"/api/projects/{pid}").status_code == 400
    assert client.delete(f"/api/projects/{pid}?confirm=乱写").status_code == 400
    ok = client.delete(f"/api/projects/{pid}?confirm=可删项目")
    assert ok.status_code == 200
    assert client.get("/api/projects").json()["count"] == 0


def test_run_belongs_to_project_and_filters(client):
    pid = client.post("/api/projects", json={"name": "运行归属"}).json()["project"]["id"]
    res = client.post("/api/runs", json={
        "workflow": "hello", "inputs": {"name": "p"}, "params": {}, "project": pid,
    })
    assert res.status_code == 200, res.text
    rid = res.json()["run_id"]
    for _ in range(60):
        detail = client.get(f"/api/runs/{rid}").json()
        if detail["status"] not in ("pending", "running"):
            break
        time.sleep(0.1)
    assert detail["project"] == pid
    assert detail["status"] == "succeeded"

    only = client.get(f"/api/runs?project={pid}").json()
    assert [r["run_id"] for r in only["runs"]] == [rid]
    other = client.get("/api/runs?project=no-such").json()
    assert other["runs"] == []


def test_run_with_unknown_project_rejected(client):
    res = client.post("/api/runs", json={
        "workflow": "hello", "inputs": {"name": "x"}, "params": {}, "project": "ghost",
    })
    assert res.status_code in (400, 404)
