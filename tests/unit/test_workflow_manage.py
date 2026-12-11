"""工作流管理：删除（内置保护）、聊天草案直跑不落盘。"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from visionagent.kernel.config import load_config
from visionagent.server.app import create_app

ROOT = Path(__file__).resolve().parents[2]
WF = ROOT / "config" / "workflows"


@pytest.fixture()
def client(home):
    for name in ("hello.yaml", "quick-prelabel.yaml", "agent-plan.yaml"):
        shutil.copy(WF / name, home.workflows_dir / name)
    app = create_app(load_config(home=home.home))
    with TestClient(app) as c:
        yield c


def test_delete_custom_workflow(client, home):
    shutil.copy(WF / "hello.yaml", home.workflows_dir / "my-flow.yaml")
    res = client.delete("/api/workflows/my-flow")
    assert res.status_code == 200, res.text
    assert res.json()["builtin"] is False
    assert not (home.workflows_dir / "my-flow.yaml").exists()
    names = [w["name"] for w in client.get("/api/workflows").json()["workflows"]]
    assert "my-flow" not in names


def test_delete_builtin_requires_force(client, home):
    res = client.delete("/api/workflows/hello")
    assert res.status_code == 409
    assert "内置" in res.json()["message"]
    forced = client.delete("/api/workflows/hello?force=true")
    assert forced.status_code == 200
    assert forced.json()["builtin"] is True
    assert not (home.workflows_dir / "hello.yaml").exists()


def test_delete_missing_returns_404(client):
    assert client.delete("/api/workflows/nope").status_code == 404


def test_delete_rejects_path_traversal(client):
    res = client.delete("/api/workflows/..%2F..%2Fetc")
    assert res.status_code in (404, 400, 405)


def test_run_inline_yaml_without_installing(client, home):
    """聊天里的草案直接用 YAML 跑，不写 config/workflows/。"""
    yaml_text = (WF / "hello.yaml").read_text(encoding="utf-8")
    before = {p.name for p in home.workflows_dir.glob("*.yaml")}
    res = client.post("/api/runs", json={"workflow": yaml_text, "inputs": {"name": "chat"}, "params": {}})
    assert res.status_code == 200, res.text
    rid = res.json()["run_id"]
    for _ in range(50):
        detail = client.get(f"/api/runs/{rid}").json()
        if detail["status"] not in ("pending", "running"):
            break
        time.sleep(0.1)
    assert detail["status"] == "succeeded"
    after = {p.name for p in home.workflows_dir.glob("*.yaml")}
    assert before == after, "内联运行不应写入工作流目录"
    assert detail["workflow"] == "hello"
