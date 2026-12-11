"""回归：助手要能按项目模型名（不是文件名）找到权重。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from visionagent.server.app import create_app


@pytest.fixture()
def client(home):
    with TestClient(create_app(home)) as c:
        yield c


def _make_project_model(client, pid: str, asset: str = "mask-demo-pt") -> Path:
    cfg = client.app.state.va.config
    target = Path(cfg.projects_dir) / pid / "models" / asset
    target.mkdir(parents=True, exist_ok=True)
    (target / "best.pt").write_bytes(b"x" * 1024)
    (target / "asset.json").write_text(
        json.dumps({"name": asset, "type": "model", "workflow": "wf-train"}), encoding="utf-8"
    )
    return target


def test_local_weights_include_project_models(client):
    from visionagent.server.routers.chat import _local_weights, _resolve_local_model

    pid = client.post("/api/projects", json={"name": "模型项目"}).json()["project"]["id"]
    _make_project_model(client, pid)
    state = client.app.state.va

    names = [n for n, _ in _local_weights(state, pid)]
    assert "mask-demo-pt" in names, names
    assert "mask-demo-pt/best.pt" in names, names

    resolved = _resolve_local_model(state, "mask-demo-pt", {}, pid)
    assert resolved["ok"] is True
    assert Path(resolved["path"]).name == "best.pt"
    assert Path(resolved["path"]).parent.name == "mask-demo-pt"


def test_project_models_are_not_visible_to_other_projects(client):
    from visionagent.server.routers.chat import _local_weights

    pid = client.post("/api/projects", json={"name": "A"}).json()["project"]["id"]
    other = client.post("/api/projects", json={"name": "B"}).json()["project"]["id"]
    _make_project_model(client, pid)
    state = client.app.state.va
    assert "mask-demo-pt" not in [n for n, _ in _local_weights(state, other)]


def test_convert_request_builds_export_and_save(client):
    """「把 X 转成 onnx」要出 export.onnx → model.save，且带上真实权重路径。

    关闭自动执行时（allow_run=False）平台会拦下运行，但**管线本身仍要算出来**，
    放在 `data.pipeline` 里——用户点「手动运行」就能直接用，不用重说一遍。
    """
    pid = client.post("/api/projects", json={"name": "转换项目"}).json()["project"]["id"]
    _make_project_model(client, pid)
    resp = client.post("/api/agent/chat", json={
        "message": "帮我把mask-demo-pt模型转换成onnx格式",
        "project": pid,
        "allow_run": False,
    })
    body = resp.json()
    acts = body.get("actions") or []
    assert acts, body
    act = acts[0]

    assert act["type"] == "answer", act
    assert "关闭了自动执行" in str(act.get("reply") or ""), act

    pipe = (act.get("data") or {}).get("pipeline") or {}
    assert pipe.get("steps") == ["export.onnx", "model.save"], act
    # 传给运行的是项目里那份权重的绝对路径，不是资产别名
    assert "mask-demo-pt" in str(pipe.get("model") or ""), act
