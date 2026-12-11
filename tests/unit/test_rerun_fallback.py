"""重跑兜底：助手临时编排的管线如果没存成工作流，要给出能看懂的原因。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from visionagent.server.app import create_app


@pytest.fixture()
def client(home):
    app = create_app(home)
    with TestClient(app) as c:
        yield c


def _make_run(runs_dir: Path, run_id: str, workflow: str) -> None:
    d = runs_dir / run_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps({
        "run_id": run_id,
        "workflow": workflow,
        "status": "succeeded",
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {},
        "params": {},
    }, ensure_ascii=False), encoding="utf-8")


def test_rerun_explains_missing_workflow(client):
    runs_dir = Path(client.app.state.va.config.runs_dir)
    _make_run(runs_dir, "20261207-000000-ghost-wf-aaaa", "ghost-wf")

    resp = client.post("/api/runs/20261207-000000-ghost-wf-aaaa/rerun")
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "临时编排" in detail, detail
    assert "工作流" in detail


def test_rerun_missing_run_is_404(client):
    resp = client.post("/api/runs/no-such-run/rerun")
    assert resp.status_code == 404
