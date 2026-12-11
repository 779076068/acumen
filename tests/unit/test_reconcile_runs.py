"""服务重启后留下的"僵尸运行"必须收尾，不能一直显示执行中。"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from visionagent.server.app import create_app


@pytest.fixture()
def client(home):
    app = create_app(home)
    with TestClient(app) as c:
        yield c


def _write_run(runs_dir: Path, run_id: str, status: str, steps: list[dict]) -> Path:
    d = runs_dir / run_id
    d.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc) - timedelta(minutes=5)
    (d / "run.json").write_text(json.dumps({
        "run_id": run_id,
        "workflow": "wf",
        "status": status,
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": None,
        "steps": steps,
    }, ensure_ascii=False), encoding="utf-8")
    return d


def test_reconcile_closes_orphaned_run(client):
    runs_dir = Path(client.app.state.va.config.runs_dir)
    d = _write_run(runs_dir, "20261207-000000-wf-zzzz", "running", [
        {"id": "split", "status": "succeeded", "finished_at": "2026-12-07T00:00:01+00:00"},
        {"id": "train", "status": "running"},
        {"id": "export", "status": "pending"},
    ])

    result = client.app.state.va.reconcile_interrupted_runs()
    assert result["fixed"] >= 1

    raw = json.loads((d / "run.json").read_text(encoding="utf-8"))
    assert raw["status"] == "failed"
    assert "中断" in raw["error"]
    assert raw["finished_at"]

    statuses = {s["id"]: s["status"] for s in raw["steps"]}
    assert statuses["split"] == "succeeded", "已完成的步骤不要动"
    assert statuses["train"] == "failed"
    assert statuses["export"] == "skipped"


def test_reconcile_leaves_finished_runs_alone(client):
    runs_dir = Path(client.app.state.va.config.runs_dir)
    d = _write_run(runs_dir, "20261207-000001-wf-yyyy", "succeeded", [])
    before = (d / "run.json").read_text(encoding="utf-8")

    client.app.state.va.reconcile_interrupted_runs()
    assert (d / "run.json").read_text(encoding="utf-8") == before


def test_run_list_shows_interrupted_as_failed(client):
    runs_dir = Path(client.app.state.va.config.runs_dir)
    _write_run(runs_dir, "20261207-000002-wf-xxxx", "running", [{"id": "a", "status": "running"}])
    client.app.state.va.reconcile_interrupted_runs()

    rows = client.get("/api/runs?limit=10").json()["runs"]
    row = next(r for r in rows if r["run_id"] == "20261207-000002-wf-xxxx")
    assert row["status"] == "failed"
