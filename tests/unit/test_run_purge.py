"""批量清理运行记录：一键清空 + 按日期/状态筛选。

运行记录会一直攒，几百条之后列表又慢又难找。这里保证三件事：
1. 能按项目 / 时间 / 状态过滤，只删该删的；
2. 正在跑的永远不删；
3. 真正删除必须带 confirm=purge，dry_run 只统计。
"""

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


def _make_run(runs_dir: Path, run_id: str, *, project: str, status: str,
              started: datetime) -> Path:
    d = runs_dir / run_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps({
        "run_id": run_id, "workflow": "wf", "project": project,
        "status": status, "started_at": started.isoformat(timespec="seconds"),
    }, ensure_ascii=False), encoding="utf-8")
    (d / "events.jsonl").write_text("{}\n" * 10, encoding="utf-8")
    return d


def test_purge_all_for_project(client):
    runs_dir = Path(client.app.state.va.config.runs_dir)
    now = datetime.now(timezone.utc)
    keep = _make_run(runs_dir, "20261201-000000-wf-aaaa", project="other", status="succeeded", started=now)
    gone1 = _make_run(runs_dir, "20261201-000001-wf-bbbb", project="p1", status="succeeded", started=now)
    gone2 = _make_run(runs_dir, "20261201-000002-wf-cccc", project="p1", status="failed", started=now)

    res = client.delete("/api/runs", params={"project": "p1", "confirm": "purge"}).json()
    assert res["deleted"] == 2
    assert not gone1.exists() and not gone2.exists()
    assert keep.exists(), "别的项目不该被删"
    assert res["size"] > 0


def test_purge_respects_cutoff_date(client):
    runs_dir = Path(client.app.state.va.config.runs_dir)
    now = datetime.now(timezone.utc)
    old = _make_run(runs_dir, "20261101-000000-wf-dddd", project="p1", status="succeeded",
                    started=now - timedelta(days=40))
    recent = _make_run(runs_dir, "20261205-000000-wf-eeee", project="p1", status="succeeded",
                       started=now - timedelta(days=2))

    cutoff = (now - timedelta(days=7)).date().isoformat()
    res = client.delete("/api/runs", params={"project": "p1", "before": cutoff,
                                            "confirm": "purge"}).json()
    assert res["deleted"] == 1
    assert not old.exists()
    assert recent.exists(), "7 天内的不该删"


def test_purge_only_failed(client):
    runs_dir = Path(client.app.state.va.config.runs_dir)
    now = datetime.now(timezone.utc)
    ok = _make_run(runs_dir, "20261201-000003-wf-ffff", project="p1", status="succeeded", started=now)
    bad = _make_run(runs_dir, "20261201-000004-wf-gggg", project="p1", status="failed", started=now)

    res = client.delete("/api/runs", params={"project": "p1", "status": "failed,cancelled",
                                            "confirm": "purge"}).json()
    assert res["deleted"] == 1
    assert ok.exists() and not bad.exists()


def test_purge_dry_run_counts_without_deleting(client):
    runs_dir = Path(client.app.state.va.config.runs_dir)
    now = datetime.now(timezone.utc)
    d = _make_run(runs_dir, "20261201-000005-wf-hhhh", project="p1", status="succeeded", started=now)

    res = client.delete("/api/runs", params={"project": "p1", "dry_run": "true"}).json()
    assert res["dry_run"] is True
    assert res["count"] == 1
    assert d.exists(), "dry_run 不能真删"


def test_purge_requires_confirm(client):
    resp = client.delete("/api/runs", params={"project": "p1"})
    assert resp.status_code == 400
    assert "confirm" in resp.json()["detail"]


def test_purge_skips_running(client):
    """正在跑的运行即使目录里写着 running 也不能删。"""
    runs_dir = Path(client.app.state.va.config.runs_dir)
    now = datetime.now(timezone.utc)
    d = _make_run(runs_dir, "20261201-000006-wf-iiii", project="p1", status="running", started=now)

    res = client.delete("/api/runs", params={"project": "p1", "confirm": "purge"}).json()
    assert res["deleted"] == 0
    assert res["skipped_active"] == 1
    assert d.exists()


def test_purge_keeps_non_run_dirs(client):
    """runs 目录里不是运行的东西别乱删。"""
    runs_dir = Path(client.app.state.va.config.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    stray = runs_dir / ".hidden"
    stray.mkdir(exist_ok=True)
    other = runs_dir / "not-a-run"
    other.mkdir(exist_ok=True)

    res = client.delete("/api/runs", params={"confirm": "purge"}).json()
    assert res["deleted"] == 0
    assert stray.exists() and other.exists()
