"""项目范围、已有交付包及 Windows 输出编码的回归。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from visionagent.kernel.config import load_config
from visionagent.server.app import create_app


def write_run(home, run_id: str, project: str, started_at: str, *, delivery: bool = False) -> None:
    path = home.runs_dir / run_id
    path.mkdir()
    (path / "run.json").write_text(json.dumps({
        "run_id": run_id, "workflow": "audit-labels", "project": project,
        "started_at": started_at, "status": "succeeded", "steps": [],
    }), encoding="utf-8")
    if delivery:
        (path / "deliverable").mkdir()
        (path / "deliverable" / "delivery.html").write_text("<h1>已交付</h1>", encoding="utf-8")


def test_project_delivery_list_reads_existing_files(home):
    write_run(home, "a-with-package", "first", "2026-12-02T10:00:00Z", delivery=True)
    write_run(home, "a-without-package", "first", "2026-12-02T11:00:00Z")
    write_run(home, "b-with-package", "second", "2026-12-02T12:00:00Z", delivery=True)
    with TestClient(create_app(home)) as client:
        rows = client.get("/api/runs", params={
            "project": "first", "limit": 1, "offset": 1,
        }).raise_for_status().json()["runs"]
        assert [row["run_id"] for row in rows] == ["a-with-package"]
        delivered = client.get("/api/runs", params={
            "project": "first", "delivery_only": "true",
        }).raise_for_status().json()["runs"]
        assert [row["run_id"] for row in delivered] == ["a-with-package"]
        metadata = delivered[0]["deliverable"]
        assert metadata["size"] > 0 and metadata["updated_at"]
        info = client.get("/api/runs/a-with-package").raise_for_status().json()
        assert info["deliverable"] == metadata
        assert "已交付" in client.get(metadata["url"]).raise_for_status().text


def test_assistant_uses_latest_run_from_requested_project(home):
    write_run(home, "a-project-run", "first", "2026-12-02T10:00:00Z")
    write_run(home, "b-project-run", "second", "2026-12-02T11:00:00Z")
    with TestClient(create_app(home)) as client:
        result = client.post("/api/agent/chat", json={
            "message": "上次运行怎么样", "project": "first",
        }).raise_for_status().json()
        assert result["provider"] == "rule"
        assert result["actions"][0]["run_id"] == "a-project-run"
        result = client.post("/api/agent/chat", json={
            "message": "上次运行怎么样", "project": "third",
        }).raise_for_status().json()
        assert result["actions"][0]["type"] == "answer"
        assert "还没有运行记录" in result["reply"]


def test_cli_skills_list_with_gbk_stdout(home):
    source = Path(__file__).resolve().parents[2] / "src"
    result = subprocess.run(
        [sys.executable, "-m", "visionagent.cli", "--home", str(home.home), "skills", "list"],
        env={**os.environ, "PYTHONIOENCODING": "gbk", "PYTHONPATH": str(source)},
        capture_output=True, encoding="gbk", timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "[ok]" in result.stdout and "个 skill" in result.stdout


def test_relative_settings_follow_workspace_home(tmp_path, monkeypatch):
    home = tmp_path / "workspace"
    config = home / "config"
    config.mkdir(parents=True)
    (config / "platform.yaml").write_text(
        "runs_dir: test-runs\ndata_dir: test-data\nworkflows_dir: config/workflows\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    settings = load_config(home=home, overrides={"cache_dir": tmp_path / "shared-cache"})
    assert settings.runs_dir == home / "test-runs"
    assert settings.data_dir == home / "test-data"
    assert settings.workflows_dir == config / "workflows"
    assert settings.cache_dir == tmp_path / "shared-cache"
