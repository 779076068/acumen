"""log.* skill 单测：正常路径 + 缺少运行数据/非法参数/密钥过滤等边界。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from visionagent.kernel.context import SkillContext
from visionagent.kernel.errors import InvalidInputError
from visionagent.kernel.log import EventLogger
from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct

LOG_IDS = ["log.event", "log.snapshot", "log.report"]


@pytest.fixture()
def reg() -> SkillRegistry:
    return SkillRegistry(packages=["visionagent.skills.viz", "visionagent.skills.log"])


def _ctx(cfg, run_dir: Path, run_id: str, step_id: str = "log_summary") -> SkillContext:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = EventLogger(run_dir=run_dir, run_id=run_id)
    return SkillContext(run_id=run_id, run_dir=run_dir, config=cfg, logger=logger, step_id=step_id)


def _fake_run(cfg, *, run_id="run-demo", status="failed") -> Path:
    run_dir = Path(cfg.runs_dir) / run_id
    (run_dir / "steps" / "detect").mkdir(parents=True, exist_ok=True)
    (run_dir / "steps" / "export").mkdir(parents=True, exist_ok=True)
    run = {
        "run_id": run_id,
        "workflow": "audit-labels",
        "workflow_version": "1.0.0",
        "status": status,
        "started_at": "2026-11-24T12:00:00+00:00",
        "finished_at": "2026-11-24T12:00:12+00:00",
        "duration_s": 12.5,
        "warnings": ["3 张图片缺少标签"],
        "error": None,
        "steps": [
            {
                "id": "detect",
                "skill": "viz.overlay",
                "status": "succeeded",
                "duration_s": 8.0,
                "attempts": 1,
                "message": "已渲染 3 张",
                "warnings": [],
                "artifacts": [
                    {"kind": "image_dir", "path": "steps/detect/out/overlay", "size": 2048},
                ],
            },
            {
                "id": "export",
                "skill": "viz.report",
                "status": "failed",
                "duration_s": 4.5,
                "attempts": 2,
                "error": "磁盘写入失败",
                "warnings": ["输出目录只读"],
                "artifacts": [],
            },
        ],
        "env": {"python": "3.11.9", "platform": "Windows", "cuda": False, "git_commit": "abc1234"},
    }
    (run_dir / "run.json").write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")
    events = [
        {"ts": "2026-11-24T12:00:00.000+00:00", "type": "run.started", "workflow": "audit-labels"},
        {"ts": "2026-11-24T12:00:01.000+00:00", "type": "step.started", "step_id": "detect"},
        {"ts": "2026-11-24T12:00:09.000+00:00", "type": "step.finished", "step_id": "detect",
         "status": "succeeded", "duration_s": 8.0},
        {"ts": "2026-11-24T12:00:09.500+00:00", "type": "log", "level": "warning",
         "step_id": "detect", "message": "2 张图无标签"},
        {"ts": "2026-11-24T12:00:12.000+00:00", "type": "step.failed", "step_id": "export",
         "error": "磁盘写入失败"},
        {"ts": "2026-11-24T12:00:12.500+00:00", "type": "run.finished", "status": "failed",
         "duration_s": 12.5},
    ]
    with open(run_dir / "events.jsonl", "w", encoding="utf-8") as f:
        for event in events:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    (run_dir / "steps" / "detect" / "state.json").write_text(
        json.dumps({"id": "detect", "skill": "viz.overlay", "status": "succeeded", "duration_s": 8.0}),
        encoding="utf-8",
    )
    return run_dir


# --------------------------------------------------------------------------- #
# 契约
# --------------------------------------------------------------------------- #
def test_log_skills_registered(reg):
    for sid in LOG_IDS:
        assert sid in reg.ids()
        manifest = reg.get(sid).manifest()
        assert manifest.category == "log"
    assert reg.validate() == []


# --------------------------------------------------------------------------- #
# log.event
# --------------------------------------------------------------------------- #
def test_log_event_emits_and_returns_event(tmp_path, reg, home):
    res = run_skill_direct(
        "log.event",
        params={
            "message": "标注体检完成",
            "level": "warning",
            "fields": {"images": 3, "report": str(tmp_path / "report.html")},
            "tags": ["audit", "viz"],
        },
        workdir=tmp_path,
        registry=reg,
        config=home,
    )
    event = res.outputs["event"]
    assert event["type"] == "audit"
    assert event["level"] == "warning"
    assert event["message"] == "标注体检完成"
    assert event["tags"] == ["audit", "viz"]
    assert event["fields"]["images"] == 3
    assert event["fields"]["report"].endswith("report.html")
    assert event["run_id"].startswith("direct-")
    assert event["step_id"] == "log_event"
    assert event["ts"]

    art = res.artifacts[0]
    assert art.kind == "json"
    on_disk = json.loads(art.abs_path().read_text(encoding="utf-8"))
    assert on_disk["message"] == "标注体检完成"

    events_file = Path(art.root) / "events.jsonl"
    records = [json.loads(line) for line in events_file.read_text(encoding="utf-8").splitlines() if line]
    audits = [r for r in records if r.get("type") == "audit"]
    assert audits and audits[-1]["message"] == "标注体检完成"
    assert audits[-1]["ts"] == event["ts"]  # 返回对象与事件流时间一致


def test_log_event_rejects_bad_level_and_empty_message(tmp_path, reg, home):
    with pytest.raises(InvalidInputError):
        run_skill_direct("log.event", params={"message": "x", "level": "fatal"},
                         workdir=tmp_path, registry=reg, config=home)
    with pytest.raises(InvalidInputError):
        run_skill_direct("log.event", params={"message": ""},
                         workdir=tmp_path, registry=reg, config=home)


# --------------------------------------------------------------------------- #
# log.snapshot
# --------------------------------------------------------------------------- #
def test_log_snapshot_filters_secrets(tmp_path, reg, home, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-appear")
    monkeypatch.setenv("MY_SERVICE_TOKEN", "tok-should-not-appear")
    monkeypatch.setenv("DB_PASSWORD", "pwd-should-not-appear")
    monkeypatch.setenv("HTTP_PROXY", "http://user:pw-should-not-appear@proxy.local:8080")

    res = run_skill_direct("log.snapshot", params={"note": "unit-test"},
                           workdir=tmp_path, registry=reg, config=home)
    snapshot = res.outputs["snapshot"]
    blob = json.dumps(snapshot, ensure_ascii=False)
    for secret in ("sk-should-not-appear", "tok-should-not-appear",
                   "pwd-should-not-appear", "pw-should-not-appear@"):
        assert secret not in blob

    env_vars = snapshot["env_vars"]
    assert isinstance(env_vars, dict) and env_vars
    for name in env_vars:
        upper = name.upper()
        assert not any(token in upper for token in ("KEY", "TOKEN", "SECRET", "PASSWORD"))
    assert "HTTP_PROXY" in env_vars
    assert ":***@" in env_vars["HTTP_PROXY"]

    assert snapshot["run_id"].startswith("direct-")
    assert snapshot["step_id"] == "log_snapshot"
    assert snapshot["note"] == "unit-test"
    assert snapshot["platform"]["runs_dir"]
    assert snapshot["platform"]["default_provider"]
    ids = {s["id"] for s in snapshot["skills"]}
    assert {"log.snapshot", "viz.overlay"} <= ids
    assert all("version" in s for s in snapshot["skills"])

    art = res.artifacts[0]
    assert art.kind == "json"
    assert json.loads(art.abs_path().read_text(encoding="utf-8"))["kind"] == "snapshot"


def test_log_snapshot_can_disable_sections(tmp_path, reg, home):
    res = run_skill_direct(
        "log.snapshot",
        params={"include_env": False, "include_skills": False, "include_git": False, "note": "min"},
        workdir=tmp_path, registry=reg, config=home,
    )
    snapshot = res.outputs["snapshot"]
    assert snapshot["env_vars"] is None
    assert snapshot["skills"] == []
    assert "git_commit" not in snapshot["env"]
    assert snapshot["note"] == "min"
    assert res.metrics["skills"] == 0.0


# --------------------------------------------------------------------------- #
# log.report
# --------------------------------------------------------------------------- #
def test_log_report_markdown_summarizes_run(tmp_path, reg, home):
    run_dir = _fake_run(home)
    ctx = _ctx(home, run_dir, "run-demo")
    skill = reg.get("log.report")
    res = skill.run(ctx, {}, skill.validate_params({"format": "markdown", "max_events": 3}))

    art = res.outputs["report"]
    assert art.kind == "file"
    assert art.abs_path().is_file()
    text = art.abs_path().read_text(encoding="utf-8")
    for needle in ("运行报告", "run-demo", "audit-labels", "detect", "export",
                   "磁盘写入失败", "关键事件", "产物", "警告", "3 张图片缺少标签"):
        assert needle in text
    assert "2 张图无标签" in text  # 来自 events.jsonl 的 warning
    assert "abc1234" in text  # 环境快照
    assert "· 8.00s" in text  # step.finished 事件耗时回退到 state.json 的最终耗时

    summary = res.outputs["summary"]
    assert summary["status"] == "failed"
    assert summary["steps"] == 2
    assert summary["failed_steps"] == 1
    assert summary["artifacts"] == 1
    assert summary["events"] == 3
    assert summary["data_missing"] is False
    json.dumps(summary, ensure_ascii=False)


def test_log_report_html_has_no_external_links(tmp_path, reg, home):
    run_dir = _fake_run(home)
    ctx = _ctx(home, run_dir, "run-demo", step_id="log_summary_html")
    skill = reg.get("log.report")
    res = skill.run(ctx, {}, skill.validate_params({"format": "html"}))
    text = res.outputs["report"].abs_path().read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in text
    assert "磁盘写入失败" in text
    assert "http://" not in text and "https://" not in text
    assert res.outputs["summary"]["format"] == "html"
    assert res.outputs["report"].abs_path().suffix == ".html"


def test_log_report_degrades_without_data(tmp_path, reg, home):
    run_dir = tmp_path / "runs" / "empty-run"
    ctx = _ctx(home, run_dir, "empty-run")
    skill = reg.get("log.report")
    res = skill.run(ctx, {}, skill.validate_params({}))
    text = res.outputs["report"].abs_path().read_text(encoding="utf-8")
    assert "数据缺失" in text
    assert "最小" in text
    summary = res.outputs["summary"]
    assert summary["data_missing"] is True
    assert summary["steps"] == 0


def test_log_report_unknown_run_id_degrades(tmp_path, reg, home):
    run_dir = _fake_run(home, run_id="run-live")
    ctx = _ctx(home, run_dir, "run-live")
    skill = reg.get("log.report")
    res = skill.run(ctx, {}, skill.validate_params({"run_id": "run-ghost"}))
    summary = res.outputs["summary"]
    assert summary["run_id"] == "run-ghost"
    assert summary["data_missing"] is True
    assert any("运行目录不存在" in m for m in summary["missing"])
    assert res.outputs["report"].abs_path().is_file()


def test_log_report_rejects_path_traversal(tmp_path, reg, home):
    run_dir = _fake_run(home, run_id="run-safe")
    ctx = _ctx(home, run_dir, "run-safe")
    skill = reg.get("log.report")
    with pytest.raises(InvalidInputError):
        skill.run(ctx, {}, skill.validate_params({"run_id": "../etc"}))
