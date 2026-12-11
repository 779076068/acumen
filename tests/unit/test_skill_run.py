"""单步执行（不走工作流、逐个技能推进）的接口契约。"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from visionagent.kernel.config import load_config
from visionagent.server.app import create_app
from visionagent.server.skill_run import build_single_skill_spec


def _registry():
    from visionagent.kernel.registry import SkillRegistry

    reg = SkillRegistry()
    return reg


def test_single_skill_spec_declares_inputs_and_binds_them():
    """输入必须作为工作流输入声明，否则 run.json 不会记录，重跑就拿不到。"""
    reg = _registry()
    skill = reg.get("dataset.scan")
    images = "/tmp/does-not-matter"
    spec = build_single_skill_spec(skill, {"source": images}, {"limit": 5})
    assert "source" in spec.inputs
    step = spec.steps[0]
    assert step.with_["source"] == "${inputs.source}"
    assert step.params["limit"] == "${params.limit}"
    assert spec.params["limit"] == 5
    assert spec.group == "单步执行"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("VISIONAGENT_AUTH", "off")
    home = tmp_path / "home"
    home.mkdir()
    cfg = load_config(home=home)
    app = create_app(cfg)
    with TestClient(app) as c:
        yield c


def test_skill_run_records_skill_and_inputs(client, tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    from PIL import Image

    Image.new("RGB", (32, 24), (10, 20, 30)).save(images / "a.jpg")

    res = client.post("/api/skills/dataset.scan/run", json={
        "inputs": {"source": str(images)},
        "params": {"limit": 3},
    })
    assert res.status_code == 200, res.text
    run_id = res.json()["run_id"]

    detail = {}
    for _ in range(50):
        detail = client.get(f"/api/runs/{run_id}").json()
        if detail["status"] in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(0.1)

    assert detail["status"] == "succeeded", detail
    assert detail["skill"] == "dataset.scan"
    assert detail["inputs"]["source"] == str(images)
    assert detail["params"]["limit"] == 3

    listed = client.get("/api/runs", params={"skill": "dataset.scan"}).json()
    assert [r["run_id"] for r in listed["runs"]] == [run_id]

    other = client.get("/api/runs", params={"skill": "autolabel.yolo"}).json()
    assert other["runs"] == []

    again = client.post(f"/api/runs/{run_id}/rerun")
    assert again.status_code == 200, again.text
    body = again.json()
    assert body["kind"] == "skill" and body["skill"] == "dataset.scan"
    assert body["run_id"] != run_id


def test_skill_run_rejects_unknown_input(client):
    res = client.post("/api/skills/dataset.scan/run", json={"inputs": {"images": "/tmp/x"}})
    assert res.status_code == 400
    assert "未知输入" in res.json()["message"]


def test_ui_no_longer_says_trial_run():
    """「试跑」是调试口吻，正式入口统一叫「单步执行」。"""
    static = Path(__file__).resolve().parents[2] / "src" / "visionagent" / "server" / "static"
    for name in ("app.js", "manual.html", "index.html"):
        text = (static / name).read_text(encoding="utf-8")
        assert "试跑" not in text, f"{name} 里还残留「试跑」"
    app = (static / "app.js").read_text(encoding="utf-8")
    assert "单步执行" in app and "最近执行" in app
