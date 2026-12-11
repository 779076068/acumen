"""工作流安装：skill、HTTP 接口、agent-plan 自动落盘。"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from visionagent.kernel.config import load_config
from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct
from visionagent.server.app import create_app
from visionagent.workflow.install import install_workflow, slugify
from visionagent.workflow.spec import load_workflow

ROOT = Path(__file__).resolve().parents[2]
HELLO = ROOT / "config" / "workflows" / "hello.yaml"
AGENT_PLAN = ROOT / "config" / "workflows" / "agent-plan.yaml"


def _hello_yaml() -> str:
    return HELLO.read_text(encoding="utf-8")


def test_slugify():
    assert slugify("Hello World") == "hello-world"
    assert slugify("  VLM_伪标签  ") == "vlm"
    assert slugify("") == "workflow"
    assert len(slugify("a" * 80)) <= 48


def test_install_writes_and_renames(tmp_path):
    reg = SkillRegistry()
    yaml_text = _hello_yaml()
    a = install_workflow(yaml_text, tmp_path, reg)
    assert a["name"] == "hello"
    assert (tmp_path / "hello.yaml").is_file()
    b = install_workflow(yaml_text, tmp_path, reg)
    assert b["name"] == "hello-2"
    # 文件名即工作流名，YAML 内 name 同步
    assert b["spec"].name == "hello-2"
    assert load_workflow(tmp_path / "hello-2.yaml").name == "hello-2"


def test_install_overwrite_and_error(tmp_path):
    reg = SkillRegistry()
    install_workflow(_hello_yaml(), tmp_path, reg, name="x")
    with pytest.raises(Exception):
        install_workflow(_hello_yaml(), tmp_path, reg, name="x", on_conflict="error")
    out = install_workflow(_hello_yaml(), tmp_path, reg, name="x", on_conflict="overwrite")
    assert out["overwritten"] is True


def test_install_rejects_invalid(tmp_path):
    reg = SkillRegistry()
    with pytest.raises(Exception):
        install_workflow("name: x\nsteps: []\n", tmp_path, reg)
    with pytest.raises(Exception):
        install_workflow(
            "apiVersion: visionagent/v1\nname: y\nsteps:\n  - id: a\n    skill: nope.none\n    with: {}\n",
            tmp_path, reg,
        )
    assert not list(tmp_path.glob("*.yaml"))


def test_dry_run_does_not_write(tmp_path):
    reg = SkillRegistry()
    out = install_workflow(_hello_yaml(), tmp_path, reg, dry_run=True)
    assert out["dry_run"] is True
    assert not (tmp_path / "hello.yaml").exists()


def test_install_skill(tmp_path):
    res = run_skill_direct(
        "workflow.install",
        inputs={"yaml": _hello_yaml()},
        params={"name": "from-skill"},
        workdir=tmp_path / "run",
        config=load_config(home=tmp_path / "home"),
    )
    assert res.outputs["name"] == "from-skill"
    assert Path(res.outputs["path"]).is_file()
    assert res.outputs["spec"]["name"] == "from-skill"


def test_http_save_uses_installer(home):
    (home.workflows_dir).mkdir(parents=True, exist_ok=True)
    app = create_app(load_config(home=home.home))
    with TestClient(app) as c:
        res = c.post("/api/workflows", json={"name": "saved-one", "yaml": _hello_yaml()})
        assert res.status_code == 200
        assert (home.workflows_dir / "saved-one.yaml").is_file()
        # 同名再来（不覆盖）→ 409
        again = c.post("/api/workflows", json={"name": "saved-one", "yaml": _hello_yaml()})
        assert again.status_code == 409
        # 工作流列表能立刻看到
        names = [w["name"] for w in c.get("/api/workflows").json()["workflows"]]
        assert "saved-one" in names


def test_agent_plan_installs_workflow(home, monkeypatch):
    """agent-plan 跑完应把生成的 YAML 装进 workflows 目录。"""
    from visionagent.workflow.executor import WorkflowRunner

    monkeypatch.setattr("visionagent.kernel.config.get_config", lambda *a, **k: load_config(home=home.home))
    shutil.copy(AGENT_PLAN, home.workflows_dir / "agent-plan.yaml")
    spec = WorkflowRunner(SkillRegistry(), load_config(home=home.home)).prepare(
        str(home.workflows_dir / "agent-plan.yaml")
    )[0]

    before = {p.name for p in home.workflows_dir.glob("*.yaml")}
    result = WorkflowRunner(SkillRegistry(), load_config(home=home.home)).run(
        spec, inputs={"text": "用 YOLO 给图片打预标注并出体检报告"}, params={"install": True}
    )
    assert result.status == "succeeded", [(s.id, s.status, s.error) for s in result.steps]
    installed = [s for s in result.steps if s.id == "install"]
    assert installed and installed[0].status == "succeeded", installed
    after = {p.name for p in home.workflows_dir.glob("*.yaml")}
    assert len(after - before) == 1
