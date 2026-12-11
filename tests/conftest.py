from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visionagent.kernel.config import load_config  # noqa: E402
from visionagent.kernel.registry import SkillRegistry  # noqa: E402
from visionagent.workflow.executor import WorkflowRunner  # noqa: E402
from visionagent.workflow.spec import parse_workflow  # noqa: E402


@pytest.fixture(autouse=True)
def _no_auth(monkeypatch):
    """测试默认关闭登录（auth 专项测试自行打开并登录）。"""
    monkeypatch.setenv("VISIONAGENT_AUTH", "off")


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("VISIONAGENT_HOME", str(tmp_path))
    (tmp_path / "config" / "workflows").mkdir(parents=True, exist_ok=True)
    cfg = load_config(home=tmp_path)
    cfg.auth_enabled = False
    cfg.ensure_dirs()
    return cfg


@pytest.fixture()
def registry():
    return SkillRegistry()


@pytest.fixture()
def runner(home, registry):
    return WorkflowRunner(registry, home)


@pytest.fixture()
def make_spec():
    def _make(steps, inputs=None, params=None, outputs=None, name="test-flow", execution=None):
        data = {
            "apiVersion": "visionagent/v1",
            "name": name,
            "inputs": inputs or {},
            "params": params or {},
            "steps": steps,
            "outputs": outputs or {},
        }
        if execution:
            data["execution"] = execution
        return parse_workflow(data)

    return _make


@pytest.fixture()
def hello_workflow():
    return ROOT / "config" / "workflows" / "hello.yaml"
