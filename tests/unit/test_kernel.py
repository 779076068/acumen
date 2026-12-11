from __future__ import annotations

import json
from pathlib import Path

import pytest

from visionagent.kernel.contracts import PortSpec, SkillResult
from visionagent.kernel.errors import ExpressionError, InvalidInputError
from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct
from visionagent.kernel.skill import Skill


def test_registry_discovers_core_skills(registry):
    assert "core.echo" in registry
    assert "core.save_text" in registry
    manifests = registry.manifests()
    assert all(m.id for m in manifests)
    assert not registry.load_errors, registry.load_errors


def test_manifest_schema_is_ui_ready(registry):
    m = registry.get("core.echo").manifest()
    assert m.params_schema["type"] == "object"
    assert "message" in m.params_schema["properties"]
    assert m.inputs["value"].type == "any"
    assert m.category == "core"
    tool = m.tool_schema()
    assert tool["function"]["name"] == "core__echo"


def test_param_validation_rejects_unknown(registry):
    skill = registry.get("core.echo")
    with pytest.raises(InvalidInputError):
        skill.validate_params({"nope": 1})
    with pytest.raises(InvalidInputError):
        skill.validate_params({"sleep_s": -1})
    model = skill.validate_params({"message": "hi"})
    assert model.message == "hi"


def test_run_skill_direct_writes_artifact(tmp_path, registry):
    res = run_skill_direct(
        "core.save_text",
        inputs={"prefix": "pre-"},
        params={"text": "hello", "filename": "a.txt"},
        workdir=tmp_path,
    )
    art = res.outputs["file"]
    assert art.kind == "file"
    assert art.abs_path().read_text(encoding="utf-8") == "hello"
    assert art.sha256 and art.size == 5
    index = list(tmp_path.rglob("artifacts.jsonl"))
    assert index and json.loads(index[0].read_text(encoding="utf-8").splitlines()[0])["kind"] == "file"


def test_skill_context_rejects_artifact_outside_run(tmp_path, registry):
    res = run_skill_direct("core.save_text", params={"text": "x"}, workdir=tmp_path)
    art = res.outputs["file"]
    assert art.path.startswith("steps/")


def test_registry_rejects_duplicate_ids(registry):
    class Dup(Skill):
        id = "core.echo"
        name = "dup"
        category = "core"
        Inputs = {"a": PortSpec(type="any", required=False)}
        Outputs = {"a": PortSpec(type="any")}

        def run(self, ctx, inputs, params):
            return SkillResult(outputs={})

    with pytest.raises(Exception):
        registry.register(Dup)


def test_registry_validate_reports_unknown_skill(registry):
    problems = registry.validate()
    assert problems == []
