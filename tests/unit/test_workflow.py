from __future__ import annotations

import json
import threading
import time

import pytest

from visionagent.kernel.errors import WorkflowValidationError
from visionagent.workflow.executor import WorkflowRunner
from visionagent.workflow.spec import load_workflow, parse_workflow


def _echo(step_id="a", **params):
    return {"id": step_id, "skill": "core.echo", "with": {"value": "x"}, "params": params}


def test_hello_workflow_end_to_end(runner, hello_workflow):
    result = runner.run(hello_workflow, inputs={"name": "世界"})
    assert result.status == "succeeded", result.model_dump()
    assert [s.status for s in result.steps] == ["succeeded"] * 3
    art = result.outputs["file"]
    assert art.abs_path().read_text(encoding="utf-8").startswith("你好，世界")
    run_dir = result.run_dir
    assert (json.loads(open(run_dir + "/run.json", encoding="utf-8").read()))["status"] == "succeeded"
    events = [json.loads(l) for l in open(run_dir + "/events.jsonl", encoding="utf-8")]
    types = {e["type"] for e in events}
    assert {"run.started", "step.started", "artifact.created", "run.finished"} <= types


def test_compile_rejects_unknown_skill(runner, make_spec):
    spec = make_spec([{"id": "a", "skill": "nope.missing", "with": {}}])
    with pytest.raises(WorkflowValidationError) as exc:
        runner.prepare(spec)
    assert "未注册" in str(exc.value)


def test_compile_rejects_missing_required_input(runner, registry, make_spec):
    from visionagent.kernel.contracts import PortSpec, SkillResult
    from visionagent.kernel.skill import Skill

    class NeedInput(Skill):
        id = "test.need_input"
        name = "需要输入"
        category = "core"
        Inputs = {"thing": PortSpec(type="json", required=True)}
        Outputs = {"ok": PortSpec(type="json")}

        def run(self, ctx, inputs, params):
            return SkillResult(outputs={"ok": True})

    registry.register(NeedInput)
    spec = make_spec([{"id": "a", "skill": "test.need_input", "with": {}}])
    with pytest.raises(WorkflowValidationError):
        runner.prepare(spec)


def test_compile_detects_cycle(runner, make_spec):
    spec = make_spec([
        {"id": "a", "skill": "core.echo", "with": {"value": "${steps.b.outputs.value}"}},
        {"id": "b", "skill": "core.echo", "with": {"value": "${steps.a.outputs.value}"}},
    ])
    with pytest.raises(WorkflowValidationError) as exc:
        runner.prepare(spec)
    assert "循环" in str(exc.value)


def test_when_false_skips_step(runner, make_spec):
    spec = make_spec([
        _echo("a"),
        {"id": "b", "skill": "core.echo", "when": "False", "with": {"value": "y"}},
        {"id": "c", "skill": "core.echo", "with": {"value": "${steps.a.outputs.value}"}},
    ])
    res = runner.run(spec)
    assert res.status == "succeeded"
    assert [s.status for s in res.steps] == ["succeeded", "skipped", "succeeded"]


def test_retry_recovers(runner, make_spec):
    spec = make_spec([
        {
            "id": "flaky", "skill": "core.echo", "with": {"value": "v"},
            "params": {"fail_times": 2},
            "retry": {"max_attempts": 3, "delay_s": 0.01},
        }
    ])
    res = runner.run(spec)
    assert res.status == "succeeded"
    assert res.steps[0].attempts == 3


def test_retry_exhausted_fails_and_blocks_downstream(runner, make_spec):
    spec = make_spec([
        {"id": "bad", "skill": "core.echo", "with": {"value": "v"},
         "params": {"fail_times": 5, "fail_message": "boom"},
         "retry": {"max_attempts": 2, "delay_s": 0.01}},
        {"id": "after", "skill": "core.echo", "with": {"value": "${steps.bad.outputs.value}"}},
    ])
    res = runner.run(spec)
    assert res.status == "failed"
    assert res.steps[0].status == "failed"
    assert res.steps[0].attempts == 2
    assert res.steps[1].status == "blocked"


def test_timeout(runner, make_spec):
    spec = make_spec([
        {"id": "slow", "skill": "core.echo", "with": {"value": "v"},
         "params": {"sleep_s": 3}, "timeout_s": 1},
    ])
    t0 = time.time()
    res = runner.run(spec)
    assert res.status == "failed"
    assert "超过" in (res.steps[0].error or "")
    assert time.time() - t0 < 2.5


def test_foreach_collects_outputs(runner, make_spec, tmp_path):
    spec = make_spec([
        {
            "id": "each", "skill": "core.save_text",
            "foreach": {"items": "${inputs.names}", "as": "name", "concurrency": 3},
            "with": {"prefix": "${name}-"},
            "params": {"text": "hi-${name}", "filename": "f.txt"},
        }
    ], inputs={"names": {"type": "json", "required": True}})
    res = runner.run(spec, inputs={"names": ["a", "b", "c"]})
    assert res.status == "succeeded"
    files = res.outputs["file"] if "file" in res.outputs else None
    step = res.steps[0]
    assert len(step.outputs["file"]) == 3
    paths = [a.abs_path() for a in step.outputs["file"]]
    assert all(p.exists() for p in paths)
    assert step.metrics["processed"] == 3


def test_parallel_execution(runner, make_spec):
    steps = [
        {"id": f"s{i}", "skill": "core.echo", "with": {"value": i}, "params": {"sleep_s": 0.3}}
        for i in range(3)
    ]
    spec = make_spec(steps, execution={"mode": "parallel", "max_workers": 3})
    t0 = time.time()
    res = runner.run(spec)
    elapsed = time.time() - t0
    assert res.status == "succeeded"
    assert elapsed < 0.85, elapsed


def test_resume_reuses_successful_steps(runner, make_spec):
    spec = make_spec([_echo("a"), _echo("b")])
    first = runner.run(spec, run_id="run-resume-1")
    assert first.status == "succeeded"
    second = runner.run(spec, run_id="run-resume-1", resume=True)
    assert second.status == "succeeded"
    assert [s.status for s in second.steps] == ["cached", "cached"]


def test_failed_step_reruns_on_resume(runner, make_spec):
    spec = make_spec([
        {"id": "a", "skill": "core.echo", "with": {"value": 1}},
        {"id": "b", "skill": "core.echo", "with": {"value": 2},
         "params": {"fail_times": 1, "fail_message": "first only"}},
    ])
    first = runner.run(spec, run_id="run-resume-2")
    assert first.status == "failed"
    second = runner.run(spec, run_id="run-resume-2", resume=True)
    assert second.status == "succeeded"
    assert second.steps[0].status == "cached"
    assert second.steps[1].status == "succeeded"


def test_cancel_event_stops_run(runner, make_spec):
    spec = make_spec([
        {"id": "a", "skill": "core.echo", "with": {"value": 1}, "params": {"sleep_s": 0.2}},
        {"id": "b", "skill": "core.echo", "with": {"value": 2}},
    ])
    event = threading.Event()
    threading.Timer(0.05, event.set).start()
    res = runner.run(spec, cancel_event=event)
    assert res.status == "cancelled"


def test_continue_on_error_keeps_going(runner, make_spec):
    spec = make_spec([
        {"id": "bad", "skill": "core.echo", "with": {"value": 1},
         "params": {"fail_times": 9}, "continue_on_error": True},
        {"id": "next", "skill": "core.echo", "with": {"value": 2}, "needs": ["bad"]},
    ])
    res = runner.run(spec)
    assert res.steps[0].status == "failed"
    assert res.steps[1].status == "succeeded"


def test_workflow_outputs_and_metrics(runner, make_spec):
    spec = make_spec(
        [{"id": "a", "skill": "core.echo", "with": {"value": [1, 2, 3]}}],
        outputs={"n": "${steps.a.metrics.length}", "value": "${steps.a.outputs.value}"},
    )
    res = runner.run(spec)
    assert res.outputs["n"] == 3
    assert res.outputs["value"] == [1, 2, 3]


def test_input_validation(runner, make_spec):
    spec = make_spec([{"id": "a", "skill": "core.echo", "with": {"value": "${inputs.need}"}}],
                     inputs={"need": {"type": "json", "required": True}})
    from visionagent.kernel.errors import InvalidInputError

    with pytest.raises(InvalidInputError):
        runner.run(spec, inputs={})
    with pytest.raises(InvalidInputError):
        runner.run(spec, inputs={"need": 1, "extra": 2})


def test_load_workflow_yaml(tmp_path):
    p = tmp_path / "f.yaml"
    p.write_text(
        "apiVersion: visionagent/v1\nname: t\nsteps:\n  - id: a\n    skill: core.echo\n"
        "    with: {value: 1}\noutputs:\n  v: '${steps.a.outputs.value}'\n",
        encoding="utf-8",
    )
    spec = load_workflow(p)
    assert spec.name == "t" and spec.steps[0].with_["value"] == 1


def test_parse_workflow_accepts_camel_case():
    spec = parse_workflow({
        "apiVersion": "visionagent/v1", "name": "c",
        "steps": [{"id": "a", "skill": "core.echo", "with": {"value": 1},
                   "continueOnError": True, "timeoutS": 10}],
    })
    assert spec.steps[0].continue_on_error is True
    assert spec.steps[0].timeout_s == 10


def test_skip_missing_output_reference_fails_clearly(runner, make_spec):
    spec = make_spec([
        {"id": "a", "skill": "core.echo", "when": "False", "with": {"value": 1}},
        {"id": "b", "skill": "core.echo", "with": {"value": "${steps.a.outputs.value}"}},
    ])
    res = runner.run(spec)
    assert res.status == "failed"
    assert "value" in (res.steps[1].error or "")
