"""运行状态持久化与产物还原测试。"""

from __future__ import annotations

import json

from visionagent.kernel.contracts import Artifact, RunRecord, StepRecord
from visionagent.workflow.state import RunStore, atomic_write_json


def test_atomic_write_and_run_roundtrip(tmp_path):
    store = RunStore(tmp_path / "r").ensure()
    rec = RunRecord(run_id="r1", workflow="w", status="running", inputs={"a": 1})
    store.save_run(rec)
    loaded = store.load_run()
    assert loaded is not None and loaded.run_id == "r1" and loaded.inputs == {"a": 1}
    assert not list((tmp_path / "r").glob("*.tmp"))


def test_step_state_restores_artifacts(tmp_path):
    store = RunStore(tmp_path / "r").ensure()
    art = Artifact(id="art-1", kind="label_set", path="steps/a/out/labels",
                   root=str(tmp_path / "r"), sha256="deadbeef", size=12)
    step = StepRecord(id="a", skill="core.echo", status="succeeded",
                      outputs={"labels": art, "n": 3, "nested": [art]})
    store.save_step(step)
    loaded = store.load_steps()["a"]
    assert isinstance(loaded.outputs["labels"], Artifact)
    assert loaded.outputs["labels"].abs_path() == (tmp_path / "r" / "steps/a/out/labels")
    assert isinstance(loaded.outputs["nested"][0], Artifact)


def test_outputs_roundtrip(tmp_path):
    store = RunStore(tmp_path / "r").ensure()
    store.save_outputs({"x": 1, "y": [1, 2]})
    assert store.load_outputs() == {"x": 1, "y": [1, 2]}
    assert json.loads((tmp_path / "r" / "outputs.json").read_text(encoding="utf-8"))["x"] == 1


def test_missing_files_are_tolerated(tmp_path):
    store = RunStore(tmp_path / "empty")
    assert store.load_run() is None
    assert store.load_steps() == {}
    assert store.load_outputs() == {}


def test_atomic_write_replaces_content(tmp_path):
    p = tmp_path / "a.json"
    atomic_write_json(p, {"v": 1})
    atomic_write_json(p, {"v": 2})
    assert json.loads(p.read_text(encoding="utf-8")) == {"v": 2}
