from __future__ import annotations

import pytest

from visionagent.kernel.errors import ExpressionError
from visionagent.kernel.expr import evaluate, extract_output_refs, extract_step_refs, resolve

SCOPE = {
    "inputs": {"images": "/data/imgs", "n": 3},
    "params": {"conf": 0.25, "flag": True, "name": "demo"},
    "steps": {"scan": {"outputs": {"images": ["a.jpg", "b.jpg"]}, "status": "succeeded",
                       "metrics": {"count": 2}}},
}


def test_value_and_interpolation():
    assert evaluate("params.conf * 2", SCOPE) == 0.5
    assert resolve("${params.name}-x", SCOPE) == "demo-x"
    assert resolve(["${params.conf}", "${inputs.n}"], SCOPE) == [0.25, 3]
    assert resolve({"a": "${steps.scan.outputs.images}"}, SCOPE)["a"] == ["a.jpg", "b.jpg"]


def test_whole_expression_keeps_type():
    assert resolve("${steps.scan.outputs.images}", SCOPE) == ["a.jpg", "b.jpg"]
    assert isinstance(resolve("${steps.scan.metrics.count}", SCOPE), int)


def test_condition_semantics():
    assert evaluate("len(steps.scan.outputs.images) > 1 and params.flag", SCOPE) is True
    assert evaluate("params.conf > 0.5", SCOPE) is False
    assert evaluate("'demo' in params.name", SCOPE) is True
    assert evaluate("'ok' if params.conf < 1 else 'bad'", SCOPE) == "ok"


def test_missing_name_and_key_have_helpful_error():
    with pytest.raises(ExpressionError) as exc:
        evaluate("nope.x", SCOPE)
    assert "nope" in str(exc.value)
    with pytest.raises(ExpressionError):
        evaluate("steps.scan.outputs.missing", SCOPE)


def test_rejects_unsafe_syntax():
    for bad in ("__import__('os').system('echo hi')", "open('x')", "params.__class__",
                "[x for x in range(3)]", "lambda: 1", "params.conf.__class__"):
        with pytest.raises(ExpressionError):
            evaluate(bad, SCOPE)


def test_extract_refs():
    value = {"a": "${steps.x.outputs.labels}", "b": ["${steps.y.outputs.images}"]}
    assert extract_step_refs(value) == {"x", "y"}
    assert extract_output_refs(value) == {("x", "labels"), ("y", "images")}
