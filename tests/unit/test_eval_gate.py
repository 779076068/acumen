"""eval.detect 的 mAP 质量门禁：低于合格线要报警，可选直接判失败。"""

from __future__ import annotations

from pathlib import Path

import pytest

from visionagent.kernel.errors import VisionAgentError
from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct
from visionagent.skills.eval.detect import check_map_gate


# --------------------------------------------------------------------------- #
# 纯函数：判定逻辑
# --------------------------------------------------------------------------- #
def test_gate_disabled_by_default():
    out = check_map_gate({"mAP50": 0.1, "mAP50_95": 0.02})
    assert out["checked"] is False
    assert out["passed"] is True
    assert out["message"] == ""


def test_gate_passes_above_threshold():
    out = check_map_gate({"mAP50": 0.62}, min_map50=0.5)
    assert out["checked"] is True and out["passed"] is True
    assert out["checks"][0]["gap"] == pytest.approx(0.12)


def test_gate_reports_gap():
    out = check_map_gate({"mAP50": 0.42}, min_map50=0.5)
    assert out["passed"] is False
    assert "0.4200" in out["message"] and "0.50" in out["message"]
    assert "差 0.0800" in out["message"]


def test_gate_checks_both_levels():
    out = check_map_gate({"mAP50": 0.62, "mAP50_95": 0.21},
                         min_map50=0.5, min_map50_95=0.3)
    assert out["passed"] is False
    assert [c["name"] for c in out["checks"]] == ["mAP50", "mAP50_95"]
    assert "mAP50-95" in out["message"]


def test_gate_exact_threshold_counts_as_pass():
    assert check_map_gate({"mAP50": 0.5}, min_map50=0.5)["passed"] is True


# --------------------------------------------------------------------------- #
# 真实跑一次 eval.detect
# --------------------------------------------------------------------------- #
@pytest.fixture()
def eval_inputs(tmp_path):
    """20 张图 2 类，预测故意只对一半，mAP50 明显偏低。"""
    import numpy as np
    from PIL import Image

    ds = tmp_path / "ds"
    (ds / "images").mkdir(parents=True)
    (ds / "labels").mkdir()
    (ds / "classes.txt").write_text("ok\nng\n", encoding="utf-8")
    pred = tmp_path / "pred"
    (pred / "labels").mkdir(parents=True)
    (pred / "classes.txt").write_text("ok\nng\n", encoding="utf-8")

    for i in range(20):
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        arr[:, :, i % 3] = 90
        Image.fromarray(arr).save(ds / "images" / f"i{i}.png")
        (ds / "labels" / f"i{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n",
                                                 encoding="utf-8")
        # 一半图片预测为空：mAP 一定掉下来
        body = "" if i % 2 else "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n"
        (pred / "labels" / f"i{i}.txt").write_text(body, encoding="utf-8")
    return {"gt": str(ds), "pred": str(pred)}


def _run(tmp_path, inputs, params):
    return run_skill_direct(
        "eval.detect", inputs=inputs, params=params,
        workdir=tmp_path, registry=SkillRegistry(),
        run_dir=tmp_path / "runs" / "gate", run_id="gate", step_id="eval",
    )


def test_low_map_warns_but_run_succeeds(tmp_path, eval_inputs):
    result = _run(tmp_path, eval_inputs,
                  {"iou_threshold": 0.5, "conf_threshold": 0.25,
                   "min_map50": 0.99, "on_low_map": "warn"})
    text = " ".join(result.warnings)
    assert "质量门禁未通过" in text, result.warnings
    assert "mAP50" in text
    summary = (result.data or {}).get("summary") or {}
    assert summary["gate"]["passed"] is False


def test_low_map_fails_when_asked(tmp_path, eval_inputs):
    with pytest.raises(VisionAgentError) as exc:
        _run(tmp_path, eval_inputs,
             {"iou_threshold": 0.5, "conf_threshold": 0.25,
              "min_map50": 0.99, "on_low_map": "fail"})
    assert "质量门禁未通过" in str(exc.value)


def test_no_threshold_means_no_alarm(tmp_path, eval_inputs):
    result = _run(tmp_path, eval_inputs, {"iou_threshold": 0.5, "conf_threshold": 0.25})
    assert not any("门禁" in w for w in result.warnings)
    summary = (result.data or {}).get("summary") or {}
    assert summary["gate"]["checked"] is False
