"""eval.detect 的叠框图：绿=真值、红=预测，供人肉眼核对。"""

from __future__ import annotations

from pathlib import Path

import pytest

from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct


@pytest.fixture()
def eval_case(tmp_path):
    """6 张图，GT 各 2 框；预测只给前 3 张，各 1 框 —— 有漏检也有框错。"""
    import numpy as np
    from PIL import Image

    ds = tmp_path / "ds"
    (ds / "images").mkdir(parents=True)
    (ds / "labels").mkdir()
    (ds / "classes.txt").write_text("ok\nng\n", encoding="utf-8")
    for i in range(6):
        arr = np.zeros((48, 48, 3), dtype=np.uint8)
        arr[0, i, :] = 180
        Image.fromarray(arr).save(ds / "images" / f"p{i}.png")
        (ds / "labels" / f"p{i}.txt").write_text(
            "0 0.3 0.3 0.2 0.2\n1 0.7 0.7 0.2 0.2\n", encoding="utf-8")
    pred = tmp_path / "pred"
    (pred / "labels").mkdir(parents=True)
    (pred / "classes.txt").write_text("ok\nng\n", encoding="utf-8")
    for i in range(3):
        (pred / "labels" / f"p{i}.txt").write_text("0 0.3 0.3 0.2 0.2 0.9\n", encoding="utf-8")
    return tmp_path, ds, pred


def _run(tmp_path, inputs, params, tag="e"):
    return run_skill_direct(
        "eval.detect", inputs=inputs, params=params,
        workdir=tmp_path, registry=SkillRegistry(),
        run_dir=tmp_path / "runs" / tag, run_id=tag, step_id="evaluate",
    )


def test_previews_are_produced(eval_case):
    tmp_path, ds, pred = eval_case
    result = _run(tmp_path, {"gt": str(ds), "pred": str(pred), "images": str(ds / "images")},
                  {"iou_threshold": 0.5, "conf_threshold": 0.25, "max_previews": 4})
    previews = [a for a in result.artifacts
                if getattr(a, "kind", "") == "image"
                and "预测对比" in str(getattr(a, "meta", {}).get("label", ""))]
    assert 0 < len(previews) <= 4, previews
    assert "预览" in result.message


def test_previews_can_be_disabled(eval_case):
    tmp_path, ds, pred = eval_case
    result = _run(tmp_path, {"gt": str(ds), "pred": str(pred), "images": str(ds / "images")},
                  {"iou_threshold": 0.5, "save_previews": False})
    previews = [a for a in result.artifacts
                if "预测对比" in str(getattr(a, "meta", {}).get("label", ""))]
    assert previews == []
    assert "预览" not in result.message
