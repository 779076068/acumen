"""「随机抽取 N 张」要真的只抽 N 张，而且不是永远取前 N 张。"""

from __future__ import annotations

from pathlib import Path

import pytest

from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct
from visionagent.server.tasks import build_ultralytics_workflow_yaml, parse_sample_size


def _images(root: Path, n: int = 30) -> Path:
    import numpy as np
    from PIL import Image

    root.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        arr = np.zeros((8, 8, 3), dtype=np.uint8)
        arr[0, i % 8, :] = 100 + i
        Image.fromarray(arr).save(root / f"img{i:03d}.png")
    return root


def _scan(tmp_path, source: Path, **params):
    return run_skill_direct(
        "dataset.scan", inputs={"source": str(source.resolve())}, params=params,
        workdir=tmp_path, registry=SkillRegistry(),
        run_dir=tmp_path / "runs" / "s", run_id="s", step_id="sample",
    )


# -- 解析 -------------------------------------------------------------------- #
@pytest.mark.parametrize("text,expected", [
    ("从mask数据集中随机抽取40张图片", 40),
    ("随机抽 40 张", 40),
    ("挑 25 张图标注", 25),
    ("抽40张", 40),
    ("训练 20 个 epoch", 0),          # 不能把轮次当成抽样
    ("用 vlm-4b 标注 mask", 0),
])
def test_parse_sample_size(text, expected):
    assert parse_sample_size(text) == expected


# -- 抽样 -------------------------------------------------------------------- #
def test_scan_samples_random_subset(tmp_path):
    src = _images(tmp_path / "imgs", 30)
    result = _scan(tmp_path, src, recursive=True, dedupe=True,
                   limit=10, shuffle=True, seed=42)
    assert result.outputs["summary"]["count"] == 10

    names = {Path(item["path"]).name if isinstance(item, dict) else str(item)
             for item in result.outputs["images"]}
    first_ten = {f"img{i:03d}.png" for i in range(10)}
    assert names != first_ten, "随机抽样不该等于目录里的前 10 张"


def test_scan_sampling_is_reproducible(tmp_path):
    src = _images(tmp_path / "imgs", 30)
    a = _scan(tmp_path, src, limit=8, shuffle=True, seed=7)
    b = _scan(tmp_path, src, limit=8, shuffle=True, seed=7)
    pick = lambda r: [Path(i["path"]).name for i in r.outputs["images"]]  # noqa: E731
    assert pick(a) == pick(b), "同一种子必须抽出同一批图"


def test_scan_without_shuffle_keeps_prefix(tmp_path):
    src = _images(tmp_path / "imgs", 30)
    result = _scan(tmp_path, src, limit=5, shuffle=False)
    names = [Path(i["path"]).name for i in result.outputs["images"]]
    assert names == [f"img{i:03d}.png" for i in range(5)]


# -- 工作流接线 -------------------------------------------------------------- #
def test_task_workflow_has_sample_step():
    import yaml as yaml_mod

    spec = yaml_mod.safe_load(build_ultralytics_workflow_yaml())
    steps = {s["id"]: s for s in spec["steps"]}
    assert "sample" in steps
    assert steps["sample"]["skill"] == "dataset.scan"
    assert steps["sample"]["params"]["limit"] == "${params.sample_size}"
    assert steps["sample"]["params"]["shuffle"] is True
    # 标注必须吃抽样结果，而不是整个目录
    assert steps["detect"]["with"]["images"] == "${steps.sample.outputs.images}"
    assert spec["params"]["sample_size"] == 0
