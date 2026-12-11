"""同一套步骤只应该有一份工作流文件，不管存多少次、名字被改过几次。"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from visionagent.kernel.registry import SkillRegistry
from visionagent.server.workflow_persist import find_equivalent, save_generated_workflow


class _State:
    """最小可用的 state 桩：只要能给 workflows_dir 和 registry。"""

    def __init__(self, root: Path):
        self.workflows_dir = str(root)
        self.registry = SkillRegistry()


YAML = """apiVersion: visionagent/v1
kind: Workflow
name: {name}
title: 自动标注并另存
inputs:
  images:
    type: image_dir
    required: true
steps:
  - id: sample
    skill: dataset.scan
    with:
      source: "${{inputs.images}}"
    params:
      limit: 10
  - id: detect
    skill: autolabel.yolo
    with:
      images: "${{steps.sample.outputs.images}}"
"""


def test_second_save_reuses_first_file(tmp_path):
    state = _State(tmp_path)
    first = save_generated_workflow(state, YAML.format(name="autolabel"), "autolabel")
    second = save_generated_workflow(state, YAML.format(name="autolabel"), "autolabel")
    assert first["created"] is True
    assert second["created"] is False
    assert second["name"] == first["name"]
    assert len(list(tmp_path.glob("*.yaml"))) == 1


def test_reuse_finds_file_saved_under_suffixed_name(tmp_path):
    """第一次因为重名存成了 -v2，之后再存必须认出它，不能又开一个 -v3。"""
    state = _State(tmp_path)
    (tmp_path / "autolabel.yaml").write_text(
        YAML.format(name="autolabel").replace("title: 自动标注并另存", "title: 老版本"),
        encoding="utf-8",
    )
    # 内容不同 → 只能新开一个（名字被占，落到 -v2）
    created = save_generated_workflow(state, YAML.format(name="autolabel"), "autolabel")
    assert created["created"] is True
    assert created["name"].endswith("-v2")

    # 再存一次同样的内容 → 应该命中那个 -v2，而不是继续 -v3/-v4
    again = save_generated_workflow(state, YAML.format(name="autolabel"), "autolabel")
    assert again["created"] is False
    assert again["name"] == created["name"]
    assert len(list(tmp_path.glob("*.yaml"))) == 2


def test_find_equivalent_ignores_workflow_name(tmp_path):
    state = _State(tmp_path)
    save_generated_workflow(state, YAML.format(name="one"), "one")
    assert find_equivalent(state, YAML.format(name="totally-different")) == "one"


def test_different_steps_are_not_merged(tmp_path):
    state = _State(tmp_path)
    save_generated_workflow(state, YAML.format(name="a"), "a")
    other = YAML.format(name="b").replace("      limit: 10", "      limit: 20")
    result = save_generated_workflow(state, other, "b")
    assert result["created"] is True
    assert len(list(tmp_path.glob("*.yaml"))) == 2
