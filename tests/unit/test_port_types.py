"""端口类型是契约还是注释：两边都是具体类型时，接错必须编译不过。"""

from __future__ import annotations

import pytest
import yaml

from visionagent.kernel.errors import WorkflowValidationError
from visionagent.kernel.registry import SkillRegistry
from visionagent.workflow.compile import compile_workflow
from visionagent.workflow.spec import parse_workflow


def _compile(text: str):
    return compile_workflow(parse_workflow(yaml.safe_load(text)), SkillRegistry())


def test_concrete_mismatch_is_an_error():
    """dataset → model：两边都是具体类型，属于真接错。"""
    text = """
apiVersion: visionagent/v1
kind: Workflow
name: bad-concrete
steps:
  - id: pack
    skill: dataset.ingest
    with:
      images: "D:/any/images"
  - id: export
    skill: export.onnx
    with:
      model: "${steps.pack.outputs.dataset}"
"""
    with pytest.raises(WorkflowValidationError) as exc:
        _compile(text)
    assert "端口类型" in str(exc.value)


def test_loose_types_only_warn():
    """json → dataset：json 是万能类型，只提醒不拦。"""
    text = """
apiVersion: visionagent/v1
kind: Workflow
name: loose
steps:
  - id: scan
    skill: dataset.scan
    with:
      source: "D:/any/dir"
  - id: train
    skill: train.yolo
    with:
      dataset: "${steps.scan.outputs.summary}"
"""
    compiled = _compile(text)
    assert any("端口类型" in w for w in compiled.warnings), compiled.warnings


def test_correct_wiring_has_no_type_warning():
    text = """
apiVersion: visionagent/v1
kind: Workflow
name: good
steps:
  - id: scan
    skill: dataset.scan
    with:
      source: "D:/any/dir"
  - id: ingest
    skill: dataset.ingest
    with:
      images: "${steps.scan.outputs.images}"
  - id: train
    skill: train.yolo
    with:
      dataset: "${steps.ingest.outputs.dataset}"
"""
    compiled = _compile(text)
    assert not [w for w in compiled.warnings if "端口类型" in w], compiled.warnings


def test_dataset_can_feed_label_set_ports():
    """eval.detect 支持直接吃数据集目录（自动落到 val），不该被拦。"""
    text = """
apiVersion: visionagent/v1
kind: Workflow
name: eval-on-dataset
steps:
  - id: pack
    skill: dataset.ingest
    with:
      images: "D:/any/images"
  - id: evaluate
    skill: eval.detect
    with:
      gt: "${steps.pack.outputs.dataset}"
      model: "D:/any/best.pt"
"""
    compiled = _compile(text)
    assert not [w for w in compiled.warnings if "端口类型" in w], compiled.warnings
