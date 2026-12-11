"""两段式管线：一句话里同时要「VLM 标注」和「训练」时，两段要接成一条链。"""

from __future__ import annotations

import json
from pathlib import Path

import yaml as yaml_mod

from visionagent.server.pipelines import build_plan, classify, pipeline_name, to_workflow_yaml

MSG = ("用yolo的vlm-4b模型对mask-demo数据集进行批量标注并保存标签文件，"
       "再使用yolo26s按8：2分训练20个epoch并评估然后导出成onnx格式")


def test_classify_sees_both_stages():
    intents = classify(MSG)
    assert intents["autolabel"] is True
    assert intents["train"] is True
    assert intents["split"] is True          # 「8：2分」也算划分意图
    assert intents["export"] is True


def test_plan_chains_autolabel_before_training():
    plan = build_plan(MSG, ["mask-demo"], "yolo26s.pt")
    assert plan["ok"], plan["reason"]
    steps = plan["steps"]
    assert steps[:3] == ["autolabel.ultralytics", "label.validate", "dataset.ingest"]
    assert "dataset.split" in steps
    assert steps.index("train.yolo") > steps.index("dataset.ingest")
    assert plan["params"]["vlm_model"] == "vlm-4b"
    assert plan["params"]["val_ratio"] == 0.2
    assert plan["params"]["epochs"] == 20
    assert plan["params"]["format"] == "onnx"


def test_chain_yaml_wires_stage_outputs():
    plan = build_plan(MSG, ["mask-demo"], "yolo26s.pt")
    plan["steps"] = [*plan["steps"], "eval.detect"]
    spec = yaml_mod.safe_load(to_workflow_yaml(plan))
    by_id = {s["id"]: s for s in spec["steps"]}

    assert list(by_id) == ["autolabel", "check", "pack", "split", "train", "evaluate", "export"]
    assert by_id["pack"]["with"]["labels"] == "${steps.autolabel.outputs.labels}"
    assert by_id["split"]["with"]["dataset"] == "${steps.pack.outputs.dataset}"
    assert by_id["train"]["with"]["dataset"] == "${steps.split.outputs.dataset}"
    # 评估吃现场标出来的数据集，val 子集由 eval.detect 自己找
    assert by_id["evaluate"]["with"]["gt"] == "${steps.pack.outputs.dataset}"
    assert "when" not in by_id["evaluate"]
    assert "classes" in spec["inputs"]
    # 两段式不需要外部数据集
    assert spec["inputs"]["dataset"]["required"] is False


def test_plain_training_plan_unchanged():
    plan = build_plan("用 yolo26s 对 demo-dataset 做 8比2 划分，训练 20 个 epoch",
                      ["demo-dataset"], "yolo26s.pt")
    assert plan["steps"][0] == "dataset.split"
    assert "autolabel.ultralytics" not in plan["steps"]
    plan["steps"] = [*plan["steps"], "eval.detect"]
    spec = yaml_mod.safe_load(to_workflow_yaml(plan))
    assert spec["inputs"]["dataset"]["required"] is True


def test_chain_workflow_name_fits():
    steps = ["autolabel.ultralytics", "label.validate", "dataset.ingest",
             "dataset.split", "train.yolo", "eval.detect", "export.onnx"]
    name = pipeline_name(steps)
    assert len(name) <= 40, name
    assert name.startswith("wf-")
