"""训练管线：一句话 → 划分/训练/导出/存档，别再被当成自动标注。"""

from __future__ import annotations

import pytest

from visionagent.server.pipelines import (
    build_plan,
    parse_batch,
    parse_epochs,
    parse_format,
    parse_imgsz,
    parse_ratio,
    to_workflow_yaml,
)

# 用户实际发的那句话
USER_MSG = ("使用yolov26s对demo-dataset进行8比2划分训练集和验证集，"
            "输入尺寸640训练一个epoch，然后把模型导出成onnx并保存到项目模型当中")


# --------------------------------------------------------------------------- #
# 参数解析
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text,expect", [
    ("8比2", 0.2),
    ("8:2", 0.2),
    ("9：1", 0.1),
    ("7/3", 0.3),
    ("验证集 20%", 0.2),
    ("val_ratio=0.15", 0.15),
    ("三成做验证", 0.3),
])
def test_parse_ratio(text, expect):
    assert parse_ratio(text) == expect


def test_parse_ratio_rejects_nonsense():
    assert parse_ratio("随便分一下") is None
    assert parse_ratio("99比1") is None, "分母过大不是比例写法"


@pytest.mark.parametrize("text,expect", [
    ("输入尺寸640", 640),
    ("imgsz 320", 320),
    ("尺寸改成512", 512),
    ("640x640", 640),
])
def test_parse_imgsz(text, expect):
    assert parse_imgsz(text) == expect


@pytest.mark.parametrize("text,expect", [
    ("训练一个epoch", 1),
    ("跑 3 个 epoch", 3),
    ("训练两轮", 2),
    ("epochs=50", 50),
    ("轮次 10", 10),
])
def test_parse_epochs(text, expect):
    assert parse_epochs(text) == expect


def test_parse_batch_and_format():
    assert parse_batch("batch 16") == 16
    assert parse_format("导出成 onnx") == "onnx"
    assert parse_format("转成 torchscript") == "torchscript"
    assert parse_format("就导出吧") is None


# --------------------------------------------------------------------------- #
# 计划编排
# --------------------------------------------------------------------------- #
def test_user_sentence_becomes_four_steps():
    plan = build_plan(USER_MSG, ["demo-dataset"], "yolo26s.pt")
    assert plan["ok"]
    assert plan["dataset"] == "demo-dataset"
    assert plan["steps"] == ["dataset.split", "train.yolo", "export.onnx", "model.save"]
    assert plan["params"]["val_ratio"] == 0.2
    assert plan["params"]["epochs"] == 1
    assert plan["params"]["imgsz"] == 640
    assert plan["params"]["format"] == "onnx"


def test_pure_autolabel_is_not_a_pipeline():
    """「用某权重跑一遍并另存」还是自动标注，不该被训练管线抢走。"""
    plan = build_plan("用 yolo26s 跑一遍 demo-dataset，另存为 demo-dataset-autolab",
                      ["demo-dataset"], "yolo26s.pt")
    assert not plan["ok"]


def test_train_without_ratio_skips_split():
    plan = build_plan("用 yolo26s 在 demo-dataset 上训练 2 个 epoch", ["demo-dataset"], "yolo26s.pt")
    assert plan["ok"]
    assert "dataset.split" not in plan["steps"]
    assert plan["steps"][0] == "train.yolo"


def test_missing_ratio_is_reported_not_guessed():
    plan = build_plan("用 yolo26s 对 demo-dataset 做划分然后训练一个 epoch",
                      ["demo-dataset"], "yolo26s.pt")
    assert not plan["ok"]
    assert "比例" in plan["reason"]


def test_dataset_name_matches_longest():
    plan = build_plan("用 yolo26s 训练 demo-dataset-v3 一个 epoch",
                      ["demo-dataset", "demo-dataset-v3"], "yolo26s.pt")
    assert plan["dataset"] == "demo-dataset-v3"


def test_export_only_needs_no_model_token():
    plan = build_plan("把 demo-dataset 的模型导出成 onnx 并保存到项目模型",
                      ["demo-dataset"], "yolo26s.pt")
    assert plan["ok"]
    assert plan["steps"] == ["export.onnx", "model.save"]


# --------------------------------------------------------------------------- #
# YAML
# --------------------------------------------------------------------------- #
def test_yaml_has_expected_steps_and_wiring():
    plan = build_plan(USER_MSG, ["demo-dataset"], "D:/models/yolo26s.pt")
    yaml_text = to_workflow_yaml(plan, name="agent-train-demo-dataset")

    assert "skill: dataset.split" in yaml_text
    assert "skill: train.yolo" in yaml_text
    assert "skill: export.onnx" in yaml_text
    assert "skill: model.save" in yaml_text
    # 依赖链要接上：训练吃划分结果、导出吃训练产物、存档吃导出产物
    assert "${steps.split.outputs.dataset}" in yaml_text
    assert "${steps.train.outputs.model}" in yaml_text
    assert "${steps.export.outputs.model}" in yaml_text
    assert "val_ratio: 0.2" in yaml_text
    assert "epochs: 1" in yaml_text
    assert "imgsz: 640" in yaml_text


def test_yaml_is_valid_workflow_spec(tmp_path):
    """生成的 YAML 必须能被工作流解析器接受。"""
    import yaml as _yaml

    plan = build_plan(USER_MSG, ["demo-dataset"], "yolo26s.pt")
    yaml_text = to_workflow_yaml(plan, name="agent-train-check")
    from visionagent.workflow.spec import parse_workflow

    spec = parse_workflow(_yaml.safe_load(yaml_text))
    assert spec.name == "agent-train-check"
    assert [s.id for s in spec.steps] == ["split", "train", "export", "save"]
