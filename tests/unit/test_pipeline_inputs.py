"""回归：管线只传工作流声明过的输入；训练+存档不需要导出。"""

from __future__ import annotations

from visionagent.server.pipelines import build_plan, classify


def test_train_only_plan_has_no_classes_input():
    plan = build_plan("使用yolo26s模型对mask-demo进行训练，epoch设置为10，然后评估并保存pt到项目模型中",
                      ["mask-demo"], "yolo26s.pt")
    assert plan["ok"], plan["reason"]
    assert "autolabel.ultralytics" not in plan["steps"]
    # 没标注步骤就不该有 classes / images_dir
    assert not plan.get("classes")
    assert not plan.get("images_dir")


def test_save_without_export_appends_model_save():
    plan = build_plan("用 yolo26s 训练 mask-demo 10 个 epoch，然后存到项目模型里",
                      ["mask-demo"], "yolo26s.pt")
    assert "model.save" in plan["steps"]
    assert "export.onnx" not in plan["steps"]
    assert plan["params"]["format"] == "pt"


def test_epoch_parsing_accepts_settings_phrase():
    plan = build_plan("用 yolo26s 训练 mask-demo，epoch设置为10", ["mask-demo"], "yolo26s.pt")
    assert plan["params"]["epochs"] == 10


def test_classify_detects_save_with_filler_words():
    assert classify("训练完保存pt到项目模型中")["save"] is True
    assert classify("训练完存进项目模型库")["save"] is True
    assert classify("训练 10 个 epoch")["save"] is False


def test_save_intent_tolerates_spaces():
    """「保存 pt 到项目模型中」中间有空格，也要认出来，否则存档步骤会整个丢掉。"""
    msg = "使用 yolo26s 模型对 mask-demo 进行训练，epoch 设置为 10，然后评估并保存 pt 到项目模型中"
    assert classify(msg)["save"] is True
    plan = build_plan(msg, ["mask-demo"], "yolo26s.pt")
    assert plan["ok"], plan["reason"]
    assert "model.save" in plan["steps"], plan["steps"]
    assert plan["params"]["format"] == "pt"
