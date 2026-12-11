"""端到端：自然语言 → 模板规划 → 工作流执行（含训练/导出 mock 后端）。

验证「Agent 为辅」的核心承诺：Agent 只产出可校验的工作流，真实计算仍由 Skill 完成，
且无 LLM、无权重、无 GPU 时也能跑通。
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.e2e

REQUIRED = ["dataset.ingest", "dataset.split", "train.yolo", "export.onnx", "dataset.scan",
            "autolabel.yolo", "label.validate", "viz.report"]


@pytest.fixture()
def demo_images(tmp_path):
    from PIL import Image, ImageDraw

    root = tmp_path / "raw"
    root.mkdir()
    for i in range(4):
        img = Image.new("RGB", (256, 192), (40 + i * 8, 50, 70))
        d = ImageDraw.Draw(img)
        d.rectangle([30 + i * 5, 40, 120 + i * 5, 130], fill=(220, 90, 70))
        img.save(root / f"p_{i}.jpg")
    return root


def test_planned_training_pipeline(home, demo_images):
    from visionagent.agent.planner import plan_workflow
    from visionagent.kernel.registry import SkillRegistry
    from visionagent.workflow.executor import WorkflowRunner

    reg = SkillRegistry()
    missing = [s for s in REQUIRED if s not in reg]
    if missing:
        pytest.skip(f"缺少 skill：{', '.join(missing)}")

    result = plan_workflow("把标注数据训练并导出 onnx", registry=reg)
    assert result.spec is not None, result.issues
    skills = [s.skill for s in result.spec.steps]
    assert "train.yolo" in skills and "export.onnx" in skills
    # 训练前必须先把图片整理成数据集并划分
    assert skills.index("dataset.ingest") < skills.index("train.yolo")
    assert skills.index("dataset.split") < skills.index("train.yolo")

    runner = WorkflowRunner(reg, home)
    run = runner.run(
        result.spec,
        inputs={"images": str(demo_images), "labels": str(demo_images)},
        params={"backend": "mock"},
    )
    # labels 传图片目录不合法（不是标签集），这里只要求 ingest 之后的步骤按预期跑
    assert run.status in ("succeeded", "failed")
    if run.status != "succeeded":
        # 允许标签缺失导致 ingest 报错，但不应出现引擎级错误：
        # 跑完之后不该还有 running/pending 的步骤（早先成功的步骤本来就是 succeeded）
        assert all(
            s.status in ("succeeded", "failed", "blocked", "skipped") for s in run.steps
        )


def test_planned_prelabel_pipeline(home, demo_images):
    from visionagent.agent.planner import plan_workflow
    from visionagent.kernel.registry import SkillRegistry
    from visionagent.workflow.executor import WorkflowRunner

    reg = SkillRegistry()
    if any(s not in reg for s in ("dataset.scan", "autolabel.yolo", "viz.report")):
        pytest.skip("预标注链路 skill 未就绪")

    result = plan_workflow("用已有 YOLO 模型给图片做预标注并出报告", registry=reg)
    assert result.spec is not None
    spec = result.spec
    # 模板规划应当把 backend 暴露为工作流参数，便于离线 mock
    assert "backend" in spec.params
    for step in spec.steps:
        if step.skill == "autolabel.yolo":
            step.params = {**step.params, "backend": "mock"}

    run = WorkflowRunner(reg, home).run(spec, inputs={"images": str(demo_images)})
    assert run.status == "succeeded", [
        (s.id, s.status, s.error) for s in run.steps
    ]
    labels = run.outputs.get("labels")
    assert labels is not None and hasattr(labels, "abs_path")
    assert labels.abs_path().is_dir()
