"""planner / tools 离线测试：mock provider、校验重试、模板降级、目录预算。

全部离线：不联网、不依赖 dataset.* / autolabel.* 等并行开发的子模块。
"""

from __future__ import annotations

import yaml

import pytest

from visionagent.agent.llm import LLMClient, LLMResponse
from visionagent.agent.planner import (
    PlanResult,
    plan_workflow,
    save_plan,
    template_plan,
)
from visionagent.agent.tools import (
    catalog_for_prompt,
    skill_tools,
    workflow_schema_text,
)
from visionagent.kernel.contracts import LLMProviderConfig, PlatformConfig, PortSpec
from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.skill import Skill
from visionagent.workflow.compile import compile_workflow

VALID_YAML = """apiVersion: visionagent/v1
kind: Workflow
name: echo-demo
title: 回显演示
inputs:
  value: {type: text, required: false, default: hi}
steps:
  - id: hello
    skill: core.echo
    with:
      value: "${inputs.value}"
outputs:
  value: "${steps.hello.outputs.value}"
"""

# 缺 steps：能过 YAML，但过不了 WorkflowSpec
MISSING_STEPS_YAML = """apiVersion: visionagent/v1
kind: Workflow
name: broken
inputs: {}
outputs: {}
"""


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _make_skill(skill_id: str, category: str, *, summary: str = "测试用 skill",
                inputs: dict[str, PortSpec] | None = None,
                outputs: dict[str, PortSpec] | None = None) -> type[Skill]:
    namespace, action = skill_id.split(".", 1)

    def _run(self, ctx, inputs, params):  # pragma: no cover - 模板规划不执行
        raise NotImplementedError

    return type(
        f"Fake_{namespace}_{action}",
        (Skill,),
        {
            "id": skill_id,
            "name": f"测试 {skill_id}",
            "category": category,
            "summary": summary,
            "Inputs": inputs or {"images": PortSpec(type="image_dir", required=True)},
            "Outputs": outputs or {"labels": PortSpec(type="label_set")},
            "run": _run,
        },
    )


def _yolo_skill() -> type[Skill]:
    return _make_skill(
        "autolabel.yolo",
        "autolabel",
        summary="用已有 YOLO 权重批量预标注",
        inputs={
            "images": PortSpec(type="image_dir", required=True),
            "model": PortSpec(type="model", required=False, default="yolo11n.pt"),
        },
        outputs={
            "labels": PortSpec(type="label_set"),
            "preview": PortSpec(type="image_dir"),
            "summary": PortSpec(type="json"),
        },
    )


@pytest.fixture()
def core_registry() -> SkillRegistry:
    return SkillRegistry(packages=["visionagent.skills.core"])


@pytest.fixture()
def agent_registry() -> SkillRegistry:
    return SkillRegistry(packages=["visionagent.skills.core", "visionagent.skills.agent"])


class _SequencedClient:
    """按调用次数返回不同文本的 fake client（离线）。"""

    available = True

    def __init__(self, texts: list[str]):
        self.texts = list(texts)
        self.calls = 0

    def chat(self, prompt: str, system: str | None = None) -> LLMResponse:
        text = self.texts[min(self.calls, len(self.texts) - 1)]
        self.calls += 1
        return LLMResponse(text=text, model="fake")


def test_catalog_for_prompt_budget(core_registry):
    text = catalog_for_prompt(core_registry)
    assert text
    assert len(text) <= 6000
    assert "core.echo" in text
    assert "core.save_text" in text
    # 端口/默认值信息也在里面
    assert "in:" in text and "params:" in text


def test_catalog_truncates_many_skills():
    registry = SkillRegistry(autoload=False)
    for i in range(120):
        registry.register(_make_skill(f"misc.s{i:03d}", "misc", summary="很长的说明" * 8))
    text = catalog_for_prompt(registry, max_chars=1200)
    assert len(text) <= 1200
    assert "截断" in text


def test_workflow_schema_text_is_compact():
    text = workflow_schema_text()
    assert len(text) <= 1500
    assert "apiVersion" in text and "foreach" in text and "outputs" in text


def test_skill_tools_reuse_manifest(core_registry):
    tools = skill_tools(core_registry)
    assert tools
    names = {t["function"]["name"] for t in tools}
    assert "core__echo" in names
    assert all(t["type"] == "function" for t in tools)


# --------------------------------------------------------------------------- #
# planner：LLM 主路径
# --------------------------------------------------------------------------- #
def test_plan_with_mock_provider(core_registry):
    client = LLMClient(
        LLMProviderConfig(name="mock", kind="mock", model="mock", extra={"mock_text": VALID_YAML})
    )
    result = plan_workflow("把输入原样回显一遍", registry=core_registry, client=client)
    assert isinstance(result, PlanResult)
    assert result.spec is not None
    assert result.issues == []
    assert result.used_fallback is False
    assert result.attempts == 1
    assert "mock" in result.provider
    assert len(result.raw) == 1
    assert result.raw[0]
    # 元信息落到 meta，YAML 可再次解析
    assert result.spec.meta["planner"]["used_fallback"] is False
    assert result.spec.meta["planner"]["attempts"] == 1
    reloaded = yaml.safe_load(result.yaml_text)
    assert reloaded["name"] == "echo-demo"
    assert reloaded["steps"][0]["skill"] == "core.echo"


def test_plan_retries_after_invalid_yaml(core_registry):
    client = _SequencedClient([MISSING_STEPS_YAML, VALID_YAML])
    result = plan_workflow("回显文本", registry=core_registry, client=client, max_attempts=3)
    assert result.spec is not None
    assert result.attempts >= 2
    assert len(result.raw) == 2
    assert result.used_fallback is False
    assert result.issues == []


def test_plan_all_invalid_falls_back_to_none(core_registry):
    client = _SequencedClient(["抱歉，我无法完成该任务。"])
    result = plan_workflow(
        "用已有 YOLO 模型给图片打预标注",
        registry=core_registry,
        client=client,
        max_attempts=2,
    )
    assert result.spec is None
    assert result.used_fallback is True
    assert result.issues
    assert result.attempts == 2
    assert len(result.raw) == 2
    assert any("模板" in issue for issue in result.issues)


def test_plan_without_llm_uses_template(core_registry):
    core_registry.register(_yolo_skill())
    cfg = PlatformConfig(default_provider="mock")  # mock 无 mock_text → 视为不可用
    result = plan_workflow(
        "用已有 YOLO 模型给图片打预标注", registry=core_registry, config=cfg
    )
    assert result.used_fallback is True
    assert result.spec is not None
    assert result.attempts == 0
    assert [s.skill for s in result.spec.steps] == ["autolabel.yolo"]
    assert result.spec.meta["planner"]["used_fallback"] is True
    compile_workflow(result.spec, core_registry)


# --------------------------------------------------------------------------- #
# planner：模板降级
# --------------------------------------------------------------------------- #
def test_template_plan_uses_only_registered_skills(core_registry):
    core_registry.register(_yolo_skill())
    spec = template_plan("用已有 YOLO 模型给图片打预标注", core_registry)
    assert spec is not None
    assert spec.steps
    assert all(step.skill in core_registry.ids() for step in spec.steps)
    assert [step.skill for step in spec.steps] == ["autolabel.yolo"]
    assert spec.steps[0].with_["images"] == "${inputs.images}"
    assert spec.steps[0].with_["model"] == "${inputs.model}"
    compile_workflow(spec, core_registry)  # 不抛异常
    assert spec.outputs["labels"] == "${steps.yolo.outputs.labels}"


def test_template_plan_ignores_unregistered_keywords(core_registry):
    assert template_plan("训练一个检测模型并导出 ONNX", core_registry) is None
    assert template_plan("完全无关的一句话", core_registry) is None
    assert template_plan("", core_registry) is None


def test_template_plan_multi_skill_order(core_registry):
    core_registry.register(_yolo_skill())
    core_registry.register(
        _make_skill(
            "label.validate",
            "label",
            summary="标签合法性校验",
            inputs={"labels": PortSpec(type="label_set", required=True)},
            outputs={"issues": PortSpec(type="json")},
        )
    )
    spec = template_plan("给图片打预标注，然后做体检报告", core_registry)
    assert spec is not None
    assert [s.skill for s in spec.steps] == ["autolabel.yolo", "label.validate"]
    # 后一步的 labels 来自前一步产出
    assert spec.steps[1].with_["labels"] == "${steps.yolo.outputs.labels}"
    compile_workflow(spec, core_registry)


def test_save_plan_writes_comment_header(core_registry, tmp_path):
    client = LLMClient(
        LLMProviderConfig(name="mock", kind="mock", model="mock", extra={"mock_text": VALID_YAML})
    )
    result = plan_workflow("回显文本", registry=core_registry, client=client)
    path = save_plan(result, tmp_path / "plan.yaml")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Acumen 工作流草案")
    assert "provider: mock" in text
    assert "used_fallback: false" in text
    # 注释不影响解析
    data = yaml.safe_load(text)
    assert data["name"] == "echo-demo"


def test_plan_rejects_empty_text(core_registry):
    from visionagent.kernel.errors import InvalidInputError

    with pytest.raises(InvalidInputError):
        plan_workflow("   ", registry=core_registry)
