"""agent.plan：自然语言 → 可校验的工作流草案（无 LLM 时模板降级）。

这是平台的「Agent 入口」：它不直接碰数据，只产出一个可以被人审阅、可以被引擎执行的
工作流文件——满足 ARCHITECTURE 第 5 节"Agent 不直接改文件/执行命令"的约束。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ...agent.llm import build_client
from ...agent.planner import default_registry, plan_workflow, save_plan
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import VisionAgentError
from ...kernel.skill import Skill


class PlanParams(BaseModel):
    provider_name: str | None = Field(
        None, description="LLM provider 名（默认用平台 default_provider；离线时自动降级）"
    )
    max_attempts: int = Field(3, ge=1, le=5, description="生成-校验-回灌的最大轮数")


def _client_for(ctx: Any, provider_name: str | None) -> tuple[Any | None, str, str]:
    """按平台配置构造 LLM 客户端；不可用时返回 (None, 标签, 说明)。"""
    try:
        provider_cfg = ctx.provider(provider_name)
    except VisionAgentError as exc:
        return None, "unavailable", f"provider 配置不可用：{exc}"
    if provider_cfg.kind == "mock" and not (provider_cfg.extra or {}).get("mock_text"):
        return None, provider_cfg.name, "未配置真实 LLM provider（默认 mock 无脚本化输出）"
    try:
        return build_client(provider_cfg, ctx.provider_key(provider_cfg)), provider_cfg.name, ""
    except Exception as exc:  # 无密钥 / 离线 / 依赖缺失
        return None, provider_cfg.name, f"provider `{provider_cfg.name}` 不可用：{exc}"


class AgentPlan(Skill):
    """把一句自然语言需求翻译成 visionagent/v1 工作流 YAML。"""

    id = "agent.plan"
    name = "自然语言生成工作流"
    category = "agent"
    summary = "把自然语言需求翻译成可校验的工作流 YAML；无 LLM 或校验失败时降级为模板规划"
    description = (
        "读取 skill 目录与工作流 DSL，让 LLM 生成 YAML，再经 parse_workflow + compile_workflow 校验；"
        "校验失败把问题清单回灌重试（最多 max_attempts 轮）。全部失败时按关键词模板拼一个"
        "只引用已注册 skill 的线性工作流，并在 message 里显式说明降级。"
    )
    Inputs = {
        "text": PortSpec(type="text", required=True, description="自然语言描述的目标流程"),
    }
    Outputs = {
        "workflow": PortSpec(type="file", description="生成的 YAML 工作流文件（可直接 va run）"),
        "spec": PortSpec(type="json", description="解析后的 WorkflowSpec（dict）"),
        "issues": PortSpec(type="json", description="规划过程中的问题清单（空表示一次通过）"),
        "used_fallback": PortSpec(type="bool", description="是否走了模板降级"),
    }
    Params = PlanParams
    Tags = ["agent", "plan", "llm", "workflow"]
    Deterministic = False

    def run(self, ctx, inputs: dict[str, Any], params: PlanParams) -> SkillResult:
        text = str(inputs.get("text") or "").strip()
        registry = getattr(ctx, "registry", None)
        reg_note = ""
        if registry is None:
            # 全局注册表可能因某个 skill 包导入失败而不可用：退化为最小集合，不中断规划
            registry, reg_note = default_registry()
            if reg_note:
                ctx.warn(reg_note)
        client, _provider_label, note = _client_for(ctx, params.provider_name)

        result = plan_workflow(
            text,
            registry=registry,
            config=ctx.config,
            client=client,
            provider_name=params.provider_name,
            max_attempts=params.max_attempts,
        )

        artifacts = []
        workflow_artifact = None
        if result.spec is not None:
            path = ctx.out_dir() / "plan.yaml"
            save_plan(result, path)
            workflow_artifact = ctx.save_artifact(
                path,
                kind="workflow",
                meta={
                    "provider": result.provider,
                    "attempts": result.attempts,
                    "used_fallback": result.used_fallback,
                    "steps": [step.skill for step in result.spec.steps],
                },
            )
            artifacts.append(workflow_artifact)
            spec_dict: dict[str, Any] | None = result.spec.model_dump(
                mode="json", by_alias=True, exclude_none=True
            )
        else:
            spec_dict = None

        issues_artifact = ctx.save_json(
            "plan-issues.json",
            {"provider": result.provider, "attempts": result.attempts,
             "used_fallback": result.used_fallback, "issues": result.issues},
            kind="json",
        )
        artifacts.append(issues_artifact)

        if result.spec is None:
            message = "规划失败：无可用 LLM，模板降级也未匹配到已注册 skill，未生成工作流"
            warnings = ["请先注册所需 skill，或配置真实 LLM provider 后重试"]
        elif result.used_fallback:
            message = (
                f"已降级为模板规划：生成 {len(result.spec.steps)} 步线性工作流"
                f"（{' → '.join(s.skill for s in result.spec.steps)}）"
            )
            if note:
                message += f"；{note}"
        else:
            message = (
                f"已生成工作流 `{result.spec.name}`：{len(result.spec.steps)} 步，"
                f"{result.attempts} 轮通过校验（provider={result.provider}）"
            )

        ctx.info(message)
        warnings = [note] if note and result.used_fallback and result.spec is not None else []
        if reg_note:
            warnings.append(reg_note)
        return SkillResult(
            outputs={
                "workflow": workflow_artifact,
                "spec": spec_dict,
                "issues": list(result.issues),
                "used_fallback": bool(result.used_fallback),
            },
            metrics={
                "attempts": float(result.attempts),
                "issues": float(len(result.issues)),
                "steps": float(len(result.spec.steps)) if result.spec else 0.0,
            },
            artifacts=artifacts,
            message=message,
            warnings=warnings,
        )


SKILLS = [AgentPlan]
