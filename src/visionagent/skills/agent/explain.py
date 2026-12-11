"""agent.explain：解释一次运行为什么失败（规则优先，LLM 可选增强）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ...agent.explain import explain_run, render_report
from ...agent.llm import build_client
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError, VisionAgentError
from ...kernel.skill import Skill


class ExplainParams(BaseModel):
    max_events: int = Field(200, ge=10, le=5000, description="最多读取多少条事件（从尾部取）")
    provider_name: str | None = Field(None, description="LLM provider 名（默认平台 default_provider）")


def _client_for(ctx: Any, provider_name: str | None) -> tuple[Any | None, str]:
    try:
        provider_cfg = ctx.provider(provider_name)
    except VisionAgentError:
        return None, ""
    if provider_cfg.kind == "mock" and not (provider_cfg.extra or {}).get("mock_text"):
        return None, ""
    try:
        return build_client(provider_cfg, ctx.provider_key(provider_cfg)), provider_cfg.name
    except Exception:
        return None, ""


class AgentExplain(Skill):
    """读取运行产物，输出人话诊断、根因、证据与修复建议。"""

    id = "agent.explain"
    name = "运行失败解释"
    category = "agent"
    summary = "读 run.json/events.jsonl/steps/*/state.json，给出失败根因、证据与 3 条修复建议"
    description = (
        "无 LLM 时按 error_kind 规则映射（invalid_input/missing_dependency/external_service/"
        "timeout/bad_class/expression…）；有 LLM 时让它把同样的事实讲得更通顺，失败自动回退规则。"
    )
    Inputs = {
        "run_dir": PortSpec(type="dir", required=False,
                            description="要诊断的运行目录；缺省用当前运行目录"),
    }
    Outputs = {
        "explanation": PortSpec(type="json", description="诊断结果（summary/root_cause/evidence/suggestions）"),
        "report": PortSpec(type="file", description="Markdown 诊断报告"),
    }
    Params = ExplainParams
    Tags = ["agent", "explain", "debug"]
    Deterministic = False

    def run(self, ctx, inputs: dict[str, Any], params: ExplainParams) -> SkillResult:
        raw_dir = inputs.get("run_dir")
        run_dir = ctx.as_path(raw_dir) if raw_dir is not None else Path(ctx.run_dir)
        if not Path(run_dir).exists():
            raise InvalidInputError(f"运行目录不存在：{run_dir}")

        client, provider_label = _client_for(ctx, params.provider_name)
        explanation = explain_run(run_dir, client=client, max_events=params.max_events)

        out_dir = ctx.out_dir()
        report_path = out_dir / "explanation.md"
        report_path.write_text(render_report(run_dir, explanation), encoding="utf-8")
        report_artifact = ctx.save_artifact(report_path, kind="report", meta={"run_dir": str(run_dir)})
        json_artifact = ctx.save_json("explanation.json", explanation, kind="json")

        message = f"诊断 {Path(run_dir).name}：{explanation.get('summary', '')}"
        if provider_label:
            message += f"（LLM 增强：{provider_label}）"
        ctx.info(message)

        return SkillResult(
            outputs={"explanation": explanation, "report": report_artifact},
            metrics={
                "failed_steps": float(len(explanation.get("failed_steps") or [])),
                "evidence": float(len(explanation.get("evidence") or [])),
                "suggestions": float(len(explanation.get("suggestions") or [])),
            },
            artifacts=[report_artifact, json_artifact],
            message=message,
        )


SKILLS = [AgentExplain]
