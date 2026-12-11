"""agent.review：标注结果审阅（规则引擎 + 可选 VLM 抽样）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ...agent.llm import build_client
from ...agent.reviewer import review_labels
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError, VisionAgentError
from ...kernel.skill import Skill


class ReviewParams(BaseModel):
    conf_low: float = Field(0.35, ge=0.0, le=1.0, description="低置信度阈值（低于此值记为可疑框）")
    tiny_area: float = Field(0.0005, gt=0.0, description="极小框面积阈值（归一化面积）")
    sample_vlm: int = Field(0, ge=0, le=50, description="抽样交给 VLM 复核的图片数（0 表示关闭）")
    max_issues: int = Field(200, ge=1, le=5000, description="问题条数上限")
    provider_name: str | None = Field(None, description="VLM provider 名（默认平台 default_provider）")


def _load_store(ctx: Any, value: Any):
    """load labels：支持 LabelStore / Artifact / 路径 / dict。"""
    if value is None:
        raise InvalidInputError("agent.review 需要 labels 输入（label_set）")
    if hasattr(value, "images") and hasattr(value, "class_map"):
        return value  # 已是 LabelStore（单测/直接调用）
    path = ctx.as_path(value)
    if not Path(path).exists():
        raise InvalidInputError(f"标签路径不存在：{path}")
    from ...shared.labels import load_labels

    try:
        return load_labels(path)
    except Exception as exc:
        raise InvalidInputError(f"读取标签失败（{path}）：{exc}") from exc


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


class AgentReview(Skill):
    """对标签集做规则体检，可选让 VLM 抽样找漏标/错标。"""

    id = "agent.review"
    name = "标注结果审阅"
    category = "agent"
    summary = "规则审阅标签集（低置信度/极小框/类别失衡/空图/重复/越界），可选 VLM 抽样复核"
    description = (
        "规则部分离线必跑、结论确定；sample_vlm>0 且配置了 VLM 时额外抽样（框最多与最少各半）"
        "让模型判断漏标/错标，VLM 失败只记 warning，不影响规则结论。"
    )
    Inputs = {
        "labels": PortSpec(type="label_set", required=True, description="待审阅的标签目录/标签集"),
        "images": PortSpec(type="image_set", required=False,
                           description="图片来源（目录/清单/路径列表），用于比对有图无标签/有标签无图，并供 VLM 抽样"),
    }
    Outputs = {
        "issues": PortSpec(type="json", description="问题清单（severity/code/image/message/evidence）"),
        "summary": PortSpec(type="json", description="统计摘要（图数、框数、低置信度比例、类别分布等）"),
        "suggestions": PortSpec(type="json", description="修复建议列表"),
    }
    Params = ReviewParams
    Tags = ["agent", "review", "label", "quality"]
    Deterministic = False

    def run(self, ctx, inputs: dict[str, Any], params: ReviewParams) -> SkillResult:
        store = _load_store(ctx, inputs.get("labels"))
        images_dir = None
        if inputs.get("images") is not None:
            from ...shared.images import resolve_images

            files = resolve_images(inputs.get("images"))
            images_dir = files[0].parent if files else None

        client, provider_label = _client_for(ctx, params.provider_name)
        if params.sample_vlm > 0 and client is None:
            ctx.warn("未配置可用 VLM，agent.review 仅执行规则审阅")

        result = review_labels(
            store,
            images_dir=images_dir,
            client=client,
            sample_vlm=params.sample_vlm,
            conf_low=params.conf_low,
            tiny_area=params.tiny_area,
            max_issues=params.max_issues,
        )

        data = result.to_dict()
        issues_art = ctx.save_json("review-issues.json", data["issues"], kind="json")
        summary_art = ctx.save_json(
            "review-summary.json",
            {
                "summary": data["summary"],
                "by_severity": data["by_severity"],
                "suggestions": data["suggestions"],
                "sample_count": data["sample_count"],
                "provider_used": data["provider_used"],
            },
            kind="json",
        )

        message = (
            f"审阅 {data['summary'].get('images', 0)} 张图 / {data['summary'].get('boxes', 0)} 个框："
            f"发现 {len(data['issues'])} 条问题"
            f"（error {data['by_severity'].get('error', 0)}，"
            f"warning {data['by_severity'].get('warning', 0)}，"
            f"info {data['by_severity'].get('info', 0)}）"
        )
        if params.sample_vlm:
            message += f"；VLM 抽样 {data['sample_count']} 张"
            if provider_label:
                message += f"（{provider_label}）"
        ctx.info(message)

        return SkillResult(
            outputs={
                "issues": data["issues"],
                "summary": data["summary"],
                "suggestions": data["suggestions"],
            },
            metrics={
                "images": float(data["summary"].get("images", 0)),
                "boxes": float(data["summary"].get("boxes", 0)),
                "issues": float(len(data["issues"])),
                "errors": float(data["by_severity"].get("error", 0)),
            },
            artifacts=[issues_art, summary_art],
            message=message,
        )


SKILLS = [AgentReview]
