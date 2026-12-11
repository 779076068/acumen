"""log.event —— 结构化审计事件（可编排的"日志节点"）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ...kernel.contracts import Artifact, PortSpec, SkillResult, utcnow
from ...kernel.skill import Skill


def _jsonable(value: Any, depth: int = 0) -> Any:
    """把任意值收敛成可 JSON 序列化的结构（防止 Artifact/Path 混进事件流）。"""
    if depth > 6:
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Artifact):
        return value.model_dump()
    if isinstance(value, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v, depth + 1) for v in value]
    return str(value)


class LogEventParams(BaseModel):
    message: str = Field(..., min_length=1, description="事件内容")
    level: Literal["info", "warning", "error"] = Field("info", description="级别：info|warning|error")
    fields: dict[str, Any] | None = Field(None, description="附加结构化字段（会展开进事件）")
    tags: list[str] | None = Field(None, description="标签，便于检索")


class LogEvent(Skill):
    """发出一条 ``audit`` 结构化事件，并落盘为 event.json。

    事件同时进入 events.jsonl（UI 时间线/SSE）与产物，因此"日志"本身可审计、
    可被下游步骤引用。
    """

    id = "log.event"
    name = "结构化审计事件"
    category = "log"
    summary = "写入一条带级别/标签/自定义字段的 audit 事件，并返回事件对象"
    Inputs = {}
    Outputs = {"event": PortSpec(type="json", description="事件对象（ts/run_id/step_id/...）")}
    Params = LogEventParams
    Tags = ["log", "audit", "event"]
    TimeoutS = 60

    def run(self, ctx, inputs: dict[str, Any], params: LogEventParams) -> SkillResult:
        ts = utcnow()
        fields = _jsonable(params.fields or {})
        tags = [str(t) for t in (params.tags or [])]
        event = {
            "type": "audit",
            "ts": ts,
            "run_id": ctx.run_id,
            "step_id": ctx.step_id,
            "level": params.level,
            "message": params.message,
            "tags": tags,
            "fields": fields,
        }
        # ts 显式传入，保证 events.jsonl 里的事件与返回对象时间一致
        ctx.emit(
            "audit",
            ts=ts,
            level=params.level,
            message=params.message,
            tags=tags,
            fields=fields,
        )
        art = ctx.save_json("event.json", event)
        return SkillResult(
            outputs={"event": event},
            metrics={"fields": float(len(fields)), "tags": float(len(tags))},
            artifacts=[art],
            message=f"[{params.level}] {params.message}",
        )


SKILLS = [LogEvent]
