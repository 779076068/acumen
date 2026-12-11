"""工作流 DSL 模型与加载。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..kernel.contracts import PortSpec, STEP_ID_RE
from ..kernel.errors import WorkflowValidationError

_CAMEL = {
    "apiVersion": "api_version",
    "timeoutS": "timeout_s",
    "continueOnError": "continue_on_error",
    "maxAttempts": "max_attempts",
    "delayS": "delay_s",
    "maxWorkers": "max_workers",
    "failFast": "fail_fast",
    "runId": "run_id",
}


def _normalize(data: Any) -> Any:
    if isinstance(data, dict):
        out = {}
        for k, v in data.items():
            key = _CAMEL.get(k, k)
            out[key] = _normalize(v)
        return out
    if isinstance(data, list):
        return [_normalize(v) for v in data]
    return data


class ForeachSpec(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    items: str
    as_: str = Field("item", alias="as")
    concurrency: int = 1
    collect: Literal["list", "dict"] = "list"
    key: str | None = None

    @field_validator("concurrency")
    @classmethod
    def _check_conc(cls, v: int) -> int:
        if v < 1 or v > 64:
            raise ValueError("concurrency 必须在 1..64")
        return v


class RetrySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_attempts: int = 1
    delay_s: float = 1.0
    backoff: float = 2.0
    jitter: float = 0.0

    @field_validator("max_attempts")
    @classmethod
    def _check_attempts(cls, v: int) -> int:
        if v < 1 or v > 10:
            raise ValueError("max_attempts 必须在 1..10")
        return v


class ExecutionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["sequential", "parallel"] = "sequential"
    max_workers: int | None = None
    fail_fast: bool = True


class StepSpec(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    id: str
    skill: str
    name: str = ""
    with_: dict[str, Any] = Field(default_factory=dict, alias="with")
    params: dict[str, Any] = Field(default_factory=dict)
    needs: list[str] = Field(default_factory=list)
    when: str | None = None
    foreach: ForeachSpec | None = None
    retry: RetrySpec | None = None
    timeout_s: int | None = None
    continue_on_error: bool = False
    notes: str = ""

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        if not STEP_ID_RE.match(v):
            raise ValueError(f"非法 step id {v!r}（小写字母/数字/下划线，且以字母开头）")
        return v

    @field_validator("skill")
    @classmethod
    def _check_skill(cls, v: str) -> str:
        if not re.match(r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$", v):
            raise ValueError(f"非法 skill id {v!r}")
        return v


class WorkflowSpec(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    api_version: str = "visionagent/v1"
    kind: str = "Workflow"
    name: str
    title: str = ""
    version: str = "0.1.0"
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    # 分组：工作流列表按它归类，便于一屏内快速找到对应任务
    group: str = ""
    inputs: dict[str, PortSpec] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    execution: ExecutionSpec = Field(default_factory=ExecutionSpec)
    steps: list[StepSpec]
    outputs: dict[str, Any] = Field(default_factory=dict)
    meta: dict[str, Any] = Field(default_factory=dict)

    @field_validator("api_version")
    @classmethod
    def _check_api(cls, v: str) -> str:
        if v not in ("visionagent/v1", "v1"):
            raise ValueError(f"不支持的 apiVersion：{v}（当前仅 visionagent/v1）")
        return v

    @field_validator("steps")
    @classmethod
    def _check_steps(cls, v: list[StepSpec]) -> list[StepSpec]:
        if not v:
            raise ValueError("工作流至少需要一个步骤")
        ids = [s.id for s in v]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"重复的 step id：{', '.join(sorted(dupes))}")
        return v

    def step(self, step_id: str) -> StepSpec | None:
        for s in self.steps:
            if s.id == step_id:
                return s
        return None


def parse_workflow(data: dict[str, Any]) -> WorkflowSpec:
    try:
        return WorkflowSpec(**_normalize(data))
    except ValidationError as exc:
        issues = [
            {"level": "error", "where": ".".join(str(x) for x in e["loc"]), "message": e["msg"]}
            for e in exc.errors()
        ]
        raise WorkflowValidationError("工作流定义非法", issues) from exc


def load_workflow(path: str | Path) -> WorkflowSpec:
    p = Path(path)
    if not p.exists():
        raise WorkflowValidationError(f"工作流文件不存在：{p}")
    try:
        text = p.read_text(encoding="utf-8")
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise WorkflowValidationError(f"YAML 解析失败：{exc}") from exc
    if not isinstance(data, dict):
        raise WorkflowValidationError("工作流文件顶层必须是 mapping")
    spec = parse_workflow(data)
    spec.meta.setdefault("source", str(p))
    return spec


def dump_workflow(spec: WorkflowSpec) -> str:
    data = spec.model_dump(by_alias=True, exclude_none=True)
    # 对外统一用 DSL 的 camelCase 字段名，并保证 apiVersion 在最前面
    ordered: dict[str, Any] = {}
    if "api_version" in data:
        ordered["apiVersion"] = data.pop("api_version")
    ordered.update(data)
    return yaml.safe_dump(ordered, allow_unicode=True, sort_keys=False)
