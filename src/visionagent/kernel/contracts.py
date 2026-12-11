"""数据契约：端口、Skill 清单、Skill 结果、产物、运行状态。

这些 pydantic 模型是平台唯一的"接口语言"：
    - 工作流编译器读它们做校验
    - Web UI 用它们渲染表单
    - Agent 用它们生成 function-calling schema
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .errors import InvalidInputError

SKILL_ID_RE = re.compile(r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$")
STEP_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")

PORT_TYPES = (
    "any",
    "image",
    "image_dir",
    "image_set",
    "label_set",
    "dataset",
    "model",
    "file",
    "dir",
    "json",
    "table",
    "report",
    "text",
    "number",
    "bool",
)

CATEGORIES = (
    "dataset",
    "label",
    "autolabel",
    "viz",
    "train",
    "model",
    "export",
    "convert",
    "eval",
    "log",
    "agent",
    "core",
    "misc",
)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class PortSpec(BaseModel):
    """一个输入/输出端口声明。"""

    type: str = "any"
    required: bool = True
    description: str = ""
    default: Any = None
    multiple: bool = False

    @field_validator("type")
    @classmethod
    def _check_type(cls, v: str) -> str:
        if v not in PORT_TYPES:
            raise ValueError(f"未知端口类型 {v!r}，可选：{', '.join(PORT_TYPES)}")
        return v


class Artifact(BaseModel):
    """可寻址产物。

    path 相对于 run 目录（POSIX 风格），root 为 run 目录绝对路径，
    二者拼接即可得到可打开的绝对路径；单独拷走 run 目录仍可解析。
    """

    id: str
    kind: str
    path: str
    root: str = ""
    sha256: str = ""
    size: int = 0
    meta: dict[str, Any] = Field(default_factory=dict)
    run_id: str = ""
    step_id: str = ""
    created_at: str = Field(default_factory=utcnow)

    def abs_path(self) -> Path:
        p = Path(self.path)
        return p if p.is_absolute() else (Path(self.root) / p if self.root else p)

    def exists(self) -> bool:
        try:
            return self.abs_path().exists()
        except OSError:
            return False

    def model_dump_public(self) -> dict[str, Any]:
        d = self.model_dump()
        d["abs_path"] = str(self.abs_path())
        return d


class SkillManifest(BaseModel):
    """Skill 自描述清单（UI/Agent/CLI 共用）。"""

    id: str
    name: str
    version: str = "0.1.0"
    category: str = "misc"
    summary: str = ""
    description: str = ""
    inputs: dict[str, PortSpec] = Field(default_factory=dict)
    outputs: dict[str, PortSpec] = Field(default_factory=dict)
    params_schema: dict[str, Any] = Field(default_factory=dict)
    defaults: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    needs: list[str] = Field(default_factory=list)
    gpu: bool = False
    deterministic: bool = True
    timeout_s: int | None = None
    ui: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        if not SKILL_ID_RE.match(v):
            raise ValueError(f"非法 skill id {v!r}（应形如 autolabel.yolo）")
        return v

    @field_validator("category")
    @classmethod
    def _check_cat(cls, v: str) -> str:
        if v not in CATEGORIES:
            raise ValueError(f"未知 category {v!r}，可选：{', '.join(CATEGORIES)}")
        return v

    def input_names(self) -> list[str]:
        return list(self.inputs)

    def output_names(self) -> list[str]:
        return list(self.outputs)

    def required_inputs(self) -> list[str]:
        return [k for k, v in self.inputs.items() if v.required and v.default is None]

    def tool_schema(self) -> dict[str, Any]:
        """生成 OpenAI 风格 function-calling schema。"""
        props = self.params_schema.get("properties", {}) if self.params_schema else {}
        required = list(self.params_schema.get("required", [])) if self.params_schema else []
        return {
            "type": "function",
            "function": {
                "name": self.id.replace(".", "__"),
                "description": f"{self.name}｜{self.summary}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "inputs": {
                            "type": "object",
                            "description": "端口输入，见 inputs 定义",
                            "properties": {
                                k: {"type": "string", "description": v.description or v.type}
                                for k, v in self.inputs.items()
                            },
                            "required": self.required_inputs(),
                        },
                        "params": {
                            "type": "object",
                            "properties": props,
                            "required": required,
                        },
                    },
                    "required": ["inputs"],
                },
            },
        }


class SkillResult(BaseModel):
    """Skill 执行结果。outputs 的 key 必须与 manifest.outputs 对应。"""

    outputs: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    artifacts: list[Artifact] = Field(default_factory=list)
    message: str = ""
    warnings: list[str] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _collect_artifacts(self) -> "SkillResult":
        known = {a.id for a in self.artifacts}
        for value in self.outputs.values():
            for art in _iter_artifacts(value):
                if art.id not in known:
                    self.artifacts.append(art)
                    known.add(art.id)
        for art in _iter_artifacts(self.data):
            if art.id not in known:
                self.artifacts.append(art)
                known.add(art.id)
        return self


def _iter_artifacts(value: Any):
    if isinstance(value, Artifact):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _iter_artifacts(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _iter_artifacts(v)


RunStatus = Literal[
    "pending", "running", "succeeded", "failed", "cancelled", "partial"
]
StepStatus = Literal[
    "pending", "running", "succeeded", "failed", "skipped", "cancelled", "cached", "blocked"
]


class StepRecord(BaseModel):
    """单个步骤的执行记录（持久化到 steps/<id>/state.json）。"""

    id: str
    skill: str = ""
    name: str = ""
    status: StepStatus = "pending"
    attempts: int = 0
    input_hash: str = ""
    started_at: str | None = None
    finished_at: str | None = None
    duration_s: float = 0.0
    outputs: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    artifacts: list[Artifact] = Field(default_factory=list)
    error: str | None = None
    error_kind: str | None = None
    warnings: list[str] = Field(default_factory=list)
    message: str = ""
    skip_reason: str | None = None
    iterations: list[dict[str, Any]] = Field(default_factory=list)


class RunRecord(BaseModel):
    """一次运行的元数据（run.json）。"""

    run_id: str
    workflow: str
    workflow_version: str = "0.1.0"
    project: str = ""
    # 单步执行时记录是哪个 skill；普通工作流运行为空
    skill: str = ""
    status: RunStatus = "pending"
    started_at: str = Field(default_factory=utcnow)
    finished_at: str | None = None
    duration_s: float = 0.0
    inputs: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    env: dict[str, Any] = Field(default_factory=dict)
    steps: list[StepRecord] = Field(default_factory=list)
    outputs: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    # 运行结束后自动发布到项目的数据集信息（未发布则为空）
    published: dict[str, Any] | None = None

    def step(self, step_id: str) -> StepRecord | None:
        for s in self.steps:
            if s.id == step_id:
                return s
        return None


class RunResult(BaseModel):
    run_id: str
    status: RunStatus
    run_dir: str
    outputs: dict[str, Any] = Field(default_factory=dict)
    steps: list[StepRecord] = Field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""
    duration_s: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class LLMProviderConfig(BaseModel):
    """LLM/VLM provider 配置。密钥只通过环境变量名间接引用，不写进配置文件。"""

    name: str
    kind: Literal["openai", "ollama", "mock", "anthropic"] = "openai"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    vision_model: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_s: float = 120.0
    max_retries: int = 2
    extra: dict[str, Any] = Field(default_factory=dict)


class PlatformConfig(BaseModel):
    """平台运行配置（config/platform.yaml + 环境变量）。"""

    home: Path = Field(default_factory=lambda: Path.cwd())
    runs_dir: Path | None = None
    data_dir: Path | None = None
    cache_dir: Path | None = None
    tmp_dir: Path | None = None
    workflows_dir: Path | None = None
    projects_dir: Path | None = None
    auth_enabled: bool = True
    users_path: Path | None = None
    session_secret_path: Path | None = None
    max_workers: int = 4
    log_level: str = "INFO"
    echo_events: bool = False
    default_provider: str = "mock"
    providers: dict[str, LLMProviderConfig] = Field(default_factory=dict)
    # 由控制台「模型配置」写入的本地密钥（config/local.yaml），不入库、不经日志/接口回传
    provider_keys: dict[str, str] = Field(default_factory=dict)
    provider_key_envs: dict[str, str] = Field(default_factory=dict)
    allowed_roots: list[str] = Field(default_factory=list)
    keep_step_threads: bool = True
    # 托管 VLM（Ultralytics Platform）：可在控制台「模型配置 → 托管 VLM」里改
    vlm_endpoint: str = "https://api.ultralytics.com/v1/predict"
    vlm_model: str = "vlm-2b"
    # 密钥只从 local.yaml / 环境变量读取，接口只回传掩码
    vlm_key: str = ""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def resolve_paths(self) -> "PlatformConfig":
        home = Path(self.home).expanduser().resolve()

        def under_home(path: Path | None, default: str) -> Path:
            return (home / Path(path or default).expanduser()).resolve()

        self.home = home
        self.runs_dir = under_home(self.runs_dir, "runs")
        self.data_dir = under_home(self.data_dir, "data")
        self.cache_dir = under_home(self.cache_dir, ".cache/visionagent")
        self.tmp_dir = under_home(self.tmp_dir, "runs/.tmp")
        self.workflows_dir = under_home(self.workflows_dir, "config/workflows")
        self.projects_dir = under_home(self.projects_dir, "projects")
        self.users_path = under_home(self.users_path, "config/users.json")
        self.session_secret_path = under_home(self.session_secret_path, "config/session_secret")
        return self

    def ensure_dirs(self) -> None:
        for p in (self.runs_dir, self.data_dir, self.cache_dir, self.tmp_dir,
                  self.workflows_dir, self.projects_dir):
            if p:
                Path(p).mkdir(parents=True, exist_ok=True)

    def provider(self, name: str | None = None) -> LLMProviderConfig:
        key = name or self.default_provider
        if key in self.providers:
            return self.providers[key]
        if key == "mock":
            return LLMProviderConfig(name="mock", kind="mock", model="mock-vlm", vision_model="mock-vlm")
        raise InvalidInputError(
            f"未知 LLM provider {key!r}，已配置：{', '.join(self.providers) or '（空）'}"
        )

    # -- 密钥解析 ---------------------------------------------------------
    def resolve_api_key(self, provider: LLMProviderConfig) -> str | None:
        """按「控制台保存的本地密钥 → 指定环境变量 → 默认环境变量」取密钥。"""
        import os

        for key in (provider.name, provider.api_key_env):
            value = (self.provider_keys or {}).get(key)
            if value:
                return value.strip()
        env_name = (self.provider_key_envs or {}).get(provider.name) or provider.api_key_env
        value = os.environ.get(env_name)
        return value.strip() if value else None

    def key_source(self, provider: LLMProviderConfig) -> str | None:
        """密钥来自哪里：config（控制台保存）/ env（环境变量）/ None。"""
        import os

        for key in (provider.name, provider.api_key_env):
            if (self.provider_keys or {}).get(key):
                return "config"
        env_name = (self.provider_key_envs or {}).get(provider.name) or provider.api_key_env
        return "env" if os.environ.get(env_name) else None

    @staticmethod
    def mask_secret(value: str | None) -> str:
        if not value:
            return ""
        if len(value) <= 8:
            return "***"
        return f"{value[:5]}***{value[-2:]}"

    def validate_inputs(self, spec_inputs: dict[str, PortSpec], given: dict[str, Any]) -> dict[str, Any]:
        """校验并补默认值，返回合并后的输入。"""
        out: dict[str, Any] = {}
        for name, port in spec_inputs.items():
            if name in given and given[name] is not None:
                out[name] = given[name]
            elif port.default is not None:
                out[name] = port.default
            elif not port.required:
                out[name] = None
            else:
                raise InvalidInputError(f"缺少必需输入 `{name}`（{port.type}）")
        extra = set(given) - set(spec_inputs)
        if extra:
            raise InvalidInputError(f"未知输入：{', '.join(sorted(extra))}")
        return out
