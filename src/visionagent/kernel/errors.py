"""统一异常体系。

Skill / 引擎 / Agent 之间只通过这些类型交互，便于引擎做重试与归类决策。
"""

from __future__ import annotations

from typing import Any


class VisionAgentError(Exception):
    """平台内所有可预期异常的基类。"""

    kind = "error"
    retryable = False


class InvalidInputError(VisionAgentError):
    """输入不合法：缺文件、格式不符、端口类型不匹配、参数校验失败。"""

    kind = "invalid_input"


class ConfigError(VisionAgentError):
    """配置缺失或非法。"""

    kind = "config"


class MissingDependencyError(VisionAgentError):
    """缺少可选依赖（ultralytics / onnxruntime / torch ...）。"""

    kind = "missing_dependency"

    def __init__(self, package: str, hint: str = "", extra: str = ""):
        self.package = package
        self.extra = extra
        msg = f"缺少依赖 `{package}`"
        if extra:
            msg += f"，请安装：pip install visionagent[{extra}]"
        elif hint:
            msg += f"（{hint}）"
        else:
            msg += f"，请安装：pip install {package}"
        super().__init__(msg)


class ExternalServiceError(VisionAgentError):
    """外部服务失败（LLM/HTTP 5xx、超时、限流）。"""

    kind = "external_service"
    retryable = True

    def __init__(self, message: str, *, status: int | None = None, retryable: bool = True):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class SkillTimeoutError(VisionAgentError):
    """单步执行超过 timeout_s。"""

    kind = "timeout"
    retryable = True


class CancelledError(VisionAgentError):
    """用户取消 / 平台停止。"""

    kind = "cancelled"


class WorkflowValidationError(VisionAgentError):
    """工作流静态校验失败：未知 skill、环、未绑定必需输入、类型不兼容等。"""

    kind = "workflow_invalid"

    def __init__(self, message: str, issues: list[dict[str, Any]] | None = None):
        self.issues = issues or []
        if self.issues:
            lines = [message] + [
                f"  - [{i.get('level', 'error')}] {i.get('where', '?')}: {i.get('message', '')}"
                for i in self.issues
            ]
            message = "\n".join(lines)
        super().__init__(message)


class ExpressionError(VisionAgentError):
    """表达式解析/求值失败。"""

    kind = "expression"


class ArtifactError(VisionAgentError):
    """产物登记失败（路径越界、文件不存在）。"""

    kind = "artifact"
