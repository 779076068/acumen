"""log.snapshot —— 环境/版本快照，用于复现与排障。

安全边界：
- 只输出 **平台配置摘要** 与 provider 名称/model/api_key_env 名，绝不输出密钥值；
- 环境变量按变量名过滤（KEY/TOKEN/SECRET/PASSWORD/...），并脱敏 URL 里的账号口令。
"""

from __future__ import annotations

import os
import re
from typing import Any

from pydantic import BaseModel, Field

from ...kernel.context import env_snapshot
from ...kernel.contracts import PortSpec, SkillResult, utcnow
from ...kernel.skill import Skill

_SECRET_NAME = re.compile(
    r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|COOKIE|SESSION|PRIVATE|SALT)",
    re.IGNORECASE,
)
_URL_CREDENTIALS = re.compile(
    r"(?P<scheme>[a-zA-Z][\w+.-]*://)(?P<user>[^/@\s:]+):(?P<pwd>[^/@\s]+)@"
)
_MAX_ENV_ENTRIES = 150
_MAX_VALUE_LEN = 300


def is_secret_name(name: str) -> bool:
    """变量名疑似密钥（供测试与调用方复用）。"""
    return bool(_SECRET_NAME.search(name or ""))


def _redact_value(value: str) -> str:
    text = _URL_CREDENTIALS.sub(lambda m: f"{m.group('scheme')}{m.group('user')}:***@", value)
    if len(text) > _MAX_VALUE_LEN:
        text = text[:_MAX_VALUE_LEN] + "…"
    return text


def safe_env_vars() -> dict[str, str]:
    """返回脱敏后的环境变量（按名字过滤疑似密钥，值里脱敏 URL 口令）。"""
    out: dict[str, str] = {}
    for name in sorted(os.environ):
        if is_secret_name(name):
            continue
        out[name] = _redact_value(os.environ[name])
        if len(out) >= _MAX_ENV_ENTRIES:
            break
    return out


def platform_summary(cfg, ctx=None) -> dict[str, Any]:
    """平台配置摘要：路径 + 并发 + provider 名，绝不含密钥值。"""
    providers: dict[str, Any] = {}
    for name, provider in (cfg.providers or {}).items():
        has_key = None
        source = None
        try:
            has_key = bool(cfg.resolve_api_key(provider))
            source = cfg.key_source(provider)
        except Exception:  # noqa: BLE001
            has_key = None
        providers[name] = {
            "kind": provider.kind,
            "model": provider.model,
            "vision_model": provider.vision_model,
            "base_url": provider.base_url,
            "api_key_env": provider.api_key_env,
            "has_key": has_key,
            "key_source": source,
        }
    return {
        "home": str(cfg.home),
        "runs_dir": str(cfg.runs_dir or ""),
        "data_dir": str(cfg.data_dir or ""),
        "cache_dir": str(cfg.cache_dir or ""),
        "workflows_dir": str(cfg.workflows_dir or ""),
        "max_workers": cfg.max_workers,
        "log_level": cfg.log_level,
        "default_provider": cfg.default_provider,
        "providers": providers,
    }


def registered_skills(ctx=None) -> list[dict[str, Any]]:
    """当前注册表里的 skill 清单（id/版本/分类/依赖是否可用）。"""
    try:
        from ...kernel.registry import get_registry

        registry = get_registry()
        return [
            {
                "id": skill.id,
                "version": skill.version,
                "category": skill.category,
                "available": skill.available(),
            }
            for skill in registry.all()
        ]
    except Exception as exc:  # noqa: BLE001 - 快照不能因为注册表异常而失败
        if ctx is not None:
            ctx.warn(f"读取 skill 注册表失败：{exc}")
        return []


class SnapshotParams(BaseModel):
    note: str = Field("", description="备注（写进快照，便于人读）")
    include_env: bool = Field(True, description="是否包含脱敏后的环境变量")
    include_skills: bool = Field(True, description="是否包含已注册 skill 清单")
    include_git: bool = Field(True, description="是否包含 git 提交号")


class LogSnapshot(Skill):
    """采集 Python/平台/硬件/skill/git 信息，落盘 snapshot.json。"""

    id = "log.snapshot"
    name = "环境与版本快照"
    category = "log"
    summary = "记录 Python/依赖/平台配置/skill 版本/git 提交（自动过滤密钥）"
    Inputs = {}
    Outputs = {"snapshot": PortSpec(type="json", description="快照对象")}
    Params = SnapshotParams
    Tags = ["log", "snapshot", "reproducibility"]
    TimeoutS = 120

    def run(self, ctx, inputs: dict[str, Any], params: SnapshotParams) -> SkillResult:
        ctx.check_cancel()
        env = env_snapshot()
        if not params.include_git:
            env.pop("git_commit", None)
        skills = registered_skills(ctx) if params.include_skills else []
        snapshot = {
            "kind": "snapshot",
            "version": 1,
            "ts": utcnow(),
            "run_id": ctx.run_id,
            "step_id": ctx.step_id,
            "note": params.note,
            "env": env,
            "env_vars": safe_env_vars() if params.include_env else None,
            "platform": platform_summary(ctx.config, ctx),
            "skills": skills,
        }
        art = ctx.save_json("snapshot.json", snapshot)
        ctx.info(f"快照完成：{len(skills)} 个 skill，env_vars={len(snapshot['env_vars'] or {})}")
        return SkillResult(
            outputs={"snapshot": snapshot},
            metrics={"skills": float(len(skills))},
            artifacts=[art],
            message=f"快照已生成（python {env.get('python', '?')}，{len(skills)} 个 skill）",
        )


SKILLS = [LogSnapshot]
