"""模型（LLM/VLM Provider）配置接口。

设计要点
--------
- **密钥永不回传**：列表只返回 `has_key` / `key_source` / `masked_key`；
- **密钥不落库**：写 `config/local.yaml`（已在 .gitignore），`config/providers.yaml` 只存连接信息；
- **热生效**：写入后 reload 配置并替换 `ServerState.config`，无需重启；
- **可验证**：`/test` 真发一次最小请求；`/models` 走 OpenAI 兼容 `/models`（Ollama 走 `/api/tags`）。
"""

from __future__ import annotations

import time
from typing import Any, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from ...kernel.config import (
    delete_provider,
    load_config,
    save_provider,
    set_default_provider,
)
from ...kernel.contracts import LLMProviderConfig
from ...kernel.errors import InvalidInputError, VisionAgentError
from ..state import ApiError, ServerState
from . import get_state

router = APIRouter(tags=["providers"])

_NAME_RE = r"^[a-z][a-z0-9_-]{0,31}$"


class ProviderBody(BaseModel):
    name: str = Field(..., description="provider 标识，小写字母/数字/下划线/短横线，如 deepseek")
    kind: Literal["openai", "ollama", "anthropic", "mock"] = "openai"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    vision_model: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    api_key: str | None = Field(None, description="只在写入时使用；不会回传")
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout_s: float = 120.0
    max_retries: int = 2
    set_default: bool = False
    clear_key: bool = False

    @field_validator("name")
    @classmethod
    def _check_name(cls, v: str) -> str:
        import re

        v = (v or "").strip()
        if not re.match(_NAME_RE, v):
            raise ValueError("name 只能用小写字母/数字/下划线/短横线，且以字母开头（≤32 字符）")
        return v

    @field_validator("base_url")
    @classmethod
    def _check_url(cls, v: str) -> str:
        v = (v or "").strip().rstrip("/")
        if v and not (v.startswith("http://") or v.startswith("https://")):
            raise ValueError("base_url 必须以 http:// 或 https:// 开头")
        return v

    @field_validator("api_key_env")
    @classmethod
    def _check_env(cls, v: str) -> str:
        v = (v or "").strip() or "OPENAI_API_KEY"
        if not v.replace("_", "").isalnum() or v[0].isdigit():
            raise ValueError("api_key_env 需是合法环境变量名（字母/数字/下划线）")
        return v


class TestBody(BaseModel):
    name: str | None = None


def _row(state: ServerState, name: str) -> dict[str, Any]:
    cfg = state.config
    try:
        p = cfg.provider(name)
    except InvalidInputError as exc:
        return {
            "name": name, "kind": "unconfigured", "base_url": "", "model": "",
            "vision_model": None, "api_key_env": "", "has_key": False,
            "key_source": None, "masked_key": "", "requires_key": False,
            "default": name == cfg.default_provider, "error": str(exc),
        }
    key = cfg.resolve_api_key(p)
    return {
        "name": p.name,
        "kind": p.kind,
        "base_url": p.base_url,
        "model": p.model,
        "vision_model": p.vision_model,
        "api_key_env": p.api_key_env,
        "has_key": bool(key),
        "key_source": cfg.key_source(p),
        "masked_key": cfg.mask_secret(key),
        "requires_key": p.kind not in ("mock", "ollama"),
        "temperature": p.temperature,
        "max_tokens": p.max_tokens,
        "timeout_s": p.timeout_s,
        "max_retries": p.max_retries,
        "default": p.name == cfg.default_provider,
    }


def _rows(state: ServerState) -> list[dict[str, Any]]:
    cfg = state.config
    names = list(cfg.providers)
    if cfg.default_provider not in names:
        names.append(cfg.default_provider)
    rows = [_row(state, n) for n in names]
    rows.sort(key=lambda r: (not r.get("default"), str(r.get("name"))))
    return rows


def _reload(state: ServerState, cfg=None) -> None:
    state.config = cfg or load_config(home=state.config.home)


@router.get("/providers")
def list_providers(state: ServerState = Depends(get_state)) -> dict[str, Any]:
    rows = _rows(state)
    return {
        "providers": rows,
        "default": state.config.default_provider,
        "count": len(rows),
        "key_store": "config/local.yaml（本机私有，不入库）",
    }


@router.get("/providers/{name}")
def get_provider(name: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    if name not in state.config.providers and name != "mock":
        raise ApiError(f"未知 provider：{name}", 404)
    return {"provider": _row(state, name)}


@router.post("/providers")
def upsert_provider(body: ProviderBody, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    cfg = state.config
    existing = cfg.providers.get(body.name)
    if body.kind == "mock" and body.name != "mock":
        # 允许（离线演示用），但给出提示
        pass
    provider = LLMProviderConfig(
        name=body.name,
        kind=body.kind,
        base_url=body.base_url,
        model=body.model,
        vision_model=body.vision_model,
        api_key_env=body.api_key_env,
        temperature=body.temperature,
        max_tokens=body.max_tokens,
        timeout_s=body.timeout_s,
        max_retries=body.max_retries,
        extra=(existing.extra if existing else {}),
    )
    try:
        new_cfg = save_provider(
            cfg.home, provider, body.api_key,
            set_default=body.set_default, clear_key=body.clear_key,
        )
    except (InvalidInputError, VisionAgentError) as exc:
        raise ApiError(f"保存失败：{exc}", 400) from exc
    except Exception as exc:  # noqa: BLE001
        raise ApiError(f"写入配置失败：{type(exc).__name__}: {exc}", 500) from exc

    if body.name not in new_cfg.providers:
        new_cfg = load_config(home=cfg.home)
    _reload(state, new_cfg)
    return {
        "ok": True,
        "provider": _row(state, body.name),
        "default": state.config.default_provider,
        "message": f"已保存 provider `{body.name}`" + ("，并设为默认" if body.set_default else ""),
    }


@router.delete("/providers/{name}")
def remove_provider(name: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    cfg = state.config
    if name == "mock":
        raise ApiError("mock 是内置降级 provider，不能删除", 400)
    if name not in cfg.providers:
        raise ApiError(f"未知 provider：{name}", 404)
    if name == cfg.default_provider:
        raise ApiError("不能删除当前默认 provider；请先把其他 provider 设为默认", 409)
    try:
        new_cfg = delete_provider(cfg.home, name)
    except Exception as exc:  # noqa: BLE001
        raise ApiError(f"删除失败：{type(exc).__name__}: {exc}", 500) from exc
    _reload(state, new_cfg)
    return {"ok": True, "default": state.config.default_provider, "message": f"已删除 `{name}`"}


@router.post("/providers/{name}/default")
def make_default(name: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    cfg = state.config
    if name not in cfg.providers and name != "mock":
        raise ApiError(f"未知 provider：{name}", 404)
    try:
        new_cfg = set_default_provider(cfg.home, name)
    except Exception as exc:  # noqa: BLE001
        raise ApiError(f"设置失败：{type(exc).__name__}: {exc}", 500) from exc
    _reload(state, new_cfg)
    return {"ok": True, "default": state.config.default_provider, "message": f"默认 provider 已切到 `{name}`"}


def _client_for(cfg, provider: LLMProviderConfig):
    from ...agent.llm import build_client

    return build_client(provider, cfg.resolve_api_key(provider))


@router.post("/providers/{name}/test")
def test_provider(name: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    """真发一次最小请求验证连通性（mock 不联网）。"""
    cfg = state.config
    try:
        p = cfg.provider(name)
    except InvalidInputError as exc:
        raise ApiError(str(exc), 404) from exc

    if p.kind == "mock":
        return {
            "ok": True, "name": p.name, "kind": p.kind, "model": p.model,
            "latency_ms": 0, "reply": "mock",
            "message": "mock provider 始终可用（无需密钥、不发起网络请求）",
        }
    if not cfg.resolve_api_key(p):
        return {
            "ok": False, "name": p.name, "kind": p.kind, "model": p.model,
            "error": "missing_key", "missing_env": p.api_key_env,
            "message": f"未配置密钥：请在下方填写 API Key，或设置环境变量 {p.api_key_env}",
        }

    t0 = time.time()
    try:
        client = _client_for(cfg, p)
        resp = client.chat("ping", max_tokens=16, temperature=0)
        return {
            "ok": True, "name": p.name, "kind": p.kind, "model": resp.model or p.model,
            "latency_ms": round((time.time() - t0) * 1000),
            "reply": (resp.text or "").strip()[:120],
            "message": "连接正常",
        }
    except Exception as exc:  # noqa: BLE001
        message = str(exc)
        error = "auth" if "401" in message or "403" in message else (
            "rate_limit" if "429" in message else (
                "not_found" if "404" in message else "network"
            )
        )
        return {
            "ok": False, "name": p.name, "kind": p.kind, "model": p.model,
            "latency_ms": round((time.time() - t0) * 1000),
            "error": error,
            "message": f"{type(exc).__name__}: {message[:300]}",
        }


@router.post("/providers/test")
def test_provider_legacy(body: TestBody, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    """兼容旧调用：POST /api/providers/test {name}。"""
    return test_provider(body.name or state.config.default_provider, state)


@router.get("/providers/{name}/models")
def list_models(name: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    """按 provider 的 base_url 拉取模型列表（OpenAI 兼容 /models；Ollama /api/tags）。"""
    import httpx

    cfg = state.config
    try:
        p = cfg.provider(name)
    except InvalidInputError as exc:
        raise ApiError(str(exc), 404) from exc
    if p.kind == "mock":
        return {"ok": True, "models": [p.model, p.vision_model or p.model], "source": "mock"}

    key = cfg.resolve_api_key(p)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        with httpx.Client(timeout=15) as client:
            if p.kind == "ollama":
                r = client.get(f"{p.base_url.rstrip('/')}/api/tags", headers=headers)
                r.raise_for_status()
                models = [m.get("name") for m in (r.json().get("models") or [])]
            else:
                r = client.get(f"{p.base_url.rstrip('/')}/models", headers=headers)
                r.raise_for_status()
                data = r.json()
                models = [m.get("id") for m in (data.get("data") or data.get("models") or [])]
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False, "models": [],
            "error": f"{type(exc).__name__}: {str(exc)[:200]}",
            "message": "拉取模型列表失败：检查 base_url 与密钥是否匹配该网关",
        }
    models = [m for m in models if m]
    return {"ok": True, "models": sorted(set(models)), "count": len(set(models)), "source": p.base_url}
