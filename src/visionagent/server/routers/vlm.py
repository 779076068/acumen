"""托管 VLM（Ultralytics Platform）配置接口。

设计约定与 provider 一致：
- **密钥永不回传**：只返回 `has_key` / `key_source` / `masked_key`；
- **密钥不落库**：写入 `config/local.yaml`（已在 .gitignore），其它项也只落本地覆盖层；
- **热生效**：写完 reload 配置并替换 `ServerState.config`，无需重启；
- **可验证**：`/test` 用当前密钥发一次最小请求，返回连通性与耗时。
"""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from ...kernel.config import load_config, save_vlm_settings, vlm_key_source
from ...kernel.errors import VisionAgentError
from ..state import ApiError, ServerState
from . import get_state

router = APIRouter(tags=["vlm"])

DEFAULT_ENDPOINT = "https://api.ultralytics.com/v1/predict"
CLOUD_MODELS = ("vlm-2b", "vlm-4b")


class VlmSettingsBody(BaseModel):
    """写入托管 VLM 设置；所有字段可选，只更新传入的部分。"""

    endpoint: str | None = Field(None, description="推理地址；留空恢复默认")
    model: str | None = Field(None, description="托管模型：vlm-2b / vlm-4b")
    api_key: str | None = Field(None, description="只在写入时使用；不会回传")
    clear_key: bool = Field(False, description="清除已保存的密钥")


def _row(state: ServerState) -> dict[str, Any]:
    cfg = state.config
    key = (cfg.vlm_key or "").strip()
    return {
        "endpoint": cfg.vlm_endpoint or DEFAULT_ENDPOINT,
        "model": cfg.vlm_model or "vlm-2b",
        "models": list(CLOUD_MODELS),
        "has_key": bool(key),
        "key_source": vlm_key_source(cfg.home),
        "masked_key": (key[:5] + "…" + key[-4:]) if len(key) > 12 else ("已保存" if key else ""),
        "key_env": "ULTRALYTICS_API_KEY",
        "default_endpoint": DEFAULT_ENDPOINT,
        "key_store": "config/local.yaml（本机私有，不入库、不外传）",
    }


@router.get("/vlm")
def get_vlm(state: ServerState = Depends(get_state)) -> dict[str, Any]:
    return {"vlm": _row(state)}


@router.put("/vlm")
def put_vlm(body: VlmSettingsBody, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    if body.model is not None:
        model = body.model.strip()
        if model and model not in CLOUD_MODELS:
            raise ApiError(f"未知托管模型：{model}（可选 {', '.join(CLOUD_MODELS)}）", 400)
    try:
        new_cfg = save_vlm_settings(
            state.config.home,
            endpoint=body.endpoint,
            model=body.model,
            api_key=body.api_key,
            clear_key=body.clear_key,
        )
    except (VisionAgentError, OSError) as exc:
        raise ApiError(f"保存失败：{exc}", 500) from exc
    state.config = new_cfg
    return {"ok": True, "vlm": _row(state)}


@router.post("/vlm/test")
def test_vlm(state: ServerState = Depends(get_state)) -> dict[str, Any]:
    """用当前配置发一次最小请求，验证密钥与网络。"""
    import httpx

    cfg = state.config
    key = (cfg.vlm_key or "").strip()
    if not key:
        return {
            "ok": False,
            "error": "missing_key",
            "message": "还没有配置 API Key：在「模型配置 → 托管 VLM」里填写，或设置环境变量 ULTRALYTICS_API_KEY",
        }
    endpoint = cfg.vlm_endpoint or DEFAULT_ENDPOINT
    started = time.monotonic()
    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(
                endpoint,
                headers={"Authorization": f"Bearer {key}"},
                json={"model": cfg.vlm_model or "vlm-2b", "image": "", "prompt": "ping"},
            )
    except httpx.HTTPError as exc:
        return {
            "ok": False,
            "error": "network",
            "message": f"连接失败：{type(exc).__name__}: {exc}",
            "elapsed_ms": int((time.monotonic() - started) * 1000),
        }
    elapsed = int((time.monotonic() - started) * 1000)
    # 401/403 说明密钥无效；其它非 2xx 只说明请求体不被接受，但鉴权已通过
    if resp.status_code in (401, 403):
        return {"ok": False, "error": "bad_key", "status": resp.status_code,
                "message": "密钥无效或已过期（服务端返回 401/403）", "elapsed_ms": elapsed}
    if resp.status_code >= 500:
        return {"ok": False, "error": "server", "status": resp.status_code,
                "message": f"服务端错误 {resp.status_code}", "elapsed_ms": elapsed}
    return {
        "ok": True,
        "status": resp.status_code,
        "message": "连通正常，密钥可用",
        "elapsed_ms": elapsed,
    }
