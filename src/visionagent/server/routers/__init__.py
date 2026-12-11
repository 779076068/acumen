"""API 路由公共依赖。"""

from __future__ import annotations

from fastapi import Request

from ..state import ApiError, ServerState

__all__ = ["ApiError", "get_state"]


def get_state(request: Request) -> ServerState:
    """从 app.state 取进程内状态。"""
    state = getattr(request.app.state, "va", None)
    if state is None:  # pragma: no cover - create_app 必然注入
        raise ApiError("服务未初始化（缺少 ServerState）", 500)
    return state
