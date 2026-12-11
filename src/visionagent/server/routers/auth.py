"""认证与用户管理 API。

    POST   /api/auth/login     {username, password} -> Set-Cookie
    POST   /api/auth/logout
    GET    /api/auth/me        {user: {...} | null, auth_enabled}
    GET    /api/users          管理员：用户列表
    POST   /api/users          管理员：新建
    PATCH  /api/users/{name}   管理员：改角色/禁用/改显示名/重置密码
    DELETE /api/users/{name}   管理员：删除
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, Field

from ...server.auth import (
    COOKIE_NAME,
    ROLE_ADMIN,
    AuthError,
    SessionSigner,
    UserStore,
    current_user,
    require_admin,
)
from ..state import ServerState
from . import get_state

router = APIRouter(tags=["auth"])


class LoginBody(BaseModel):
    username: str = ""
    password: str = ""


class UserCreateBody(BaseModel):
    username: str = ""
    password: str = ""
    role: str = "operator"
    display_name: str = ""


class UserPatchBody(BaseModel):
    role: str | None = None
    disabled: bool | None = None
    display_name: str | None = None
    password: str | None = Field(None, description="重置密码，至少 6 位")


@router.post("/auth/login")
def login(body: LoginBody, response: Response, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    if not state.config.auth_enabled:
        return {"ok": True, "user": {"username": "local", "role": "admin", "display_name": "本机用户"}}
    user = state.users.check_password(body.username, body.password)
    token = state.signer.sign(user["username"])
    response.set_cookie(
        COOKIE_NAME, token,
        max_age=7 * 24 * 3600, httponly=True, samesite="lax", path="/",
    )
    return {"ok": True, "user": user}


@router.post("/auth/logout")
def logout(response: Response, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"ok": True}


@router.get("/auth/me")
def me(user: dict[str, Any] | None = Depends(current_user),
       state: ServerState = Depends(get_state)) -> dict[str, Any]:
    return {
        "user": user,
        "auth_enabled": bool(state.config.auth_enabled),
        "roles": ["admin", "operator"],
    }


@router.get("/users")
def list_users(user: dict[str, Any] = Depends(require_admin),
               state: ServerState = Depends(get_state)) -> dict[str, Any]:
    return {"users": state.users.list()}


@router.post("/users")
def create_user(body: UserCreateBody, admin: dict[str, Any] = Depends(require_admin),
                state: ServerState = Depends(get_state)) -> dict[str, Any]:
    created = state.users.create(body.username, body.password, body.role, body.display_name)
    return {"ok": True, "user": created, "message": f"已创建用户 `{created['username']}`（{created['role']}）"}


@router.patch("/users/{username}")
def update_user(username: str, body: UserPatchBody,
                admin: dict[str, Any] = Depends(require_admin),
                state: ServerState = Depends(get_state)) -> dict[str, Any]:
    if username.lower() == admin["username"].lower() and body.disabled:
        raise AuthError("不能禁用当前登录的账号", 400)
    updated = state.users.update(
        username, role=body.role, disabled=body.disabled,
        display_name=body.display_name, password=body.password,
    )
    return {"ok": True, "user": updated, "message": f"已更新 `{updated['username']}`"}


@router.delete("/users/{username}")
def delete_user(username: str, admin: dict[str, Any] = Depends(require_admin),
                state: ServerState = Depends(get_state)) -> dict[str, Any]:
    if username.lower() == admin["username"].lower():
        raise AuthError("不能删除当前登录的账号", 400)
    out = state.users.delete(username)
    return {**out, "message": f"已删除 `{username}`"}
