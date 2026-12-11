"""用户与会话：管理员 / 操作员两角色。

设计取舍（单机单用户 -> 小团队）：
    - 用户存 `config/users.json`（密码只存 PBKDF2 哈希，文件 gitignore）；
    - 会话用 HMAC 签名 cookie（`va_session`），密钥存 `config/session_secret`；
    - 角色两级：admin（全权）/ operator（只能跑与看，不能改配置、不能管用户/项目/工作流）；
    - 首次启动自动建 `admin`，密码取 `VISIONAGENT_ADMIN_PASSWORD`，否则随机生成并写入
      `config/initial_admin_password.txt`（登录后请立即修改）。
"""

from __future__ import annotations

from ..brand import PRODUCT_NAME

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, Request

from ..kernel.errors import VisionAgentError

ROLE_ADMIN = "admin"
ROLE_OPERATOR = "operator"
ROLES = (ROLE_ADMIN, ROLE_OPERATOR)
COOKIE_NAME = "va_session"
SESSION_DAYS = 7
PBKDF2_ROUNDS = 120_000


class AuthError(VisionAgentError):
    kind = "unauthorized"

    def __init__(self, message: str, status: int = 401):
        super().__init__(message)
        self.message = message
        self.status = status


# --------------------------------------------------------------------------- #
# 密码
# --------------------------------------------------------------------------- #
def hash_password(password: str, *, rounds: int = PBKDF2_ROUNDS) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, rounds)
    return f"pbkdf2_sha256${rounds}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algo, rounds_s, salt_s, digest_s = encoded.split("$")
        if algo != "pbkdf2_sha256":
            return False
        salt = _unb64(salt_s)
        expected = _unb64(digest_s)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(rounds_s))
        return hmac.compare_digest(actual, expected)
    except Exception:  # noqa: BLE001
        return False


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


# --------------------------------------------------------------------------- #
# 用户存储
# --------------------------------------------------------------------------- #
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class UserStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.RLock()

    # -- 读写 -------------------------------------------------------------
    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"version": 1, "users": []}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"version": 1, "users": []}
        if not isinstance(data, dict) or not isinstance(data.get("users"), list):
            return {"version": 1, "users": []}
        return data

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(self.path)

    # -- 查询 -------------------------------------------------------------
    def list(self) -> list[dict[str, Any]]:
        return [self._public(u) for u in self._load()["users"]]

    def get(self, username: str) -> dict[str, Any] | None:
        name = (username or "").strip().lower()
        for u in self._load()["users"]:
            if u.get("username", "").lower() == name:
                return u
        return None

    def count_admins(self, exclude: str = "") -> int:
        return sum(
            1 for u in self._load()["users"]
            if u.get("role") == ROLE_ADMIN and not u.get("disabled")
            and u.get("username", "").lower() != (exclude or "").lower()
        )

    @staticmethod
    def _public(user: dict[str, Any]) -> dict[str, Any]:
        return {
            "username": user.get("username"),
            "display_name": user.get("display_name") or user.get("username"),
            "role": user.get("role", ROLE_OPERATOR),
            "disabled": bool(user.get("disabled")),
            "created_at": user.get("created_at"),
            "last_login": user.get("last_login"),
        }

    # -- 变更 -------------------------------------------------------------
    def ensure_admin(self, password: str | None = None) -> str | None:
        """没有用户时创建初始管理员；返回明文密码（仅首次）。"""
        with self._lock:
            data = self._load()
            if data["users"]:
                return None
            pwd = password or os.environ.get("VISIONAGENT_ADMIN_PASSWORD") or secrets.token_urlsafe(9)
            data["users"].append({
                "username": "admin",
                "display_name": "管理员",
                "role": ROLE_ADMIN,
                "password_hash": hash_password(pwd),
                "disabled": False,
                "created_at": _now(),
                "last_login": None,
            })
            self._save(data)
        note = self.path.parent / "initial_admin_password.txt"
        try:
            note.write_text(
                f"{PRODUCT_NAME} 初始管理员\n用户名：admin\n密码：" + pwd +
                "\n登录后请立刻在「设置 → 用户」里修改密码，并删除本文件。\n",
                encoding="utf-8",
            )
            os.chmod(note, 0o600)
        except OSError:
            pass
        return pwd

    def create(self, username: str, password: str, role: str = ROLE_OPERATOR,
               display_name: str = "") -> dict[str, Any]:
        name = (username or "").strip()
        if not name or len(name) > 32 or not re_fullname(name):
            raise AuthError("用户名只能是字母/数字/下划线/短横线（2-32 字符）", 400)
        if len(password or "") < 6:
            raise AuthError("密码至少 6 位", 400)
        if role not in ROLES:
            raise AuthError("角色只能是 admin 或 operator", 400)
        with self._lock:
            data = self._load()
            if any(u.get("username", "").lower() == name.lower() for u in data["users"]):
                raise AuthError(f"用户 `{name}` 已存在", 409)
            user = {
                "username": name,
                "display_name": display_name or name,
                "role": role,
                "password_hash": hash_password(password),
                "disabled": False,
                "created_at": _now(),
                "last_login": None,
            }
            data["users"].append(user)
            self._save(data)
        return self._public(user)

    def update(self, username: str, *, role: str | None = None, disabled: bool | None = None,
               display_name: str | None = None, password: str | None = None) -> dict[str, Any]:
        with self._lock:
            data = self._load()
            target = None
            for u in data["users"]:
                if u.get("username", "").lower() == (username or "").lower():
                    target = u
                    break
            if target is None:
                raise AuthError(f"用户 `{username}` 不存在", 404)
            if role is not None:
                if role not in ROLES:
                    raise AuthError("角色只能是 admin 或 operator", 400)
                if (target.get("role") == ROLE_ADMIN and role != ROLE_ADMIN
                        and self.count_admins(exclude=target["username"]) == 0):
                    raise AuthError("至少要保留一个管理员", 400)
                target["role"] = role
            if disabled is not None:
                if disabled and target.get("role") == ROLE_ADMIN and self.count_admins(exclude=target["username"]) == 0:
                    raise AuthError("不能禁用最后一个管理员", 400)
                target["disabled"] = bool(disabled)
            if display_name is not None:
                target["display_name"] = display_name or target["username"]
            if password:
                if len(password) < 6:
                    raise AuthError("密码至少 6 位", 400)
                target["password_hash"] = hash_password(password)
            self._save(data)
        return self._public(target)

    def delete(self, username: str) -> dict[str, Any]:
        with self._lock:
            data = self._load()
            target = next((u for u in data["users"]
                           if u.get("username", "").lower() == (username or "").lower()), None)
            if target is None:
                raise AuthError(f"用户 `{username}` 不存在", 404)
            if target.get("role") == ROLE_ADMIN and self.count_admins(exclude=target["username"]) == 0:
                raise AuthError("不能删除最后一个管理员", 400)
            data["users"] = [u for u in data["users"] if u is not target]
            self._save(data)
        return {"ok": True, "username": username}

    def check_password(self, username: str, password: str) -> dict[str, Any]:
        user = self.get(username)
        if user is None or user.get("disabled"):
            raise AuthError("用户名或密码不正确", 401)
        if not verify_password(password or "", user.get("password_hash", "")):
            raise AuthError("用户名或密码不正确", 401)
        with self._lock:
            data = self._load()
            for u in data["users"]:
                if u.get("username", "").lower() == user["username"].lower():
                    u["last_login"] = _now()
            self._save(data)
        return self._public(user)


def re_fullname(name: str) -> bool:
    import re

    return bool(re.fullmatch(r"[A-Za-z0-9_-]{2,32}", name))


# --------------------------------------------------------------------------- #
# 会话
# --------------------------------------------------------------------------- #
class SessionSigner:
    def __init__(self, secret_path: str | Path):
        self.path = Path(secret_path)
        self._secret = self._load_or_create()

    def _load_or_create(self) -> bytes:
        if self.path.is_file():
            try:
                raw = self.path.read_bytes()
                if len(raw) >= 32:
                    return raw[:64]
            except OSError:
                pass
        secret = secrets.token_bytes(48)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(secret)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass
        return secret

    def sign(self, username: str) -> str:
        exp = int((datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)).timestamp())
        payload = f"{username}|{exp}"
        sig = hmac.new(self._secret, payload.encode("utf-8"), hashlib.sha256).digest()
        return _b64(payload.encode("utf-8")) + "." + _b64(sig)

    def verify(self, token: str) -> str | None:
        try:
            payload_b64, sig_b64 = token.split(".", 1)
            payload = _unb64(payload_b64).decode("utf-8")
            expected = hmac.new(self._secret, payload.encode("utf-8"), hashlib.sha256).digest()
            if not hmac.compare_digest(expected, _unb64(sig_b64)):
                return None
            username, exp_s = payload.rsplit("|", 1)
            if int(exp_s) < int(datetime.now(timezone.utc).timestamp()):
                return None
            return username
        except Exception:  # noqa: BLE001
            return None


# --------------------------------------------------------------------------- #
# FastAPI 依赖
# --------------------------------------------------------------------------- #
def _state(request: Request):
    return request.app.state.state


def current_user(request: Request) -> dict[str, Any] | None:
    state = _state(request)
    if not state.config.auth_enabled:
        return {"username": "local", "display_name": "本机用户", "role": ROLE_ADMIN, "disabled": False}
    token = request.cookies.get(COOKIE_NAME) or ""
    if not token:
        return None
    username = state.signer.verify(token)
    if not username:
        return None
    user = state.users.get(username)
    if user is None or user.get("disabled"):
        return None
    return UserStore._public(user)


def require_user(user: dict[str, Any] | None = Depends(current_user)) -> dict[str, Any]:
    if user is None:
        raise AuthError("请先登录", 401)
    return user


def require_admin(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    if user.get("role") != ROLE_ADMIN:
        raise AuthError("需要管理员权限", 403)
    return user


def require_write(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    """写操作：只有管理员；操作员可以读与运行，但不能改配置/项目/工作流。"""
    if user.get("role") != ROLE_ADMIN:
        raise AuthError("操作员没有修改权限（需要管理员）", 403)
    return user


def can(user: dict[str, Any] | None, action: Literal["read", "run", "write", "admin"]) -> bool:
    if user is None:
        return False
    role = user.get("role")
    if role == ROLE_ADMIN:
        return True
    return action in ("read", "run")
