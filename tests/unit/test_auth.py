"""认证与用户管理：登录、角色权限、用户 CRUD、最后一个管理员保护。"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from visionagent.kernel.config import load_config
from visionagent.server.app import create_app
from visionagent.server.auth import hash_password, verify_password

ROOT = Path(__file__).resolve().parents[2]
HELLO = ROOT / "config" / "workflows" / "hello.yaml"
ADMIN_PW = "admin-pass-123"


@pytest.fixture()
def auth_app(home, monkeypatch):
    monkeypatch.delenv("VISIONAGENT_AUTH", raising=False)
    monkeypatch.setenv("VISIONAGENT_ADMIN_PASSWORD", ADMIN_PW)
    cfg = load_config(home=home.home)
    cfg.auth_enabled = True
    shutil.copy(HELLO, home.workflows_dir / "hello.yaml")
    app = create_app(cfg)
    with TestClient(app) as c:
        yield c


def login(c, username="admin", password=ADMIN_PW):
    res = c.post("/api/auth/login", json={"username": username, "password": password})
    return res


def test_password_hash_roundtrip():
    enc = hash_password("s3cret!")
    assert enc.startswith("pbkdf2_sha256$")
    assert verify_password("s3cret!", enc)
    assert not verify_password("wrong", enc)


def test_requires_login(auth_app):
    assert auth_app.get("/api/skills").status_code == 401
    assert auth_app.get("/api/projects").status_code == 401
    assert auth_app.get("/api/health").status_code == 200
    me = auth_app.get("/api/auth/me").json()
    assert me["user"] is None and me["auth_enabled"] is True


def test_login_success_and_cookie(auth_app):
    res = login(auth_app)
    assert res.status_code == 200, res.text
    assert "va_session" in res.cookies
    assert res.json()["user"]["role"] == "admin"
    me = auth_app.get("/api/auth/me").json()
    assert me["user"]["username"] == "admin"
    assert auth_app.get("/api/skills").status_code == 200


def test_login_wrong_password(auth_app):
    assert login(auth_app, password="nope").status_code == 401
    assert login(auth_app, username="ghost").status_code == 401


def test_logout(auth_app):
    login(auth_app)
    assert auth_app.post("/api/auth/logout").status_code == 200
    assert auth_app.get("/api/skills").status_code == 401


def test_admin_creates_operator_and_permissions(auth_app):
    login(auth_app)
    created = auth_app.post("/api/users", json={
        "username": "op1", "password": "op-pass-123", "role": "operator", "display_name": "操作员一号",
    })
    assert created.status_code == 200, created.text
    assert created.json()["user"]["role"] == "operator"

    # 换 operator 登录
    auth_app.post("/api/auth/logout")
    assert login(auth_app, "op1", "op-pass-123").status_code == 200

    # 可读、可跑
    assert auth_app.get("/api/skills").status_code == 200
    assert auth_app.get("/api/workflows").status_code == 200
    run = auth_app.post("/api/runs", json={"workflow": "hello", "inputs": {"name": "op"}, "params": {}})
    assert run.status_code == 200, run.text

    # 不能改配置 / 管用户 / 删工作流 / 删项目
    assert auth_app.post("/api/providers", json={"name": "x", "kind": "openai"}).status_code == 403
    assert auth_app.post("/api/users", json={"username": "x2", "password": "123456"}).status_code == 403
    assert auth_app.delete("/api/users/op1").status_code == 403
    assert auth_app.delete("/api/workflows/hello").status_code == 403
    assert auth_app.post("/api/projects", json={"name": "p"}).status_code == 403
    # 但可以看项目
    assert auth_app.get("/api/projects").status_code == 200


def test_admin_cannot_disable_or_delete_self(auth_app):
    login(auth_app)
    assert auth_app.patch("/api/users/admin", json={"disabled": True}).status_code == 400
    assert auth_app.delete("/api/users/admin").status_code == 400


def test_last_admin_protection(auth_app):
    login(auth_app)
    auth_app.post("/api/users", json={"username": "adm2", "password": "adm2-pass", "role": "admin"})
    # 降级 adm2 允许（还剩 admin）
    assert auth_app.patch("/api/users/adm2", json={"role": "operator"}).status_code == 200
    # 删除唯一的 admin 不允许
    assert auth_app.delete("/api/users/admin").status_code == 400


def test_user_crud(auth_app):
    login(auth_app)
    auth_app.post("/api/users", json={"username": "u1", "password": "u1-pass-1", "role": "operator"})
    users = auth_app.get("/api/users").json()["users"]
    assert {u["username"] for u in users} == {"admin", "u1"}
    # 没有密码哈希泄露
    assert all("password_hash" not in u for u in users)

    assert auth_app.patch("/api/users/u1", json={"disabled": True}).status_code == 200
    auth_app.post("/api/auth/logout")
    assert login(auth_app, "u1", "u1-pass-1").status_code == 401  # 已禁用

    login(auth_app)
    assert auth_app.patch("/api/users/u1", json={"disabled": False, "password": "newpass1"}).status_code == 200
    auth_app.post("/api/auth/logout")
    assert login(auth_app, "u1", "newpass1").status_code == 200


def test_duplicate_username_rejected(auth_app):
    login(auth_app)
    assert auth_app.post("/api/users", json={"username": "dup", "password": "123456"}).status_code == 200
    again = auth_app.post("/api/users", json={"username": "dup", "password": "123456"})
    assert again.status_code == 409


def test_weak_password_rejected(auth_app):
    login(auth_app)
    assert auth_app.post("/api/users", json={"username": "weak", "password": "123"}).status_code == 400
    assert auth_app.post("/api/users", json={"username": "bad name", "password": "123456"}).status_code == 400
