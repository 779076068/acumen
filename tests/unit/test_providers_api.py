"""模型配置接口测试：CRUD、密钥隔离、默认切换、连通性（不联网）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from visionagent.kernel.config import load_config
from visionagent.server.app import create_app


@pytest.fixture()
def client(home):
    app = create_app(home)
    with TestClient(app) as c:
        yield c


def _providers(client) -> dict:
    res = client.get("/api/providers")
    assert res.status_code == 200
    return res.json()


def test_default_is_mock_on_clean_home(client):
    body = _providers(client)
    assert body["default"] == "mock"
    assert [p["name"] for p in body["providers"]] == ["mock"]


def test_create_provider_with_key(client, home):
    res = client.post("/api/providers", json={
        "name": "ds",
        "kind": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "vision_model": "deepseek-vl",
        "api_key_env": "DEEPSEEK_API_KEY",
        "api_key": "sk-test-abcdefghijklmnop",
        "set_default": True,
    })
    assert res.status_code == 200, res.text
    row = res.json()["provider"]
    assert row["has_key"] is True
    assert row["key_source"] == "config"
    assert row["masked_key"].startswith("sk-te")
    assert "abcdefghijklmnop" not in json.dumps(res.json(), ensure_ascii=False)
    assert res.json()["default"] == "ds"

    # 连接信息与密钥分文件保存
    providers_yaml = (home.home / "config" / "providers.yaml").read_text(encoding="utf-8")
    local_yaml = (home.home / "config" / "local.yaml").read_text(encoding="utf-8")
    assert "deepseek.com" in providers_yaml
    assert "sk-test-abcdefghijklmnop" not in providers_yaml
    assert "sk-test-abcdefghijklmnop" in local_yaml

    body = _providers(client)
    assert body["default"] == "ds"
    assert body["providers"][0]["name"] == "ds"  # 默认排最前
    assert "sk-test" not in json.dumps(body, ensure_ascii=False)


def test_update_provider_keeps_key_when_blank(client):
    client.post("/api/providers", json={
        "name": "p1", "kind": "openai", "base_url": "https://x/v1",
        "model": "m1", "api_key": "sk-keepme-1234567890",
    })
    res = client.post("/api/providers", json={
        "name": "p1", "kind": "openai", "base_url": "https://x/v1",
        "model": "m2", "api_key": "",
    })
    assert res.status_code == 200
    row = res.json()["provider"]
    assert row["model"] == "m2"
    assert row["has_key"] is True


def test_clear_key(client):
    client.post("/api/providers", json={
        "name": "p2", "kind": "openai", "base_url": "https://x/v1",
        "model": "m", "api_key": "sk-toclear-1234567890",
    })
    res = client.post("/api/providers", json={
        "name": "p2", "kind": "openai", "base_url": "https://x/v1",
        "model": "m", "clear_key": True,
    })
    assert res.status_code == 200
    assert res.json()["provider"]["has_key"] is False


def test_invalid_name_and_url_rejected(client):
    bad_name = client.post("/api/providers", json={
        "name": "Bad Name", "kind": "openai", "base_url": "https://x/v1", "model": "m",
    })
    assert bad_name.status_code == 422
    bad_url = client.post("/api/providers", json={
        "name": "ok", "kind": "openai", "base_url": "ftp://x", "model": "m",
    })
    assert bad_url.status_code == 422


def test_set_default_and_delete_rules(client):
    client.post("/api/providers", json={
        "name": "a", "kind": "openai", "base_url": "https://x/v1", "model": "m", "api_key": "sk-a-1234567890",
    })
    client.post("/api/providers", json={
        "name": "b", "kind": "openai", "base_url": "https://y/v1", "model": "m2", "api_key": "sk-b-1234567890",
        "set_default": True,
    })
    # 不能删默认
    assert client.delete("/api/providers/b").status_code == 409
    # 切默认后可以删
    assert client.post("/api/providers/a/default").json()["default"] == "a"
    assert client.delete("/api/providers/b").status_code == 200
    # mock 不可删
    assert client.delete("/api/providers/mock").status_code == 400
    # 未知 provider
    assert client.delete("/api/providers/nope").status_code == 404


def test_test_endpoint_for_mock(client):
    res = client.post("/api/providers/mock/test")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True and body["latency_ms"] == 0
    # 兼容旧路径
    legacy = client.post("/api/providers/test", json={"name": "mock"})
    assert legacy.status_code == 200 and legacy.json()["ok"] is True


def test_test_endpoint_reports_missing_key(client):
    client.post("/api/providers", json={
        "name": "nokey", "kind": "openai", "base_url": "https://x/v1",
        "model": "m", "api_key_env": "NOT_SET_ENV_XYZ",
    })
    body = client.post("/api/providers/nokey/test").json()
    assert body["ok"] is False
    assert body["error"] == "missing_key"
    assert "NOT_SET_ENV_XYZ" in body["message"]


def test_models_endpoint_for_mock(client):
    body = client.get("/api/providers/mock/models").json()
    assert body["ok"] is True
    assert body["models"]


def test_key_source_env_fallback(client, monkeypatch):
    client.post("/api/providers", json={
        "name": "envp", "kind": "openai", "base_url": "https://x/v1",
        "model": "m", "api_key_env": "ENVP_KEY",
    })
    monkeypatch.setenv("ENVP_KEY", "sk-from-env-1234567890")
    body = _providers(client)
    row = next(p for p in body["providers"] if p["name"] == "envp")
    assert row["has_key"] is True
    assert row["key_source"] == "env"


def test_provider_config_survives_reload(client, home):
    client.post("/api/providers", json={
        "name": "persist", "kind": "openai", "base_url": "https://x/v1",
        "model": "m", "api_key": "sk-persist-1234567890", "set_default": True,
    })
    cfg = load_config(home=home.home)
    assert cfg.default_provider == "persist"
    p = cfg.provider("persist")
    assert cfg.resolve_api_key(p) == "sk-persist-1234567890"
    assert cfg.key_source(p) == "config"
