"""托管 VLM 配置接口：密钥不回传、可写入可清除、参数跟随配置。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from visionagent.kernel.config import load_config, save_vlm_settings
from visionagent.server.app import create_app


@pytest.fixture()
def client(home):
    app = create_app(home)
    with TestClient(app) as c:
        yield c


def test_get_vlm_defaults(client):
    body = client.get("/api/vlm").json()["vlm"]
    assert body["model"] == "vlm-2b"
    assert body["has_key"] is False
    assert body["endpoint"].startswith("https://")
    assert body["key_env"] == "ULTRALYTICS_API_KEY"


def test_put_vlm_saves_key_but_never_returns_it(client):
    res = client.put("/api/vlm", json={"api_key": "ul_secret_value_123456", "model": "vlm-4b"})
    assert res.status_code == 200
    vlm = res.json()["vlm"]
    assert vlm["has_key"] is True
    assert vlm["model"] == "vlm-4b"
    # 关键：响应里不能出现明文密钥
    assert "ul_secret_value_123456" not in res.text


def test_key_lands_in_local_yaml_only(client, home):
    client.put("/api/vlm", json={"api_key": "ul_hidden_key_abcdef"})
    local = (home.home / "config" / "local.yaml").read_text(encoding="utf-8")
    assert "ul_hidden_key_abcdef" in local
    providers = home.home / "config" / "providers.yaml"
    if providers.exists():
        assert "ul_hidden_key_abcdef" not in providers.read_text(encoding="utf-8")


def test_clear_key(client):
    client.put("/api/vlm", json={"api_key": "ul_to_be_removed"})
    res = client.put("/api/vlm", json={"clear_key": True})
    assert res.json()["vlm"]["has_key"] is False


def test_unknown_model_rejected(client):
    res = client.put("/api/vlm", json={"model": "gpt-9"})
    assert res.status_code == 400


def test_test_endpoint_without_key(client):
    body = client.post("/api/vlm/test").json()
    assert body["ok"] is False
    assert body["error"] == "missing_key"


def test_config_exposes_vlm_fields(home):
    save_vlm_settings(home.home, api_key="ul_xyz", model="vlm-4b")
    cfg = load_config(home=home.home)
    assert cfg.vlm_key == "ul_xyz"
    assert cfg.vlm_model == "vlm-4b"


def test_legacy_ultralytics_key_still_read(tmp_path):
    """老版本的 config/local.yaml 写法必须继续生效。"""
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "local.yaml").write_text(
        "ultralytics_api_key: ul_legacy_key\n", encoding="utf-8"
    )
    cfg = load_config(home=tmp_path)
    assert cfg.vlm_key == "ul_legacy_key"
    assert cfg.vlm_model == "vlm-2b"
