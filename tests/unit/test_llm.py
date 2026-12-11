"""LLM 适配层测试：mock、JSON 抽取、OpenAI 兼容（不联网）。"""

from __future__ import annotations

import json

import httpx
import pytest

from visionagent.agent.llm import (
    LLMClient,
    MockProvider,
    build_client,
    estimate_tokens,
    extract_json,
)
from visionagent.kernel.contracts import LLMProviderConfig
from visionagent.kernel.errors import ExternalServiceError


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": [1,2]}\n```') == {"a": [1, 2]}
    assert extract_json('好的，结果如下：\n{"objects": []}\n希望对你有帮助') == {"objects": []}
    assert extract_json('[{"x": 1}, {"x": 2}]') == [{"x": 1}, {"x": 2}]
    assert extract_json('{"a": 1,}') == {"a": 1}  # 容忍尾逗号


def test_extract_json_failure():
    with pytest.raises(Exception):
        extract_json("完全没有 JSON")


def test_mock_provider_is_deterministic():
    cfg = LLMProviderConfig(name="mock", kind="mock", model="mock")
    client = LLMClient(cfg)
    assert client.available
    data, resp = client.chat_json("类别: cat, dog\n请标注图片")
    assert set(data) == {"objects"}
    assert data["objects"][0]["label"] == "cat"
    assert resp.model == "mock"


def test_mock_provider_respects_extra():
    cfg = LLMProviderConfig(name="mock", kind="mock", extra={"mock_text": "not json"})
    client = LLMClient(cfg)
    resp = client.chat("hi")
    assert resp.text == "not json"


def test_missing_key_raises_unless_fallback():
    cfg = LLMProviderConfig(name="real", kind="openai", api_key_env="DEFINITELY_NOT_SET_KEY")
    with pytest.raises(ExternalServiceError):
        build_client(cfg)
    client = build_client(cfg, allow_mock_fallback=True)
    assert client.cfg.kind == "mock"


def test_openai_provider_parses_response(monkeypatch):
    captured = {}

    class FakeClient:
        def __init__(self, timeout=None):
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, json=None, headers=None):
            captured["url"] = url
            captured["body"] = json
            captured["headers"] = headers
            return httpx.Response(200, json={
                "model": "test-model",
                "choices": [{"message": {"content": '{"objects": [{"label": "cat", "bbox": [0.5,0.5,0.2,0.2]}]}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "Client", FakeClient)
    cfg = LLMProviderConfig(name="t", kind="openai", base_url="http://x/v1", model="m",
                            vision_model="vm", api_key_env="T_KEY")
    client = LLMClient(cfg, api_key="secret")
    data, _ = client.chat_json("prompt", images=[b"\x89PNG\r\n"])
    assert data["objects"][0]["label"] == "cat"
    assert captured["url"].endswith("/chat/completions")
    assert captured["body"]["model"] == "vm"  # 有图用 vision_model
    assert captured["body"]["response_format"]["type"] == "json_object"
    assert captured["headers"]["Authorization"] == "Bearer secret"
    assert client.usage["prompt_tokens"] == 10.0


def test_openai_provider_retries_then_fails(monkeypatch):
    calls = {"n": 0}

    class FakeClient:
        def __init__(self, timeout=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, json=None, headers=None):
            calls["n"] += 1
            return httpx.Response(500, text="boom", request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "Client", FakeClient)
    cfg = LLMProviderConfig(name="t", kind="openai", base_url="http://x/v1", max_retries=2)
    client = LLMClient(cfg, api_key="k")
    with pytest.raises(ExternalServiceError):
        client.chat("hi")
    assert calls["n"] == 3


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("中文") == 2
    assert estimate_tokens("abcdefgh") == 2
