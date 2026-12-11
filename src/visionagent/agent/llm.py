"""LLM / VLM 访问层：provider 适配、重试、JSON 稳健解析。

支持：
    - openai   ：任意 OpenAI 兼容网关（vLLM / one-api / 硅基流动 / 通义 / 豆包 / OpenAI）
    - ollama   ：本地 /api/chat（多模态模型）
    - anthropic：Anthropic Messages API（图片走 base64）
    - mock     ：离线确定性响应，用于测试与演示

约束：
    - 密钥只从环境变量读（配置里只写变量名）
    - 所有网络错误 → ExternalServiceError(retryable=True)，由引擎重试
    - 不回显密钥、不写日志正文超过 2KB
"""

from __future__ import annotations

import base64
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ..kernel.contracts import LLMProviderConfig
from ..kernel.errors import ExternalServiceError, InvalidInputError, VisionAgentError

_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class LLMResponse:
    text: str
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    def json(self) -> Any:
        return extract_json(self.text)


def extract_json(text: str) -> Any:
    """从模型输出中抽 JSON：尝试全部 ``` 代码块，再用 JSONDecoder 扫描所有合法对象/数组。"""
    if not text:
        raise InvalidInputError("模型返回为空，无法解析 JSON")
    candidates = [m.group(1) for m in _JSON_FENCE.finditer(text)]
    candidates.append(text)
    decoder = json.JSONDecoder()
    for cand in candidates:
        cand = cand.strip()
        if not cand:
            continue
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
        # 逐个尝试所有可能的 { 或 [ 起点，跳过前面解释性文字中的花括号
        pos = 0
        while pos < len(cand):
            next_obj = cand.find("{", pos)
            next_arr = cand.find("[", pos)
            starts = [s for s in (next_obj, next_arr) if s >= 0]
            if not starts:
                break
            start = min(starts)
            try:
                val, _ = decoder.raw_decode(cand, start)
                return val
            except json.JSONDecodeError:
                pass
            # 容忍尾逗号的平衡块提取
            opener = cand[start]
            closer = "}" if opener == "{" else "]"
            depth = 0
            in_str = False
            esc = False
            for i in range(start, len(cand)):
                ch = cand[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        snippet = cand[start:i + 1]
                        cleaned = re.sub(r",\s*([}\]])", r"\1", snippet)
                        try:
                            return json.loads(cleaned)
                        except json.JSONDecodeError:
                            break
            pos = start + 1
    raise InvalidInputError(f"无法从模型输出解析 JSON（前 200 字符）：{text[:200]!r}")


# --------------------------------------------------------------------------- #
# Provider
# --------------------------------------------------------------------------- #
class BaseProvider:
    kind = "base"

    def __init__(self, cfg: LLMProviderConfig, api_key: str | None = None):
        self.cfg = cfg
        self.api_key = api_key

    # -- 公共 API ---------------------------------------------------------
    def chat(
        self,
        prompt: str,
        *,
        system: str | None = None,
        images: Sequence[str | Path | bytes] | None = None,
        model: str | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        raise NotImplementedError

    # -- 工具 -------------------------------------------------------------
    def _model(self, model: str | None, vision: bool) -> str:
        if model:
            return model
        if vision and self.cfg.vision_model:
            return self.cfg.vision_model
        return self.cfg.model

    @staticmethod
    def _image_b64(image: str | Path | bytes) -> str:
        if isinstance(image, bytes):
            return base64.b64encode(image).decode()
        p = Path(image)
        if not p.exists():
            raise InvalidInputError(f"图片不存在：{p}")
        return base64.b64encode(p.read_bytes()).decode()

    @staticmethod
    def _mime(path_or_bytes: Any) -> str:
        if isinstance(path_or_bytes, bytes):
            return "image/jpeg"
        suffix = Path(path_or_bytes).suffix.lower()
        return {
            ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp", ".bmp": "image/bmp", ".gif": "image/gif",
        }.get(suffix, "image/jpeg")


class MockProvider(BaseProvider):
    """离线确定性 provider：不联网，返回可解析的 JSON。

    可用 extra 控制：
        mock_text        固定返回文本（优先级最高）
        mock_objects     返回的对象列表（默认一个居中框）
        mock_label       默认标签名
    """

    kind = "mock"

    def chat(self, prompt, *, system=None, images=None, model=None, json_mode=False,
             temperature=None, max_tokens=None, timeout_s=None) -> LLMResponse:
        extra = self.cfg.extra or {}
        if extra.get("mock_text"):
            return LLMResponse(text=str(extra["mock_text"]), model="mock")
        label = extra.get("mock_label") or _guess_first_class(prompt) or "object"
        objects = extra.get("mock_objects") or [
            {"label": label, "bbox": [0.5, 0.5, 0.24, 0.24], "confidence": 0.9}
        ]
        payload = {"objects": objects}
        text = json.dumps(payload, ensure_ascii=False) if json_mode else (
            "```json\n" + json.dumps(payload, ensure_ascii=False) + "\n```"
        )
        return LLMResponse(text=text, model="mock", usage={"prompt_tokens": 0, "completion_tokens": 0})


class OpenAICompatibleProvider(BaseProvider):
    kind = "openai"

    def chat(self, prompt, *, system=None, images=None, model=None, json_mode=False,
             temperature=None, max_tokens=None, timeout_s=None) -> LLMResponse:
        import httpx

        if not self.api_key:
            raise ExternalServiceError(
                f"provider `{self.cfg.name}` 缺少密钥：请设置环境变量 {self.cfg.api_key_env}", retryable=False
            )
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        content: Any = prompt
        if images:
            parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for img in images:
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{self._mime(img)};base64,{self._image_b64(img)}"},
                })
            content = parts
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        body = {
            "model": self._model(model, bool(images)),
            "messages": messages,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.cfg.max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        try:
            with httpx.Client(timeout=timeout_s or self.cfg.timeout_s) as client:
                resp = client.post(url, json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"请求 {self.cfg.name} 失败：{exc}") from exc
        if resp.status_code >= 400:
            raise ExternalServiceError(
                f"{self.cfg.name} 返回 {resp.status_code}：{resp.text[:300]}",
                status=resp.status_code,
                retryable=resp.status_code >= 500 or resp.status_code == 429,
            )
        data = resp.json()
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ExternalServiceError(f"{self.cfg.name} 响应格式异常：{str(data)[:300]}") from exc
        if isinstance(text, list):  # 某些网关返回分段
            text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
        return LLMResponse(text=text or "", model=data.get("model", body["model"]),
                           usage=data.get("usage") or {}, raw=data)


class OllamaProvider(BaseProvider):
    kind = "ollama"

    def chat(self, prompt, *, system=None, images=None, model=None, json_mode=False,
             temperature=None, max_tokens=None, timeout_s=None) -> LLMResponse:
        import httpx

        url = self.cfg.base_url.rstrip("/") + "/api/chat"
        message: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            message["images"] = [self._image_b64(i) for i in images]
        body: dict[str, Any] = {
            "model": self._model(model, bool(images)),
            "messages": ([{"role": "system", "content": system}] if system else []) + [message],
            "stream": False,
            "options": {
                "temperature": self.cfg.temperature if temperature is None else temperature,
                "num_predict": max_tokens or self.cfg.max_tokens,
            },
        }
        if json_mode:
            body["format"] = "json"
        try:
            with httpx.Client(timeout=timeout_s or self.cfg.timeout_s) as client:
                resp = client.post(url, json=body)
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"连接 Ollama 失败（{self.cfg.base_url}）：{exc}") from exc
        if resp.status_code >= 400:
            raise ExternalServiceError(
                f"Ollama 返回 {resp.status_code}：{resp.text[:300]}",
                status=resp.status_code,
                retryable=resp.status_code >= 500 or resp.status_code == 429,
            )
        data = resp.json()
        text = (data.get("message") or {}).get("content", "")
        return LLMResponse(text=text, model=data.get("model", body["model"]),
                           usage={"eval_count": data.get("eval_count")}, raw=data)


class AnthropicProvider(BaseProvider):
    kind = "anthropic"

    def chat(self, prompt, *, system=None, images=None, model=None, json_mode=False,
             temperature=None, max_tokens=None, timeout_s=None) -> LLMResponse:
        import httpx

        if not self.api_key:
            raise ExternalServiceError(
                f"provider `{self.cfg.name}` 缺少密钥：请设置环境变量 {self.cfg.api_key_env}", retryable=False
            )
        parts: list[dict[str, Any]] = []
        for img in images or []:
            parts.append({
                "type": "image",
                "source": {"type": "base64", "media_type": self._mime(img), "data": self._image_b64(img)},
            })
        parts.append({"type": "text", "text": prompt})
        body = {
            "model": self._model(model, bool(images)),
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "messages": [{"role": "user", "content": parts}],
        }
        if system:
            body["system"] = system
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        base = self.cfg.base_url.rstrip("/")
        url = f"{base}/messages" if base.endswith("/v1") else f"{base}/v1/messages"
        try:
            with httpx.Client(timeout=timeout_s or self.cfg.timeout_s) as client:
                resp = client.post(url, json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"请求 {self.cfg.name} 失败：{exc}") from exc
        if resp.status_code >= 400:
            raise ExternalServiceError(f"{self.cfg.name} 返回 {resp.status_code}：{resp.text[:300]}",
                                       status=resp.status_code,
                                       retryable=resp.status_code >= 500 or resp.status_code == 429)
        data = resp.json()
        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict))
        return LLMResponse(text=text, model=data.get("model", body["model"]),
                           usage=data.get("usage") or {}, raw=data)


PROVIDERS = {
    "mock": MockProvider,
    "openai": OpenAICompatibleProvider,
    "ollama": OllamaProvider,
    "anthropic": AnthropicProvider,
}


def _guess_first_class(prompt: str) -> str | None:
    """mock 用：从提示词里猜一个类名，让演示数据看起来合理。"""
    m = re.search(r"(?:类别|classes?|labels?)[^\n:：]*[:：]\s*(.+)", prompt, re.I)
    if not m:
        return None
    line = m.group(1).strip()
    for sep in (",", "，", "、", "/", "|"):
        if sep in line:
            return line.split(sep)[0].strip().strip("-*• ").strip('"\'') or None
    return line.split()[0] if line else None


# --------------------------------------------------------------------------- #
# 客户端
# --------------------------------------------------------------------------- #
class LLMClient:
    """带重试与 JSON 兜底的薄封装。"""

    def __init__(self, cfg: LLMProviderConfig, api_key: str | None = None):
        cls = PROVIDERS.get(cfg.kind)
        if cls is None:
            raise InvalidInputError(f"未知 provider kind：{cfg.kind}")
        self.cfg = cfg
        self.api_key = api_key if api_key is not None else os.environ.get(cfg.api_key_env)
        self.provider = cls(cfg, self.api_key)
        self.calls = 0
        self.usage: dict[str, float] = {}

    @property
    def available(self) -> bool:
        if self.cfg.kind == "mock":
            return True
        if self.cfg.kind == "ollama":
            return True
        return bool(self.api_key)

    def chat(self, prompt: str, **kwargs: Any) -> LLMResponse:
        attempts = max(1, int(self.cfg.max_retries) + 1)
        last: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                resp = self.provider.chat(prompt, **kwargs)
                self.calls += 1
                self._accumulate_usage(resp.usage)
                return resp
            except ExternalServiceError as exc:
                last = exc
                if not exc.retryable or attempt >= attempts:
                    raise
                delay = min(15.0, 0.5 * (2 ** (attempt - 1))) + random.uniform(0.0, 0.25)
                time.sleep(delay)
            except VisionAgentError:
                raise
            except Exception as exc:  # 网络/解析等
                last = exc
                if attempt >= attempts:
                    raise ExternalServiceError(f"LLM 调用失败：{exc}") from exc
                delay = min(15.0, 0.5 * (2 ** (attempt - 1))) + random.uniform(0.0, 0.25)
                time.sleep(delay)
        raise ExternalServiceError(f"LLM 调用失败：{last}")

    def chat_json(self, prompt: str, **kwargs: Any) -> tuple[Any, LLMResponse]:
        kwargs.setdefault("json_mode", True)
        resp = self.chat(prompt, **kwargs)
        return extract_json(resp.text), resp

    def _accumulate_usage(self, usage: dict[str, Any]) -> None:
        for k, v in (usage or {}).items():
            if isinstance(v, (int, float)):
                self.usage[k] = self.usage.get(k, 0.0) + float(v)

    def describe(self) -> dict[str, Any]:
        return {"provider": self.cfg.name, "kind": self.cfg.kind, "model": self.cfg.model,
                "vision_model": self.cfg.vision_model, "calls": self.calls, "usage": self.usage}


def build_client(
    cfg: LLMProviderConfig,
    api_key: str | None = None,
    *,
    allow_mock_fallback: bool = False,
) -> LLMClient:
    """构造客户端；非 mock 且无密钥时，按需降级为 mock（并显式提示调用方）。"""
    client = LLMClient(cfg, api_key)
    if client.available or allow_mock_fallback:
        if not client.available:
            mock_cfg = LLMProviderConfig(name=f"{cfg.name}-mock", kind="mock", model="mock")
            return LLMClient(mock_cfg)
        return client
    raise ExternalServiceError(
        f"provider `{cfg.name}` 无可用密钥（环境变量 {cfg.api_key_env} 未设置）；"
        "可改用 mock provider 或配置真实 provider", retryable=False,
    )


def estimate_tokens(text: str) -> int:
    """粗略 token 估算（中英混排），仅用于成本提示。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cjk + max(0, (len(text) - cjk) // 4)
