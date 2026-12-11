"""平台配置加载：默认值 ← config/platform.yaml ← config/local.yaml ← 环境变量。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from .contracts import LLMProviderConfig, PlatformConfig
from .errors import ConfigError

ENV_PREFIX = "VISIONAGENT_"
_PROVIDER_KEYS = {"name", "kind", "base_url", "model", "vision_model", "api_key_env",
                  "temperature", "max_tokens", "timeout_s", "max_retries", "extra"}


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:  # pragma: no cover - 明确报错优于静默
        raise ConfigError(f"配置文件 {path} 解析失败：{exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件 {path} 顶层必须是 mapping")
    return data


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _providers_from(raw: Any) -> dict[str, LLMProviderConfig]:
    if not raw:
        return {}
    if isinstance(raw, list):
        items = {p.get("name", f"p{i}"): p for i, p in enumerate(raw) if isinstance(p, dict)}
    elif isinstance(raw, dict):
        items = {}
        for name, cfg in raw.items():
            cfg = dict(cfg or {})
            cfg.setdefault("name", name)
            items[name] = cfg
    else:
        raise ConfigError("providers 必须是 list 或 mapping")
    out: dict[str, LLMProviderConfig] = {}
    for name, cfg in items.items():
        cfg = {k: v for k, v in cfg.items() if k in _PROVIDER_KEYS}
        cfg["name"] = cfg.get("name") or name
        try:
            out[name] = LLMProviderConfig(**cfg)
        except Exception as exc:
            raise ConfigError(f"provider `{name}` 配置非法：{exc}") from exc
    return out


def load_config(
    home: str | Path | None = None,
    config_file: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> PlatformConfig:
    home_path = Path(
        home or os.environ.get(f"{ENV_PREFIX}HOME") or Path.cwd()
    ).expanduser().resolve()

    data: dict[str, Any] = {}
    candidates: list[Path] = []
    if config_file:
        candidates.append(Path(config_file).expanduser())
    else:
        # 后合并者优先：local.yaml 是"本机覆盖层"，优先级最高
        candidates.append(home_path / "config" / "platform.yaml")
        candidates.append(home_path / "config" / "providers.yaml")
        candidates.append(home_path / "config" / "local.yaml")
    for c in candidates:
        data = _deep_merge(data, _read_yaml(c))

    data = _deep_merge(data, overrides or {})

    providers = _providers_from(data.pop("providers", {}))
    provider_keys = {str(k): str(v) for k, v in (data.pop("provider_keys", {}) or {}).items() if v}
    provider_key_envs = {
        str(k): str(v) for k, v in (data.pop("provider_key_envs", {}) or {}).items() if v
    }

    env_map = {
        "runs_dir": f"{ENV_PREFIX}RUNS_DIR",
        "data_dir": f"{ENV_PREFIX}DATA_DIR",
        "cache_dir": f"{ENV_PREFIX}CACHE_DIR",
        "tmp_dir": f"{ENV_PREFIX}TMP_DIR",
        "workflows_dir": f"{ENV_PREFIX}WORKFLOWS_DIR",
        "max_workers": f"{ENV_PREFIX}MAX_WORKERS",
        "log_level": f"{ENV_PREFIX}LOG_LEVEL",
        "default_provider": f"{ENV_PREFIX}PROVIDER",
    }
    for key, env in env_map.items():
        if env in os.environ:
            data[key] = os.environ[env]
    if data.get("max_workers") is not None:
        try:
            data["max_workers"] = int(data["max_workers"])
        except (TypeError, ValueError):
            raise ConfigError(f"max_workers 必须是整数：{data['max_workers']!r}")

    allowed = list(data.get("allowed_roots") or [])
    if os.environ.get(f"{ENV_PREFIX}ALLOWED_ROOTS"):
        allowed += [p for p in os.environ[f"{ENV_PREFIX}ALLOWED_ROOTS"].split(os.pathsep) if p]
    data["allowed_roots"] = allowed

    # 认证开关：平台默认开启；VISIONAGENT_AUTH=off 可关（测试与内网演示用）
    auth_env = os.environ.get(f"{ENV_PREFIX}AUTH")
    if auth_env is not None:
        data["auth_enabled"] = auth_env.strip().lower() not in ("off", "0", "false", "no", "")
    elif isinstance(data.get("auth"), dict) and "enabled" in data["auth"]:
        data["auth_enabled"] = bool(data["auth"]["enabled"])

    data.pop("home", None)
    # 兼容旧写法：local.yaml 里的 ultralytics_api_key 读进 vlm_key
    legacy_vlm_key = data.pop("ultralytics_api_key", None)
    cfg = PlatformConfig(home=home_path, **{k: v for k, v in data.items() if k in PlatformConfig.model_fields})
    cfg.providers = providers
    cfg.provider_keys = provider_keys
    cfg.provider_key_envs = provider_key_envs
    # 允许用环境变量临时覆盖某个 provider 的密钥（VISIONAGENT_KEY_<NAME>）
    for name in providers:
        env_name = f"{ENV_PREFIX}KEY_{name.upper().replace('-', '_')}"
        if os.environ.get(env_name):
            cfg.provider_keys[name] = os.environ[env_name].strip()

    # 托管 VLM 密钥：环境变量优先，其次 local.yaml 的 ultralytics_api_key
    if legacy_vlm_key and not cfg.vlm_key:
        cfg.vlm_key = str(legacy_vlm_key).strip()
    if os.environ.get("ULTRALYTICS_API_KEY"):
        cfg.vlm_key = os.environ["ULTRALYTICS_API_KEY"].strip()
    if os.environ.get(f"{ENV_PREFIX}VLM_ENDPOINT"):
        cfg.vlm_endpoint = os.environ[f"{ENV_PREFIX}VLM_ENDPOINT"].strip()
    if os.environ.get(f"{ENV_PREFIX}VLM_MODEL"):
        cfg.vlm_model = os.environ[f"{ENV_PREFIX}VLM_MODEL"].strip()

    cfg.resolve_paths()
    return cfg


_cached: PlatformConfig | None = None


def get_config(reload: bool = False) -> PlatformConfig:
    """进程内默认配置（CLI/服务/测试可显式传 home 覆盖）。"""
    global _cached
    if _cached is None or reload:
        _cached = load_config()
    return _cached


# --------------------------------------------------------------------------- #
# 写回配置（控制台「模型配置」用）
# --------------------------------------------------------------------------- #
def providers_path(home: str | Path) -> Path:
    return Path(home) / "config" / "providers.yaml"


def local_path(home: str | Path) -> Path:
    return Path(home) / "config" / "local.yaml"


def _write_yaml_atomic(path: Path, data: dict[str, Any], header: str = "") -> None:
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    if not data:
        # 内容清空时直接删除文件，避免残留旧密钥
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            if header:
                f.write(header)
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


_PROVIDERS_HEADER = (
    "# 由 VisionAgent 控制台「模型配置」维护；这里只放连接信息，绝不放密钥\n"
    "# 密钥写在 config/local.yaml（已在 .gitignore 中）或对应环境变量\n"
)
_LOCAL_HEADER = (
    "# 本机私有覆盖层：包含 API 密钥，已在 .gitignore 中，请勿提交/外传\n"
)


def save_provider(
    home: str | Path,
    provider: "LLMProviderConfig",
    api_key: str | None = None,
    *,
    set_default: bool = False,
    clear_key: bool = False,
) -> PlatformConfig:
    """新增/更新一个 provider；密钥单独写入 local.yaml（不入库）。"""
    from .contracts import LLMProviderConfig

    home = Path(home)
    cfg_file = providers_path(home)
    data = _read_yaml(cfg_file) or {}
    providers = dict(data.get("providers") or {})
    payload = provider.model_dump(exclude_none=True)
    payload.pop("name", None)
    providers[provider.name] = payload
    data["providers"] = providers
    _write_yaml_atomic(cfg_file, data, _PROVIDERS_HEADER)

    local = _read_yaml(local_path(home)) or {}
    keys = dict(local.get("provider_keys") or {})
    if clear_key:
        keys.pop(provider.name, None)
    elif api_key is not None and api_key.strip():
        keys[provider.name] = api_key.strip()
    if keys:
        local["provider_keys"] = keys
    else:
        local.pop("provider_keys", None)
    if set_default:
        local["default_provider"] = provider.name
    _write_yaml_atomic(local_path(home), local, _LOCAL_HEADER)
    return load_config(home=home)


def delete_provider(home: str | Path, name: str) -> PlatformConfig:
    home = Path(home)
    cfg_file = providers_path(home)
    data = _read_yaml(cfg_file) or {}
    providers = dict(data.get("providers") or {})
    providers.pop(name, None)
    data["providers"] = providers
    _write_yaml_atomic(cfg_file, data, _PROVIDERS_HEADER)

    local = _read_yaml(local_path(home)) or {}
    keys = dict(local.get("provider_keys") or {})
    keys.pop(name, None)
    if keys:
        local["provider_keys"] = keys
    else:
        local.pop("provider_keys", None)
    if local.get("default_provider") == name:
        local.pop("default_provider", None)
    _write_yaml_atomic(local_path(home), local, _LOCAL_HEADER)
    return load_config(home=home)


def set_default_provider(home: str | Path, name: str) -> PlatformConfig:
    home = Path(home)
    local = _read_yaml(local_path(home)) or {}
    local["default_provider"] = name
    _write_yaml_atomic(local_path(home), local, _LOCAL_HEADER)
    return load_config(home=home)


def save_vlm_settings(
    home: str | Path,
    *,
    endpoint: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    clear_key: bool = False,
) -> PlatformConfig:
    """写入托管 VLM 配置；密钥只落 config/local.yaml，其它项写 providers.yaml 之外的覆盖层。

    与 provider 一致的约定：密钥永远不进 providers.yaml，也不会被接口回传。
    """
    home = Path(home)
    local = _read_yaml(local_path(home)) or {}

    if endpoint is not None:
        value = endpoint.strip()
        if value:
            local["vlm_endpoint"] = value
        else:
            local.pop("vlm_endpoint", None)
    if model is not None:
        value = model.strip()
        if value:
            local["vlm_model"] = value
        else:
            local.pop("vlm_model", None)

    if clear_key:
        local.pop("ultralytics_api_key", None)
    elif api_key is not None and api_key.strip():
        local["ultralytics_api_key"] = api_key.strip()

    _write_yaml_atomic(local_path(home), local, _LOCAL_HEADER)
    return load_config(home=home)


def vlm_key_source(home: str | Path) -> str:
    """密钥来源，供界面提示：env / local / none。"""
    if os.environ.get("ULTRALYTICS_API_KEY"):
        return "env"
    local = _read_yaml(local_path(home)) or {}
    if str(local.get("ultralytics_api_key") or "").strip():
        return "local"
    return "none"
