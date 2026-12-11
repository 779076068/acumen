"""配置加载与路径解析测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from visionagent.kernel.config import load_config
from visionagent.kernel.contracts import PlatformConfig, PortSpec
from visionagent.kernel.errors import ConfigError, InvalidInputError


def test_defaults_and_dirs(tmp_path):
    cfg = load_config(home=tmp_path)
    assert cfg.home == tmp_path.resolve()
    assert cfg.runs_dir == (tmp_path / "runs").resolve()
    assert cfg.workflows_dir == (tmp_path / "config" / "workflows").resolve()
    assert cfg.default_provider == "mock"
    cfg.ensure_dirs()
    assert cfg.runs_dir.is_dir() and cfg.workflows_dir.is_dir()


def test_yaml_and_env_override(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "platform.yaml").write_text(
        "max_workers: 7\ndefault_provider: mock\nruns_dir: custom-runs\n", encoding="utf-8"
    )
    (tmp_path / "config" / "local.yaml").write_text("max_workers: 9\n", encoding="utf-8")
    monkeypatch.setenv("VISIONAGENT_RUNS_DIR", str(tmp_path / "env-runs"))
    cfg = load_config(home=tmp_path)
    assert cfg.max_workers == 9  # local 覆盖 platform
    assert cfg.runs_dir == (tmp_path / "env-runs").resolve()  # env 覆盖文件


def test_provider_config_and_env_key(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "providers.yaml").write_text(
        """
default_provider: fake
providers:
  fake:
    kind: openai
    base_url: http://127.0.0.1:9/v1
    model: m
    api_key_env: FAKE_KEY
""",
        encoding="utf-8",
    )
    cfg = load_config(home=tmp_path)
    assert cfg.default_provider == "fake"
    p = cfg.provider("fake")
    assert p.name == "fake" and p.kind == "openai"
    monkeypatch.setenv("FAKE_KEY", "abc")
    assert p.api_key_env == "FAKE_KEY"
    with pytest.raises(InvalidInputError):
        cfg.provider("nope")


def test_invalid_provider_yaml_raises(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "platform.yaml").write_text(
        "providers:\n  bad:\n    kind: unknown_kind\n", encoding="utf-8"
    )
    with pytest.raises(ConfigError):
        load_config(home=tmp_path)


def test_validate_inputs_fills_defaults():
    cfg = PlatformConfig()
    spec = {
        "a": PortSpec(type="json", required=True),
        "b": PortSpec(type="text", required=False, default="x"),
        "c": PortSpec(type="json", required=False),
    }
    out = cfg.validate_inputs(spec, {"a": 1})
    assert out == {"a": 1, "b": "x", "c": None}
    with pytest.raises(InvalidInputError):
        cfg.validate_inputs(spec, {})
    with pytest.raises(InvalidInputError):
        cfg.validate_inputs(spec, {"a": 1, "zzz": 2})
