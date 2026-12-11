"""SkillContext：Skill 能看到的全部环境（路径、日志、产物、配置、取消信号）。"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from .artifacts import sha256_bytes, sha256_file, tree_digest
from .contracts import Artifact, LLMProviderConfig, PlatformConfig
from .errors import ArtifactError, CancelledError
from .log import EventLogger

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _safe(name: str) -> str:
    cleaned = _SAFE_NAME.sub("_", name)[:80].strip(".")
    if not cleaned or cleaned in (".", ".."):
        return "x"
    return cleaned


def env_snapshot() -> dict[str, Any]:
    """运行环境快照：用于复现与排障，不含密钥。"""
    snap: dict[str, Any] = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cwd": os.getcwd(),
    }
    for mod in ("torch", "ultralytics", "cv2", "numpy", "onnxruntime", "PIL", "transformers"):
        try:
            m = __import__(mod)
            snap[mod] = getattr(m, "__version__", "?")
        except Exception:
            snap[mod] = None
    try:
        import torch  # noqa: F401

        snap["cuda"] = bool(torch.cuda.is_available())
        if snap["cuda"]:
            snap["cuda_devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        snap["cuda"] = False
    try:
        import subprocess

        snap["git_commit"] = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=3,
            cwd=str(Path.cwd()),
        ).stdout.strip() or None
    except Exception:
        snap["git_commit"] = None
    return snap


class SkillContext:
    """一次步骤执行的上下文。线程安全性：每个步骤一个实例，不跨线程复用。"""

    def __init__(
        self,
        run_id: str,
        run_dir: str | Path,
        config: PlatformConfig,
        logger: EventLogger,
        step_id: str = "step",
        attempt: int = 1,
        cancel_event: threading.Event | None = None,
        extra_scope: dict[str, Any] | None = None,
    ):
        self.run_id = run_id
        self.run_dir = Path(run_dir)
        self.config = config
        self.logger = logger
        self.step_id = step_id
        self.attempt = attempt
        self.cancel_event = cancel_event
        self.extra_scope = extra_scope or {}
        self._artifacts: dict[str, Artifact] = {}
        self._lock = threading.RLock()
        self._counter = 0

    # -- 路径 -------------------------------------------------------------
    def step_dir(self) -> Path:
        p = self.run_dir / "steps" / _safe(self.step_id)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def out_dir(self, name: str = "") -> Path:
        p = self.step_dir() / "out"
        if name:
            p = p / _safe(name)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def workdir(self) -> Path:
        p = self.run_dir / "tmp" / _safe(self.step_id)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def model_cache(self) -> Path:
        p = Path(self.config.cache_dir or (self.run_dir / "tmp")) / "models"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def as_path(self, value: Any) -> Path:
        from .artifacts import as_path

        return as_path(value)

    # -- 产物 -------------------------------------------------------------
    def save_artifact(
        self,
        path: str | Path,
        kind: str,
        meta: dict[str, Any] | None = None,
        name: str | None = None,
    ) -> Artifact:
        p = Path(path)
        if not p.is_absolute():
            p = self.step_dir() / p
        p = p.resolve()
        if not p.exists():
            raise ArtifactError(f"产物不存在：{p}")
        run_dir = self.run_dir.resolve()
        try:
            rel = p.relative_to(run_dir).as_posix()
        except ValueError:
            raise ArtifactError(f"产物越界：{p} 不在运行目录 {run_dir} 内（请写到 ctx.step_dir()）")

        if p.is_dir():
            digest, files, size = tree_digest(p)
            meta = {**(meta or {}), "files": files, "is_dir": True}
        else:
            digest = sha256_file(p)
            size = p.stat().st_size
            meta = {**(meta or {}), "is_dir": False}
        if name:
            meta.setdefault("name", name)

        with self._lock:
            existing = self._artifacts.get(rel)
            if existing and existing.sha256 == digest:
                return existing
            art_id = f"art-{sha256_bytes((self.run_id + rel).encode())[:10]}"
            art = Artifact(
                id=art_id,
                kind=kind,
                path=rel,
                root=str(run_dir),
                sha256=digest,
                size=size,
                meta=meta,
                run_id=self.run_id,
                step_id=self.step_id,
            )
            self._artifacts[rel] = art
            self._append_index(art)
        self.emit("artifact.created", artifact=art.model_dump(), step_id=self.step_id)
        return art

    def _append_index(self, art: Artifact) -> None:
        try:
            with open(self.run_dir / "artifacts.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(art.model_dump(), ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _safe_out_path(self, name: str) -> Path:
        base = self.out_dir().resolve()
        p = (base / name).resolve()
        if not p.is_relative_to(base) or p == base:
            raise ArtifactError(f"产物路径越界：{name} 不在步骤输出目录 {base} 内")
        return p

    def save_json(self, name: str, obj: Any, kind: str = "json") -> Artifact:
        p = self._safe_out_path(name if name.endswith(".json") else name + ".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return self.save_artifact(p, kind=kind)

    def save_text(self, name: str, text: str, kind: str = "text") -> Artifact:
        p = self._safe_out_path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return self.save_artifact(p, kind=kind)

    def artifacts(self) -> list[Artifact]:
        with self._lock:
            return list(self._artifacts.values())

    # -- 日志/事件 ---------------------------------------------------------
    def emit(self, type: str, **fields: Any) -> None:
        if "step_id" not in fields:
            fields["step_id"] = self.step_id
        self.logger.emit(type, **fields)

    def info(self, msg: str, **fields: Any) -> None:
        self.logger.log("info", msg, step_id=self.step_id, **fields)

    def warn(self, msg: str, **fields: Any) -> None:
        self.logger.log("warning", msg, step_id=self.step_id, **fields)

    def error(self, msg: str, **fields: Any) -> None:
        self.logger.log("error", msg, step_id=self.step_id, **fields)

    def debug(self, msg: str, **fields: Any) -> None:
        self.logger.debug(msg, step_id=self.step_id, **fields)

    def progress(self, done: int, total: int, message: str = "") -> None:
        self.emit("progress", done=done, total=total, message=message,
                  percent=round(done / total * 100, 1) if total else 0.0)

    # -- 控制 -------------------------------------------------------------
    def check_cancel(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise CancelledError("运行已被取消")

    @property
    def cancelled(self) -> bool:
        return bool(self.cancel_event is not None and self.cancel_event.is_set())

    # -- 配置/密钥 ---------------------------------------------------------
    def get_secret(self, name: str) -> str | None:
        return os.environ.get(name)

    def provider(self, name: str | None = None) -> LLMProviderConfig:
        return self.config.provider(name)

    def provider_key(self, provider: LLMProviderConfig) -> str | None:
        """密钥来源：控制台保存的本地密钥 > 环境变量（见 PlatformConfig.resolve_api_key）。"""
        return self.config.resolve_api_key(provider)

    # -- 便捷 -------------------------------------------------------------
    def unique_id(self) -> str:
        with self._lock:
            self._counter += 1
            return f"{self.step_id}-{self._counter}-{uuid.uuid4().hex[:4]}"

    def reset_workdir(self) -> Path:
        wd = self.run_dir / "tmp" / _safe(self.step_id)
        if wd.exists():
            shutil.rmtree(wd, ignore_errors=True)
        wd.mkdir(parents=True, exist_ok=True)
        return wd

    def __repr__(self) -> str:  # pragma: no cover
        return f"<SkillContext run={self.run_id} step={self.step_id}>"
