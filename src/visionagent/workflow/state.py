"""运行状态持久化：run.json / steps/<id>/state.json / outputs.json（原子写）。"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from ..kernel.contracts import Artifact, RunRecord, StepRecord


def atomic_write_json(path: str | Path, data: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=p.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        # Windows 并发读取 run.json/state.json 时 os.replace 偶发 PermissionError，短退避重试
        for attempt in range(5):
            try:
                os.replace(tmp, p)
                break
            except PermissionError:
                if attempt >= 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
    return p


def _restore_artifacts(obj: Any) -> Any:
    """把 JSON 还原成 Artifact（下游 as_path 才能拿到 root）。"""
    if isinstance(obj, dict):
        if {"id", "kind", "path"} <= set(obj) and "sha256" in obj:
            try:
                return Artifact(**obj)
            except Exception:
                return obj
        return {k: _restore_artifacts(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_restore_artifacts(v) for v in obj]
    return obj


class RunStore:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)

    def ensure(self) -> "RunStore":
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "steps").mkdir(exist_ok=True)
        return self

    # -- run --------------------------------------------------------------
    @property
    def run_file(self) -> Path:
        return self.run_dir / "run.json"

    def save_run(self, record: RunRecord) -> Path:
        return atomic_write_json(self.run_file, record.model_dump())

    def load_run(self) -> RunRecord | None:
        if not self.run_file.exists():
            return None
        try:
            return RunRecord(**json.loads(self.run_file.read_text(encoding="utf-8")))
        except Exception:
            return None

    # -- steps ------------------------------------------------------------
    def step_dir(self, step_id: str) -> Path:
        from ..kernel.context import _safe

        p = self.run_dir / "steps" / _safe(step_id)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def save_step(self, record: StepRecord) -> Path:
        return atomic_write_json(self.step_dir(record.id) / "state.json", record.model_dump())

    def load_steps(self) -> dict[str, StepRecord]:
        out: dict[str, StepRecord] = {}
        steps_dir = self.run_dir / "steps"
        if not steps_dir.exists():
            return out
        for d in steps_dir.iterdir():
            f = d / "state.json"
            if not f.is_file():
                continue
            try:
                rec = StepRecord(**json.loads(f.read_text(encoding="utf-8")))
            except Exception:
                continue
            rec.outputs = _restore_artifacts(rec.outputs)
            out[rec.id] = rec
        return out

    # -- outputs ----------------------------------------------------------
    def save_outputs(self, outputs: dict[str, Any]) -> Path:
        return atomic_write_json(self.run_dir / "outputs.json", outputs)

    def load_outputs(self) -> dict[str, Any]:
        f = self.run_dir / "outputs.json"
        if not f.exists():
            return {}
        try:
            return _restore_artifacts(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            return {}
