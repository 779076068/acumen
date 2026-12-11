"""事件与日志：structured events → events.jsonl + 内存订阅（SSE/TUI）。

设计要点：
    - 事件是唯一对外可观测通道（日志只是事件的一种 type="log"）
    - 追加写、逐行 flush，进程被杀也能留下现场
    - 线程安全（并发步骤共用同一 logger）
"""

from __future__ import annotations

import json
import os
import sys
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

Observer = Callable[[dict[str, Any]], None]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class EventLogger:
    def __init__(
        self,
        run_dir: str | Path | None = None,
        run_id: str = "",
        echo: bool = False,
        observers: list[Observer] | None = None,
    ):
        self.run_id = run_id
        self.run_dir = Path(run_dir) if run_dir else None
        self.echo = echo
        self._lock = threading.RLock()
        self._observers: list[Observer] = list(observers or [])
        self._buffer: list[dict[str, Any]] = []
        self._seq = 0
        self._events_path = self.run_dir / "events.jsonl" if self.run_dir else None
        self._log_path = self.run_dir / "run.log" if self.run_dir else None
        if self.run_dir:
            self.run_dir.mkdir(parents=True, exist_ok=True)

    # -- 订阅 -------------------------------------------------------------
    def subscribe(self, fn: Observer) -> None:
        with self._lock:
            self._observers.append(fn)

    def unsubscribe(self, fn: Observer) -> None:
        with self._lock:
            if fn in self._observers:
                self._observers.remove(fn)

    @property
    def events(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._buffer)

    # -- 写事件 -----------------------------------------------------------
    def emit(self, type: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            event = {
                "seq": self._seq,
                "ts": _now(),
                "type": type,
                "run_id": self.run_id,
                **fields,
            }
            self._buffer.append(event)
            if len(self._buffer) > 20000:
                self._buffer = self._buffer[-10000:]
            if self._events_path:
                try:
                    with open(self._events_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
                except OSError:
                    pass
            observers = list(self._observers)
        if self.echo:
            self._print(event)
        for fn in observers:
            try:
                fn(event)
            except Exception:  # 观察者异常不能影响主流程
                pass
        return event

    def _print(self, event: dict[str, Any]) -> None:
        t = event["type"]
        step = event.get("step_id")
        prefix = f"[{event['ts'][11:19]}]"
        if step:
            prefix += f" [{step}]"
        msg = event.get("message") or t
        try:
            sys.stderr.write(f"{prefix} {msg}\n")
        except Exception:
            pass

    # -- 人类可读日志 ------------------------------------------------------
    def log(self, level: str, message: str, **fields: Any) -> None:
        line = f"{_now()} {level.upper():5s} {message}"
        if self._log_path:
            with self._lock:
                try:
                    with open(self._log_path, "a", encoding="utf-8") as f:
                        f.write(line + "\n")
                except OSError:
                    pass
        self.emit("log", level=level, message=message, **fields)

    def info(self, message: str, **fields: Any) -> None:
        self.log("info", message, **fields)

    def warn(self, message: str, **fields: Any) -> None:
        self.log("warning", message, **fields)

    def error(self, message: str, **fields: Any) -> None:
        self.log("error", message, **fields)

    def debug(self, message: str, **fields: Any) -> None:
        if os.environ.get("VISIONAGENT_DEBUG"):
            self.log("debug", message, **fields)

    def exception(self, message: str, exc: BaseException | None = None) -> None:
        if exc is not None:
            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        elif sys.exc_info()[0] is not None:
            tb = traceback.format_exc()
        else:
            tb = ""
        self.log("error", message, traceback=tb[-4000:])

    def close(self) -> None:
        with self._lock:
            self._observers.clear()
