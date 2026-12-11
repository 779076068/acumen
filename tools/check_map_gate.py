"""端到端：设一个够不到的 mAP 合格线，看界面是不是真的报警。"""

from __future__ import annotations

import asyncio
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v40-map-gate.png")


def api(path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw else {}


def main() -> int:
    ds = "projects/p-cce8a3/datasets/demo-dataset"
    res = api("/api/skills/eval.detect/run", {
        "inputs": {"gt": ds + "/labels", "images": ds + "/images",
                   "model": str(Path("data/models/yolo26s.pt").resolve())},
        "params": {"min_map50": 0.99, "on_low_map": "warn", "backend": "mock"},
        "project": "p-cce8a3",
    })
    rid = res["run_id"]
    print("run_id:", rid)
    for _ in range(60):
        time.sleep(2)
        d = api(f"/api/runs/{rid}")
        if d.get("status") in ("succeeded", "failed", "cancelled"):
            break
    step = (d.get("steps") or [{}])[0]
    print("状态:", d.get("status"))
    print("步骤消息:", str(step.get("message") or "")[:160])
    print("警告:", [w for w in (step.get("warnings") or []) if "门禁" in w][:2])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
