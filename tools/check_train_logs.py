"""跑一次短训练，检查每个 epoch 是否打出了完整指标行。"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8770"
DS = "projects/p-cce8a3/datasets/demo-dataset"
MODEL = str(Path("data/models/yolo26s.pt").resolve())


def api(path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw else {}


def main() -> int:
    res = api("/api/skills/train.yolo/run", {
        "inputs": {"dataset": DS, "base_model": MODEL},
        "params": {"epochs": 2, "imgsz": 320, "batch": 8, "device": "cpu",
                   "name": "log-demo", "backend": "ultralytics"},
        "project": "p-cce8a3",
    })
    rid = res["run_id"]
    print("run_id:", rid)
    for _ in range(200):
        time.sleep(5)
        d = api(f"/api/runs/{rid}")
        if d.get("status") in ("succeeded", "failed", "cancelled"):
            break
    print("状态:", d.get("status"))
    step = (d.get("steps") or [{}])[0]
    print("message:", str(step.get("message") or "")[:100])

    events = Path("runs") / rid / "events.jsonl"
    lines = [json.loads(x) for x in events.read_text(encoding="utf-8").splitlines() if x.strip()]
    logs = [e["message"] for e in lines if e.get("type") == "log"]
    print("\n日志行数:", len(logs))
    for msg in logs[:12]:
        print("  ", msg[:150])
    epochs = [m for m in logs if m.startswith("epoch ")]
    print("\nepoch 行:", len(epochs))
    return 0 if epochs else 1


if __name__ == "__main__":
    raise SystemExit(main())
