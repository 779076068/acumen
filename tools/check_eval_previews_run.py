"""跑一次「用训练好的模型评估 val」，截图看结果页的可视化。"""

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
PID = "p-068e58"
RUN = "20261208-135803-wf-vlm-check-pack-split-train-ev-c320"
OUT = Path("docs/shots/v47-eval-previews.png")


def api(path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw else {}


def main() -> int:
    root = Path("runs") / RUN
    ds = (root / "steps/pack/out/datasets/mask-demo-autolabel").resolve()
    model = next((root / "steps/train").rglob("best.pt")).resolve()

    res = api("/api/skills/eval.detect/run", {
        "inputs": {"gt": str(ds), "images": str(ds), "model": str(model)},
        "params": {"iou_threshold": 0.5, "max_previews": 6},
        "project": PID,
    })
    rid = res["run_id"]
    print("run_id:", rid)
    d = {}
    for _ in range(120):
        time.sleep(3)
        d = api(f"/api/runs/{rid}")
        if d.get("status") in ("succeeded", "failed"):
            break
    step = (d.get("steps") or [{}])[0]
    print("状态:", d.get("status"), "|", str(step.get("message") or "")[:90])
    arts = api(f"/api/runs/{rid}/artifacts").get("artifacts") or []
    labels = [a.get("meta", {}).get("label") for a in arts if a.get("is_image")]
    print("图片产物:", labels)
    return 0 if any("预测对比" in str(x) for x in labels) else 1


if __name__ == "__main__":
    raise SystemExit(main())
