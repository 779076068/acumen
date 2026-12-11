"""验证：训练管线现在自带评估，结果页能出 PR 曲线等图。"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8770"
PID = "p-cce8a3"
MSG = "用 yolo26s 对 demo-dataset 做 8比2 划分，输入尺寸 320，训练一个 epoch"


def api(path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw else {}


def main() -> int:
    res = api("/api/agent/chat", {"message": MSG, "project": PID, "allow_run": True})
    act = (res.get("actions") or [{}])[0]
    rid = str(act.get("run_id") or "")
    print("steps:", act.get("steps"))
    print("run_id:", rid)
    if not rid:
        print("没启动:", str(res.get("reply"))[:200])
        return 1

    d = {}
    for _ in range(300):
        time.sleep(5)
        d = api(f"/api/runs/{rid}")
        if d.get("status") in ("succeeded", "failed", "cancelled"):
            break
    print("状态:", d.get("status"))
    for s in d.get("steps", []):
        print(f"  {s.get('name')}[{s.get('status')}] {s.get('duration_s')}s")

    arts = api(f"/api/runs/{rid}/artifacts").get("artifacts") or []
    plots = [a for a in arts if a.get("is_image")]
    print("图片产物:", [a.get("meta", {}).get("label") or a["path"] for a in plots])
    ok = d.get("status") == "succeeded" and len(plots) >= 2
    print()
    print("[ok] 管线自带评估，PR 曲线等图已产出" if ok else "[x] 仍然没有图")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
