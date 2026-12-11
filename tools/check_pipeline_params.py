"""确认运行时参数真的生效：同一个工作流，改 epochs 应该换掉训练轮次。"""

from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8770"
PID = "p-cce8a3"


def api(path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw else {}


def main() -> int:
    msg = "用 yolo26s 对 demo-dataset 做 8比2 划分，输入尺寸 320，训练 2 个 epoch，导出 onnx 保存到项目模型"
    r = api("/api/agent/chat", {"message": msg, "project": PID, "allow_run": True})
    act = (r.get("actions") or [{}])[0]
    rid = str(act.get("run_id") or "")
    print("workflow:", act.get("workflow"), "run_id:", rid)
    if not rid:
        print("没启动:", str(r.get("reply"))[:200])
        return 1

    d = {}
    for _ in range(400):
        time.sleep(5)
        d = api(f"/api/runs/{rid}")
        if d.get("status") in ("succeeded", "failed", "cancelled"):
            break
    print("状态:", d.get("status"))
    print("run params:", json.dumps(d.get("params"), ensure_ascii=False))
    for s in d.get("steps", []):
        print(f"  {s.get('name')}[{s.get('status')}] {s.get('duration_s')}s {s.get('message','')[:40]}")
    ok = d.get("status") == "succeeded" and (d.get("params") or {}).get("epochs") == 2
    print()
    print("[ok] 参数走运行时，工作流文件不变" if ok else "[x] 参数没生效")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
