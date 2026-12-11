"""验证：换数据集/改参数再跑，复用同一个工作流，不再堆 -v2/-v3。"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8770"
PID = "p-cce8a3"
WF_DIR = Path("config/workflows")


def api(path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw else {}


def chat(msg: str):
    return api("/api/agent/chat", {"message": msg, "project": PID, "allow_run": False})


def main() -> int:
    before = {p.name for p in WF_DIR.glob("*.yaml")}
    msgs = [
        "用 yolo26s 对 demo-dataset 做 8比2 划分，输入尺寸 320，训练一个 epoch，导出 onnx 保存到项目模型",
        "用 yolo26s 对 demo-dataset 做 9比1 划分，输入尺寸 640，训练 3 个 epoch，导出 onnx 保存到项目模型",
    ]
    names = []
    for msg in msgs:
        r = chat(msg)
        act = (r.get("actions") or [{}])[0]
        names.append(act.get("workflow"))
        print("workflow:", act.get("workflow"), "| steps:", act.get("steps"))

    after = {p.name for p in WF_DIR.glob("*.yaml")}
    added = sorted(after - before)
    print()
    print("新增工作流文件:", added or "（无）")
    print("两次用的是同一个名字:", len(set(names)) == 1, names)
    ok = len(set(names)) == 1 and len(added) <= 1
    print("[ok] 同一套技能只生成一个工作流" if ok else "[x] 还在重复生成")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
