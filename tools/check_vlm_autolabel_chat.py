"""复现：让助手给 mask-demo 做 VLM 批量标注，看它到底返回了什么动作。"""

from __future__ import annotations

import json
import sys
import urllib.request

BASE = "http://127.0.0.1:8770"


def chat(msg: str, project: str, allow_run: bool):
    data = json.dumps({"message": msg, "project": project, "allow_run": allow_run}).encode()
    req = urllib.request.Request(BASE + "/api/agent/chat", data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    msg = "使用yolo的vlm-4b模型对mask-demo进行批量标注并更新数据集"
    for allow in (False, True):
        out = chat(msg, "p-068e58", allow)
        print(f"--- allow_run={allow}")
        print("reply:", str(out.get("reply"))[:80].replace("\n", " "))
        for act in out.get("actions") or []:
            print("  action:", json.dumps({k: v for k, v in act.items()
                                           if k not in ("yaml", "data")},
                                          ensure_ascii=False)[:320])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
