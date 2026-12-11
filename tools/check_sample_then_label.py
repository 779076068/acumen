"""复现：只要求「抽 40 张 + VLM 标注 + 另存」，看助手怎么编排。"""

from __future__ import annotations

import json
import urllib.request

BASE = "http://127.0.0.1:8770"
MSG = ("从mask数据集中随机抽取40张图片，并且使用yolo的vlm-4b对这40张图片进行标注，"
       "然后另存为mask-demo数据集")


def chat(msg: str, project: str, allow_run: bool):
    data = json.dumps({"message": msg, "project": project, "allow_run": allow_run}).encode()
    req = urllib.request.Request(BASE + "/api/agent/chat", data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=240) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    out = chat(MSG, "p-068e58", False)
    print("reply:", str(out.get("reply"))[:180].replace("\n", " "))
    for act in out.get("actions") or []:
        slim = {k: v for k, v in act.items()
                if k in ("type", "workflow", "dataset", "model", "save_as", "steps", "name", "run_id")}
        print("action:", json.dumps(slim, ensure_ascii=False)[:400])
        if act.get("yaml"):
            print(act["yaml"][:900])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
