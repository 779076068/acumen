"""复现：一句话里同时要求「VLM 标注 + 训练 + 评估 + 导出」。"""

from __future__ import annotations

import json
import sys
import urllib.request

BASE = "http://127.0.0.1:8770"
MSG = ("用yolo的vlm-4b模型对mask-demo数据集进行批量标注并保存标签文件，"
       "再使用yolo26s按8：2分训练20个epoch并评估然后导出成onnx格式")


def chat(msg: str, project: str, allow_run: bool):
    data = json.dumps({"message": msg, "project": project, "allow_run": allow_run}).encode()
    req = urllib.request.Request(BASE + "/api/agent/chat", data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=240) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    out = chat(MSG, "p-068e58", False)
    print("reply:", str(out.get("reply"))[:200].replace("\n", " "))
    for act in out.get("actions") or []:
        slim = {k: v for k, v in act.items() if k in
                ("type", "workflow", "run_id", "dataset", "model", "save_as", "reply", "steps", "name")}
        print("action:", json.dumps(slim, ensure_ascii=False)[:400])
        if act.get("yaml"):
            print("---- YAML ----")
            print(act["yaml"][:1200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
