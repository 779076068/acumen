"""验证：没有标签的数据集也能「抽样另存 + 体检统计」，只是报警。"""

from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8770"
PID = "p-068e58"
DS = f"projects/{PID}/datasets/mask"


def api(path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw else {}


def main() -> int:
    res = api("/api/runs", {
        "workflow": "mask-demo-sample-validate",
        "inputs": {
            "images": DS + "/images",
            "labels": DS + "/labels",
            "sample_size": 40,
            "dataset_name": "mask-demo",
            "strict": False,
        },
        "params": {"max_images_in_report": 12},
        "project": PID,
    })
    rid = res["run_id"]
    print("run_id:", rid)
    d = {}
    for _ in range(240):
        time.sleep(3)
        d = api(f"/api/runs/{rid}")
        if d.get("status") in ("succeeded", "failed", "cancelled"):
            break
    print("状态:", d.get("status"))
    for s in d.get("steps", []):
        warn = "; ".join((s.get("warnings") or [])[:1])
        print(f"  {s.get('name') or s.get('id')}[{s.get('status')}] {str(s.get('message') or '')[:46]}"
              f"{(' | ' + warn[:60]) if warn else ''}")
    print("错误:", str(d.get("error") or "")[:120])
    ok = d.get("status") == "succeeded"
    print()
    print("[ok] 无标签数据集抽样成功，标签缺失只报警" if ok else "[x] 仍然失败")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
