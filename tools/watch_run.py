"""盯一下 VLM 自动标注运行，看它是否真的在干活。"""

from __future__ import annotations

import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8770"
RID = sys.argv[1] if len(sys.argv) > 1 else ""


def api(path: str):
    with urllib.request.urlopen(BASE + path, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    for _ in range(80):
        d = api(f"/api/runs/{RID}")
        st = d.get("status")
        steps = ", ".join(f"{s.get('name') or s.get('id')}[{s.get('status')}]"
                          for s in d.get("steps", []))
        print(f"{st}: {steps}")
        if st in ("succeeded", "failed", "cancelled"):
            for s in d.get("steps", []):
                print("  ", s.get("name") or s.get("id"), "→", str(s.get("message") or "")[:70])
            print("error:", str(d.get("error") or "")[:160])
            return 0 if st == "succeeded" else 1
        time.sleep(8)
    print("还在跑")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
