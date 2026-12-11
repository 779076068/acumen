"""验证红点在被点开「运行监控」后消失。"""

from __future__ import annotations

import asyncio
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"


def api(path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw else {}


DOT = """(() => {
  const d = document.getElementById('nav-runs-dot');
  return d && !d.hidden ? (d.title || 'dot') : '';
})()"""


async def main() -> int:
    b = Browser(width=1400, height=900, port=9822)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("""(() => {
          const p = document.querySelector('[data-id="p-cce8a3"]') || document.querySelector('[data-action="project-open"]');
          if (p) p.click();
          return true;
        })()""")
        await asyncio.sleep(3.0)

        api("/api/skills/dataset.stats/run", {
            "inputs": {"dataset": "projects/p-cce8a3/datasets/demo-dataset"},
            "project": "p-cce8a3",
        })

        shown = ''
        for _ in range(10):
            await asyncio.sleep(2.5)
            shown = await b.eval(DOT)
            if shown:
                break
        print("1) 红点出现：", shown or "没出现")
        if not shown:
            return 1

        print("2) 点「运行监控」")
        await b.eval("""(() => {
          const btn = document.querySelector('.nav-btn[data-view="runs"]');
          if (btn) btn.click();
          return true;
        })()""")
        await asyncio.sleep(1.5)
        after = await b.eval(DOT)
        print("   点开后：", after or "已清除")
        print("[ok] 红点会被清掉" if not after else "[x] 红点没清掉")
        return 0 if not after else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
