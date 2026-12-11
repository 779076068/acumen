"""截图：侧栏收起时，蓝点缩成图标右下角的小点，不挤图标。"""

from __future__ import annotations

import asyncio
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v52-running-blue-dot-collapsed.png")


def start_slow_run() -> str:
    model = str(Path("data/models/yolo26s.pt").resolve())
    body = {
        "inputs": {"dataset": "projects/p-cce8a3/datasets/demo-dataset", "base_model": model},
        "params": {"epochs": 2, "imgsz": 320, "batch": 8, "device": "cpu",
                   "name": "dot-demo2", "backend": "ultralytics"},
        "project": "p-cce8a3",
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(BASE + "/api/skills/train.yolo/run", data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode())["run_id"]


async def main() -> int:
    rid = start_slow_run()
    print("run_id:", rid)
    b = Browser(width=1400, height=900, port=9992)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("""(() => {
          const p = [...document.querySelectorAll('[data-action="project-open"]')]
            .find(x => (x.textContent || '').includes('示例工件'));
          if (p) p.click();
          return Boolean(p);
        })()""")
        await asyncio.sleep(3.0)
        # 收起侧栏
        await b.eval("""(() => {
          const btn = document.querySelector('[data-action="sidebar-toggle"]') ||
                      document.querySelector('.sidebar-toggle') ||
                      document.querySelector('[data-action="toggle-sidebar"]');
          if (btn) { btn.click(); return true; }
          document.body.classList.add('sidebar-collapsed');
          return 'class';
        })()""")
        await asyncio.sleep(9)

        info = await b.eval("""(() => {
          const live = document.getElementById('nav-runs-live');
          const box = live ? live.getBoundingClientRect() : null;
          return {
            collapsed: document.body.classList.contains('sidebar-collapsed'),
            hidden: live ? live.hidden : null,
            w: box ? Math.round(box.width) : null,
            h: box ? Math.round(box.height) : null,
          };
        })()""")
        print("收起态:", info)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("[ok]", OUT)
        return 0 if info.get("hidden") is False else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
