"""收起导航时：图标对齐 + 蓝点仍在图标右下角。"""

from __future__ import annotations

import asyncio
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v53-collapsed-dot-aligned.png")


def start_slow_run() -> str:
    model = str(Path("data/models/yolo26s.pt").resolve())
    body = {
        "inputs": {"dataset": "projects/p-cce8a3/datasets/demo-dataset", "base_model": model},
        "params": {"epochs": 3, "imgsz": 320, "batch": 8, "device": "cpu",
                   "name": "align-demo", "backend": "ultralytics"},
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
    b = Browser(width=1400, height=900, port=9987)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("""(() => {
          const p = [...document.querySelectorAll('[data-action="project-open"]')]
            .find(x => (x.textContent || '').includes('示例工件'));
          if (p) p.click();
          return Boolean(p);
        })()""")
        await asyncio.sleep(2.5)
        await b.eval("(() => { const t = document.getElementById('sidebar-toggle'); if (t) t.click(); return true; })()")
        await asyncio.sleep(9)

        info = await b.eval("""(() => {
          const runBtn = [...document.querySelectorAll('#sidebar .nav-btn')]
            .find(b => (b.getAttribute('data-view') || '') === 'runs');
          const svg = runBtn ? runBtn.querySelector('svg') : null;
          const live = document.getElementById('nav-runs-live');
          const centres = [...document.querySelectorAll('#sidebar .nav-btn svg')]
            .map(s => { const r = s.getBoundingClientRect(); return Math.round(r.left + r.width / 2); });
          const sr = svg ? svg.getBoundingClientRect() : null;
          const lr = live ? live.getBoundingClientRect() : null;
          return {
            centers: [...new Set(centres)],
            liveVisible: live ? !live.hidden : null,
            liveSize: lr ? [Math.round(lr.width), Math.round(lr.height)] : null,
            offset: (sr && lr) ? [Math.round(lr.left - sr.left), Math.round(lr.top - sr.top)] : null,
            title: live ? live.title : '',
          };
        })()""")
        print("结果:", info)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("[ok]", OUT)
        ok = info["liveVisible"] and len(info["centers"]) == 1
        return 0 if ok else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
