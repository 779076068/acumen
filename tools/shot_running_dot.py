"""截图：有任务在跑时，侧栏「运行监控」显示蓝点。"""

from __future__ import annotations

import asyncio
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v52-running-blue-dot.png")


def start_slow_run() -> str:
    """起一个会跑几十秒的训练，好让蓝点拍得到。"""
    model = str(Path("data/models/yolo26s.pt").resolve())
    body = {
        "inputs": {
            "dataset": "projects/p-cce8a3/datasets/demo-dataset",
            "base_model": model,
        },
        "params": {"epochs": 3, "imgsz": 320, "batch": 8, "device": "cpu",
                   "name": "dot-demo", "backend": "ultralytics"},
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
    b = Browser(width=1500, height=1000, port=9991)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("""(() => {
          const p = [...document.querySelectorAll('[data-action="project-open"]')]
            .find(x => (x.textContent || '').includes('示例工件'));
          if (p) p.click();
          return Boolean(p);
        })()""")
        await asyncio.sleep(9)   # 等一轮轮询把蓝点画上

        info = await b.eval("""(() => {
          const live = document.getElementById('nav-runs-live');
          const dot = document.getElementById('nav-runs-dot');
          return {
            live: live ? !live.hidden : null,
            liveColor: live ? getComputedStyle(live).backgroundColor : '',
            count: dot ? !dot.hidden : null,
            title: live ? live.title : '',
          };
        })()""")
        print("蓝点:", info)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("[ok]", OUT)
        return 0 if info.get("live") else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
