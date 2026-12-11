"""截图：运行列表里的「中断」按钮 + 中断后状态。"""

from __future__ import annotations

import asyncio
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v38-run-kill.png")


def api(path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw else {}


async def main() -> int:
    b = Browser(width=1400, height=900, port=9910)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("""(() => {
          const p = document.querySelector('[data-id="p-cce8a3"]') || document.querySelector('[data-action="project-open"]');
          if (p) p.click(); return true; })()""")
        await asyncio.sleep(3.0)

        # 起一个会跑一会儿的训练，让它出现在列表里
        run = api("/api/skills/train.yolo/run", {
            "inputs": {"dataset": "projects/p-cce8a3/datasets/demo-dataset",
                       "base_model": "yolo26s.pt"},
            "params": {"epochs": 50, "imgsz": 320, "name": "kill-demo"},
            "project": "p-cce8a3",
        })
        rid = run["run_id"]
        print("测试运行:", rid)

        await b.eval("(() => { location.hash = '#/runs'; return true; })()")
        await asyncio.sleep(3.0)

        found = await b.eval("""(() => {
          const btns = [...document.querySelectorAll('.run-kill')];
          return btns.map(x => x.dataset.id);
        })()""")
        print("列表里的中断按钮:", found)
        if not any(rid == x for x in found):
            print("[x] 没看到对应行的中断按钮")
            return 1

        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("截图:", OUT)

        # 真点一下
        clicked = await b.eval("""(() => {
          const btn = [...document.querySelectorAll('.run-kill')].find(x => x.dataset.id === '%s');
          if (!btn) return false;
          btn.click();
          return true;
        })()""" % rid)
        print("点击中断:", clicked)
        await asyncio.sleep(4.0)
        d = api(f"/api/runs/{rid}")
        print("运行状态:", d.get("status"))
        return 0 if d.get("status") in ("cancelled", "failed", "succeeded") else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
