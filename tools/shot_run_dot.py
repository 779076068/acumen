"""验证运行监控红点：起一个短任务，切到概览页等它结束，看侧栏有没有红点。"""

from __future__ import annotations

import asyncio
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v29-run-dot.png")


def api(path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw else {}


async def main() -> int:
    browser = Browser(width=1500, height=980, port=9820)
    await browser.start()
    try:
        print("1) 先打开页面，让提醒轮询建立基线")
        await browser.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await browser.eval("""(() => {
          const p = document.querySelector('[data-id="p-cce8a3"]') || document.querySelector('[data-action="project-open"]');
          if (p) p.click();
          return true;
        })()""")
        await asyncio.sleep(3.0)
        await browser.eval("(() => { location.hash = '#/overview'; return true; })()")
        await asyncio.sleep(1.0)
        has_dot = await browser.eval("(() => Boolean(document.getElementById('nav-runs-dot')))()")
        print("   红点元素存在：", has_dot)
        if not has_dot:
            print("[x] 页面里没有 #nav-runs-dot（index.html 没更新？）")
            return 1

        print("2) 基线之后再起任务（dataset.stats，秒级）")
        res = api("/api/skills/dataset.stats/run", {
            "inputs": {"dataset": "projects/p-cce8a3/datasets/demo-dataset"},
            "project": "p-cce8a3",
        })
        run_id = res.get("run_id")
        print("   run_id:", run_id)

        dot = ""
        for i in range(15):
            await asyncio.sleep(2.5)
            dot = await browser.eval("""(() => {
              const d = document.getElementById('nav-runs-dot');
              if (!d || d.hidden) return '';
              return (d.className || '') + ' | ' + (d.title || '') + ' | ' + (d.textContent || '');
            })()""")
            if dot:
                print(f"   第 {i + 1} 轮后出现红点：{dot}")
                break

        if not dot:
            print("[x] 没看到红点")
            return 1

        OUT.parent.mkdir(parents=True, exist_ok=True)
        await browser.shot(str(OUT))
        print(f"[ok] {OUT}")
        return 0
    finally:
        await browser.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
