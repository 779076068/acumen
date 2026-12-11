"""量徽标对齐 + 截一张侧栏特写，确认不是歪的。"""

from __future__ import annotations

import asyncio
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v32-nav-dot-closeup.png")

MEASURE = """(() => {
  const btn = document.querySelector('.nav-btn[data-view="runs"]');
  const svg = btn.querySelector('svg');
  const label = [...btn.querySelectorAll('span')].find(s => s.textContent.trim());
  const dot = document.getElementById('nav-runs-dot');
  const box = (e) => { const r = e.getBoundingClientRect();
    return {x: +r.x.toFixed(1), y: +r.y.toFixed(1), w: +r.width.toFixed(1), h: +r.height.toFixed(1),
            cy: +(r.y + r.height / 2).toFixed(1)}; };
  return {btn: box(btn), icon: box(svg), label: box(label),
          dot: dot && !dot.hidden ? box(dot) : null,
          text: dot ? dot.textContent : ''};
})()"""


def api(path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw else {}


async def main() -> int:
    b = Browser(width=1400, height=900, port=9851)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("""(() => {
          const p = document.querySelector('[data-id="p-cce8a3"]') || document.querySelector('[data-action="project-open"]');
          if (p) p.click();
          return true;
        })()""")
        await asyncio.sleep(3.5)
        api("/api/skills/dataset.stats/run", {
            "inputs": {"dataset": "projects/p-cce8a3/datasets/demo-dataset"},
            "project": "p-cce8a3",
        })
        for _ in range(12):
            await asyncio.sleep(2.0)
            m = await b.eval(MEASURE)
            if m and m.get("dot"):
                break
        print(json.dumps(m, ensure_ascii=False))
        if m.get("dot"):
            dy = m["dot"]["cy"] - m["label"]["cy"]
            dx = m["dot"]["cy"] - m["btn"]["cy"]
            print(f"徽标 vs 文字 垂直偏差: {dy:+.1f}px / vs 按钮中心: {dx:+.1f}px")
        await b.shot(str(OUT))
        print("截图:", OUT)
        return 0
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
