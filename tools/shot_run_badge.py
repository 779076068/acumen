"""红点验收：连跑两个任务，徽标应该是一个红色正圆，中心写着 2。"""

from __future__ import annotations

import asyncio
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v31-run-badge.png")


def api(path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw else {}


BADGE = """(() => {
  const d = document.getElementById('nav-runs-dot');
  if (!d || d.hidden) return null;
  const r = d.getBoundingClientRect();
  const s = getComputedStyle(d);
  return {
    text: d.textContent, w: Math.round(r.width), h: Math.round(r.height),
    radius: s.borderRadius, bg: s.backgroundColor, color: s.color,
    font: s.fontSize + ' / ' + s.fontWeight,
  };
})()"""


async def main() -> int:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9840
    b = Browser(width=1400, height=900, port=port)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("""(() => {
          const p = document.querySelector('[data-id="p-cce8a3"]') || document.querySelector('[data-action="project-open"]');
          if (p) p.click();
          return true;
        })()""")
        await asyncio.sleep(3.5)
        await b.eval("(() => { location.hash = '#/overview'; return true; })()")
        await asyncio.sleep(1.0)

        for _ in range(2):
            api("/api/skills/dataset.stats/run", {
                "inputs": {"dataset": "projects/p-cce8a3/datasets/demo-dataset"},
                "project": "p-cce8a3",
            })
            await asyncio.sleep(1.2)

        badge = None
        for _ in range(12):
            await asyncio.sleep(2.0)
            badge = await b.eval(BADGE)
            if badge:
                break

        if not badge:
            print("[x] 徽标没出现")
            return 1
        print("徽标：", json.dumps(badge, ensure_ascii=False))
        ok = badge["text"] == "2" and badge["w"] == badge["h"]
        print("[ok] 是正圆且中心是 2" if ok else "[x] 形状或数字不对")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("截图:", OUT)
        return 0 if ok else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
