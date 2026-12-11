"""浅色主题 + 收起侧栏：确认徽标是 8px 小红点，不是带数字的大圆。"""

from __future__ import annotations

import asyncio
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v36-dot-light-collapsed.png")

INFO = """(() => {
  const d = document.getElementById('nav-runs-dot');
  const btn = document.querySelector('.nav-btn[data-view="runs"]');
  const svg = btn.querySelector('svg');
  if (!d || d.hidden) return null;
  const r = d.getBoundingClientRect(), s = svg.getBoundingClientRect();
  const cs = getComputedStyle(d);
  return {
    w: +r.width.toFixed(1), h: +r.height.toFixed(1),
    text: d.textContent, font: cs.fontSize,
    radius: cs.borderRadius, bg: cs.backgroundColor,
    dx: +((r.x + r.width / 2) - (s.x + s.width / 2)).toFixed(1),
    dy: +((r.y + r.height / 2) - (s.y + s.height / 2)).toFixed(1),
    collapsed: document.body.classList.contains('sidebar-collapsed'),
  };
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
    b = Browser(width=1400, height=900, port=9890)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=light&motion=off", 3.0)
        await b.eval("""(() => {
          const p = document.querySelector('[data-id="p-cce8a3"]') || document.querySelector('[data-action="project-open"]');
          if (p) p.click(); return true; })()""")
        await asyncio.sleep(3.0)
        await b.eval("(() => { document.body.classList.add('sidebar-collapsed'); return true; })()")
        await asyncio.sleep(0.8)

        api("/api/skills/dataset.stats/run", {
            "inputs": {"dataset": "projects/p-cce8a3/datasets/demo-dataset"},
            "project": "p-cce8a3",
        })
        info = None
        for _ in range(12):
            await asyncio.sleep(2.0)
            info = await b.eval(INFO)
            if info:
                break
        if not info:
            print("[x] 没出现徽标")
            return 1
        print("浅色/收起:", json.dumps(info, ensure_ascii=False))
        ok = info["collapsed"] and info["w"] <= 10 and info["font"] == "0px"
        print("[ok] 收起态是小圆点" if ok else "[x] 收起态仍是数字徽标")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        return 0 if ok else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
