"""收起 / 展开两种侧栏状态下，徽标各截一张特写对比。"""

from __future__ import annotations

import asyncio
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
RAW = Path("docs/shots/_dot-raw")
OUT = Path("docs/shots/v34-nav-dot-states.png")

INFO = """(() => {
  const d = document.getElementById('nav-runs-dot');
  const btn = document.querySelector('.nav-btn[data-view="runs"]');
  const svg = btn.querySelector('svg');
  if (!d || d.hidden) return null;
  const r = d.getBoundingClientRect(), br = btn.getBoundingClientRect(), sr = svg.getBoundingClientRect();
  return {
    dot: {x: r.x, y: r.y, w: r.width, h: r.height},
    icon: {cx: sr.x + sr.width / 2, cy: sr.y + sr.height / 2},
    offset: {dx: (r.x + r.width / 2) - (sr.x + sr.width / 2),
             dy: (r.y + r.height / 2) - (sr.y + sr.height / 2)},
    font: getComputedStyle(d).fontSize,
    text: d.textContent,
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
    b = Browser(width=1400, height=900, port=9870)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("""(() => {
          const p = document.querySelector('[data-id="p-cce8a3"]') || document.querySelector('[data-action="project-open"]');
          if (p) p.click();
          return true;
        })()""")
        await asyncio.sleep(3.5)

        shots = []
        for collapsed in (False, True):
            await b.eval("(() => { localStorage.setItem('va-sidebar', %s); "
                         "document.body.classList.toggle('sidebar-collapsed', %s); "
                         "return true; })()"
                         % ("'collapsed'" if collapsed else "'expanded'",
                            "true" if collapsed else "false"))
            await asyncio.sleep(0.6)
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
                print(f"[x] collapsed={collapsed} 没出现徽标")
                return 1
            print(("收起" if collapsed else "展开"), json.dumps(info, ensure_ascii=False))
            name = "collapsed" if collapsed else "expanded"
            await b.shot(str(RAW / f"{name}.png"))
            shots.append((name, info))

        from PIL import Image

        tiles = []
        for name, info in shots:
            img = Image.open(RAW / f"{name}.png").convert("RGB")
            d = info["dot"]
            pad = 26
            box = (int(d["x"]) - pad, int(d["y"]) - pad, int(d["x"] + d["w"]) + pad, int(d["y"] + d["h"]) + pad)
            crop = img.crop(box)
            tiles.append(crop.resize((crop.width * 5, crop.height * 5), Image.NEAREST))

        w = max(t.width for t in tiles)
        h = sum(t.height for t in tiles) + 12 * (len(tiles) - 1)
        canvas = Image.new("RGB", (w, h), (13, 13, 15))
        y = 0
        for t in tiles:
            canvas.paste(t, ((w - t.width) // 2, y))
            y += t.height + 12
        canvas.save(OUT)
        print("[ok]", OUT, canvas.size)
        return 0
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
