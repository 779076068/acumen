"""截图：模型卡片上的「下载权重」按钮。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v51-model-download.png")


async def main() -> int:
    b = Browser(width=1500, height=1000, port=9999)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("""(() => {
          const p = [...document.querySelectorAll('[data-action="project-open"]')]
            .find(x => (x.textContent || '').includes('口罩'));
          if (p) p.click();
          return Boolean(p);
        })()""")
        await asyncio.sleep(3.0)
        await b.eval("(() => { location.hash = '#/data'; return true; })()")
        await asyncio.sleep(2.5)
        await b.eval("""(() => {
          const tab = document.querySelector('[data-action="data-tab"][data-tab="models"]');
          if (tab) tab.click();
          return Boolean(tab);
        })()""")
        await asyncio.sleep(1.5)
        buttons = await b.eval("""(() => {
          return [...document.querySelectorAll('[data-action="model-download"]')]
            .map(b => (b.textContent || '').trim());
        })()""")
        print("下载按钮:", buttons)
        await b.eval("""(() => {
          const card = document.querySelector('.asset-card.model');
          if (card) card.scrollIntoView({ block: 'center' });
          return Boolean(card);
        })()""")
        await asyncio.sleep(1.0)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("[ok]", OUT)
        return 0 if buttons else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
