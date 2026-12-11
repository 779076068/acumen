"""截图：项目模型卡片上显示「来自哪个工作流」。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v43-model-origin.png")

ORIGINS = """(() => {
  return [...document.querySelectorAll('.asset-card.model')].map(c => ({
    name: c.querySelector('.asset-title b')?.textContent,
    origin: c.querySelector('.asset-origin code')?.textContent || '',
  }));
})()"""


async def main() -> int:
    b = Browser(width=1500, height=1000, port=9960)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("""(() => {
          const p = document.querySelector('[data-id="p-cce8a3"]') || document.querySelector('[data-action="project-open"]');
          if (p) p.click(); return true; })()""")
        await asyncio.sleep(3.0)
        await b.eval("(() => { location.hash = '#/data'; return true; })()")
        await asyncio.sleep(3.0)
        # 切到「模型」页签
        await b.eval("""(() => {
          const tab = document.querySelector('[data-action="data-tab"][data-tab="models"]');
          if (tab) tab.click();
          return Boolean(tab);
        })()""")
        await asyncio.sleep(1.5)
        # 滚到模型区
        await b.eval("""(() => {
          const el = [...document.querySelectorAll('.asset-card.model')][0];
          if (el) el.scrollIntoView({ block: 'center' });
          return Boolean(el);
        })()""")
        await asyncio.sleep(1.0)

        origins = await b.eval(ORIGINS)
        for o in origins:
            print(f"  {o['name']}: {o['origin'] or '（没有来源）'}")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("[ok]", OUT)
        return 0 if any(o["origin"] for o in origins) else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
