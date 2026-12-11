"""截图：评估结果页里的叠框图（绿=真值 红=预测）。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
RUN = "20261208-143312-skill-eval-detect-128c"
OUT = Path("docs/shots/v47-eval-previews.png")


async def main() -> int:
    b = Browser(width=1500, height=1200, port=9995)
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
        await b.eval("(() => { location.hash = '#/runs/%s'; return true; })()" % RUN)
        await asyncio.sleep(3.5)
        await b.eval("""(() => {
          const tab = [...document.querySelectorAll('[data-action="run-tab"]')]
            .find(t => (t.textContent || '').trim() === '结果');
          if (tab) tab.click();
          return Boolean(tab);
        })()""")
        await asyncio.sleep(2.5)
        # 滚到叠框图那一屏
        await b.eval("""(() => {
          const caps = [...document.querySelectorAll('figcaption')]
            .find(c => (c.textContent || '').includes('预测对比'));
          if (caps) caps.scrollIntoView({ block: 'center' });
          return Boolean(caps);
        })()""")
        await asyncio.sleep(1.5)
        names = await b.eval("""(() => {
          return [...document.querySelectorAll('figcaption')].map(c => (c.textContent || '').trim()).slice(0, 12);
        })()""")
        print("图注:", names)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("[ok]", OUT)
        return 0 if any("预测对比" in n for n in names) else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
