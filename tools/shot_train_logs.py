"""截图：训练运行的事件页，看每个 epoch 的完整指标行。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
RUN = "20261208-162715-skill-train-yolo-1ae9"
OUT = Path("docs/shots/v48-train-logs.png")


async def main() -> int:
    b = Browser(width=1500, height=1000, port=9996)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("""(() => {
          const p = [...document.querySelectorAll('[data-action="project-open"]')]
            .find(x => (x.textContent || '').includes('示例工件'));
          if (p) p.click();
          return Boolean(p);
        })()""")
        await asyncio.sleep(3.0)
        await b.eval("(() => { location.hash = '#/runs/%s'; return true; })()" % RUN)
        await asyncio.sleep(3.0)
        await b.eval("""(() => {
          const tab = [...document.querySelectorAll('[data-action="run-tab"]')]
            .find(t => (t.textContent || '').trim() === '事件');
          if (tab) tab.click();
          return Boolean(tab);
        })()""")
        await asyncio.sleep(2.0)
        lines = await b.eval("""(() => {
          return [...document.querySelectorAll('.event-line, .ev-line, [data-event]')]
            .map(e => (e.textContent || '').trim()).filter(Boolean).slice(0, 10);
        })()""")
        print("事件行:", len(lines))
        for line in lines[:6]:
            print("  ", line[:110])
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("[ok]", OUT)
        return 0 if lines else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
