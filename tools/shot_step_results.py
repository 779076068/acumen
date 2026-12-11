"""截图：结果页里的「各步骤结果」。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
RUN = "20261207-161313-agent-train-demo-dataset-c275"
OUT = Path("docs/shots/v37-step-results.png")


async def main() -> int:
    b = Browser(width=1500, height=1100, port=9900)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off#/runs/{RUN}", 3.0)
        await b.eval("""(() => {
          const p = document.querySelector('[data-id="p-cce8a3"]') || document.querySelector('[data-action="project-open"]');
          if (p) p.click(); return true; })()""")
        await asyncio.sleep(3.0)
        await b.eval("(() => { location.hash = '#/runs/%s'; return true; })()" % RUN)
        await asyncio.sleep(3.0)
        # 切到「结果」页签
        await b.eval("""(() => {
          const tab = [...document.querySelectorAll('[data-action="run-tab"]')]
            .find(t => (t.textContent || '').trim() === '结果');
          if (tab) tab.click();
          return Boolean(tab);
        })()""")
        await asyncio.sleep(1.5)

        text = await b.eval("""(() => {
          const box = document.getElementById('run-tab-body') || document.querySelector('.run-tab-body');
          return box ? box.innerText.slice(0, 600) : '(找不到结果容器)';
        })()""")
        print(text)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("[ok]", OUT)
        return 0
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
