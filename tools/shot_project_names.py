"""截图：概览页「最近的运行」显示项目名，以及无标签数据集的报警结果。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
RUN = "20261208-114155-mask-demo-sample-validate-9d7a"
OUT1 = Path("docs/shots/v44-launcher-project-names.png")
OUT2 = Path("docs/shots/v44-unlabeled-env-warns.png")


async def main() -> int:
    b = Browser(width=1440, height=1000, port=9970)
    await b.start()
    try:
        # 1) 概览页：项目列显示名字
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("(() => { location.hash = '#/launcher'; return true; })()")
        await asyncio.sleep(3.0)
        rows = await b.eval("""(() => {
          return [...document.querySelectorAll('.recent-row')].map(r => r.children[1]?.textContent?.trim());
        })()""")
        print("项目列:", rows)
        OUT1.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT1))

        # 2) 那次「没标签也跑通」的运行
        await b.eval("""(() => {
          const p = [...document.querySelectorAll('[data-action="project-open"]')]
            .find(x => (x.textContent || '').includes('口罩'));
          if (p) p.click(); return Boolean(p); })()""")
        await asyncio.sleep(2.5)
        await b.eval("(() => { location.hash = '#/runs/%s'; return true; })()" % RUN)
        await asyncio.sleep(3.0)
        await b.eval("""(() => {
          const tab = [...document.querySelectorAll('[data-action="run-tab"]')]
            .find(t => (t.textContent || '').trim() === '结果');
          if (tab) tab.click(); return Boolean(tab); })()""")
        await asyncio.sleep(1.5)
        await b.shot(str(OUT2))
        print("[ok]", OUT1, OUT2)
        return 0 if rows and all("p-" not in (r or "") for r in rows) else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
