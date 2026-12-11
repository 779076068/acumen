"""截图：结果页的可视化区（PR 曲线 / 混淆矩阵 / 逐类 mAP50）。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
RUN = "20261208-093653-agent-train-demo-dataset-v4-5ce8"
OUT = Path("docs/shots/v41-pipeline-plots.png")


async def main() -> int:
    b = Browser(width=1500, height=1200, port=9940)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("""(() => {
          const p = document.querySelector('[data-id="p-cce8a3"]') || document.querySelector('[data-action="project-open"]');
          if (p) p.click(); return true; })()""")
        await asyncio.sleep(3.0)
        await b.eval("(() => { location.hash = '#/runs/%s'; return true; })()" % RUN)
        await asyncio.sleep(3.0)
        await b.eval("""(() => {
          const tab = [...document.querySelectorAll('[data-action="run-tab"]')]
            .find(t => (t.textContent || '').trim() === '结果');
          if (tab) tab.click(); return Boolean(tab); })()""")
        await asyncio.sleep(2.0)
        # 滚到可视化区
        await b.eval("""(() => {
          const img = document.querySelector('.result-plots');
          if (img) img.scrollIntoView({ block: 'center' });
          return Boolean(img); })()""")
        await asyncio.sleep(1.0)

        labels = await b.eval("""(() => {
          return [...document.querySelectorAll('.result-plot figcaption .art-name')].map(e => e.textContent);
        })()""")
        print("可视化图:", labels)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("[ok]", OUT)
        return 0 if labels else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
