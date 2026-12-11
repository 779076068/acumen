"""截图：两段式管线（VLM 标注 → 入库 → 划分 → 训练 → 评估 → 导出）的结果页。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
RUN = "20261208-135803-wf-vlm-check-pack-split-train-ev-c320"
OUT = Path("docs/shots/v46-vlm-train-chain.png")


async def main() -> int:
    b = Browser(width=1500, height=1050, port=9990)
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
        await asyncio.sleep(2.0)
        steps = await b.eval("""(() => {
          return [...document.querySelectorAll('.step-card')].map(s => ({
            name: (s.querySelector('.step-name') || {}).textContent || '',
            status: s.dataset.status || '',
          }));
        })()""")
        print("步骤:", steps[:8])
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("[ok]", OUT)
        return 0 if steps else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
