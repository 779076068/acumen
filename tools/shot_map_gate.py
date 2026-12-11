"""截图：结果页里的质量门禁报警横幅。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
RUN = "20261208-084042-skill-eval-detect-a7fe"
OUT = Path("docs/shots/v40-map-gate.png")


async def main() -> int:
    b = Browser(width=1500, height=1000, port=9930)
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
        await asyncio.sleep(1.5)

        text = await b.eval("""(() => {
          const el = document.querySelector('.gate-alert');
          return el ? el.innerText : '(没有横幅)';
        })()""")
        print("横幅内容:", text)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("[ok]", OUT)
        return 0 if text != "(没有横幅)" else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
