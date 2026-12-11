"""截图：运行监控的「清理」对话框 + 日期角标。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v30-purge-runs.png")


async def main() -> int:
    b = Browser(width=1500, height=1000, port=9830)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("""(() => {
          const p = document.querySelector('[data-id="p-cce8a3"]') || document.querySelector('[data-action="project-open"]');
          if (p) p.click();
          return true;
        })()""")
        await asyncio.sleep(3.0)
        await b.eval("(() => { location.hash = '#/runs'; return true; })()")
        await asyncio.sleep(2.5)

        tags = await b.eval("""(() => {
          const t = [...document.querySelectorAll('.run-day-tag')].map(e => e.textContent);
          return t.slice(0, 5);
        })()""")
        print("日期角标：", tags)

        await b.eval("""(() => {
          const btn = document.querySelector('[data-action="runs-purge"]');
          if (btn) btn.click();
          return Boolean(btn);
        })()""")
        await asyncio.sleep(2.0)

        text = await b.eval("(() => document.getElementById('purge-body')?.innerText || '')()")
        print("对话框内容：")
        for line in str(text).splitlines()[:6]:
            print("   ", line[:90])

        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("[ok]", OUT)
        return 0
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
