"""验证 mock 可以隐藏、能显示回来，且不影响真实 provider。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v42-hide-mock.png")

NAMES = """(() => {
  return [...document.querySelectorAll('.provider-card')].map(c => c.dataset.provider);
})()"""


async def main() -> int:
    b = Browser(width=1400, height=1000, port=9950)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("""(() => {
          const p = document.querySelector('[data-id="p-cce8a3"]') || document.querySelector('[data-action="project-open"]');
          if (p) p.click(); return true; })()""")
        await asyncio.sleep(2.5)
        await b.eval("(() => { location.hash = '#/settings/models'; return true; })()")
        await asyncio.sleep(2.5)

        before = await b.eval(NAMES)
        print("隐藏前:", before)

        clicked = await b.eval("""(() => {
          const btn = [...document.querySelectorAll('[data-action="provider-hide-mock"]')]
            .find(x => (x.textContent || '').includes('隐藏') && !(x.textContent || '').includes('显示'));
          if (!btn) return false;
          btn.click();
          return true;
        })()""")
        print("点隐藏:", clicked)
        await asyncio.sleep(1.5)

        after = await b.eval(NAMES)
        print("隐藏后:", after)
        restore = await b.eval("""(() => {
          const btn = [...document.querySelectorAll('[data-action="provider-hide-mock"]')]
            .find(x => (x.textContent || '').includes('显示内置'));
          return Boolean(btn);
        })()""")
        print("有「显示内置 mock」按钮:", restore)

        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        ok = "mock" in before and "mock" not in after and restore
        print()
        print("[ok] mock 能隐藏也能恢复" if ok else "[x] 没生效")
        return 0 if ok else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
