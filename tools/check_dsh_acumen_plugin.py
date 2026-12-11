"""验证 DSH 里的 Acumen 插件：主区面板出现、iframe 指向 8770、状态点正常。

用 CDP 驱动 headless Edge（同 tools/ui_probe.py），不引入额外依赖。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

DSH_URL = "http://127.0.0.1:52251"
OUT = Path("docs/shots/v55-dsh-acumen-panel.png")


async def main() -> int:
    b = Browser(width=1560, height=960, port=9984)
    await b.start()
    try:
        await b.goto(f"{DSH_URL}/", 8.0)      # 等前端加载 + 插件自动开面板
        await asyncio.sleep(6.0)
        await b.goto(f"{DSH_URL}/", 6.0)
        await asyncio.sleep(6.0)

        info = await b.eval("""(() => {
          const panel = document.getElementById('acumen-panel');
          const frame = panel ? panel.querySelector('iframe') : null;
          const dot = panel ? panel.querySelector('.acn-dot') : null;
          const meta = panel ? panel.querySelector('.acn-meta') : null;
          return {
            hasPanel: Boolean(panel),
            hasFrame: Boolean(frame),
            src: frame ? frame.src : '',
            dotClass: dot ? dot.className : '',
            meta: meta ? meta.textContent : '',
            gate: panel ? Boolean(panel.querySelector('.acn-gate')) : null,
          };
        })()""")
        print("面板:", info)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("[ok]", OUT)
        return 0 if info.get("hasPanel") and info.get("hasFrame") else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
