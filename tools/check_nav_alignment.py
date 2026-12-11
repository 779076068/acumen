"""量一下：收起导航后，所有图标的水平中心是否还对齐（运行监控带徽标，最容易歪）。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"


async def main() -> int:
    b = Browser(width=1400, height=900, port=9988)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=light&motion=off", 3.0)
        # 先开一个项目，否则侧栏在 launcher 状态下是隐藏的，量出来全是 0
        await b.eval("""(() => {
          const p = [...document.querySelectorAll('[data-action="project-open"]')]
            .find(x => (x.textContent || '').includes('示例工件'));
          if (p) p.click();
          return Boolean(p);
        })()""")
        await asyncio.sleep(2.5)
        await b.eval("""(() => {
          const t = document.getElementById('sidebar-toggle');
          if (t) t.click();
          return true;
        })()""")
        await asyncio.sleep(1.5)

        rows = await b.eval("""(() => {
          const out = [];
          document.querySelectorAll('#sidebar .nav-btn').forEach((btn) => {
            const svg = btn.querySelector('svg');
            if (!svg) return;
            const r = svg.getBoundingClientRect();
            const live = btn.querySelector('.nav-live');
            out.push({
              label: btn.getAttribute('data-view') || (btn.textContent || '').trim() || '?',
              center: Math.round(r.left + r.width / 2),
              width: Math.round(r.width),
              hasLive: Boolean(live),
            });
          });
          return out;
        })()""")
        for r in rows:
            flag = " ← 带蓝点容器" if r["hasLive"] else ""
            print(f"{r['label']:12} 中心 x={r['center']:4} 宽={r['width']:3}{flag}")
        centers = sorted({r["center"] for r in rows})
        print("中心点集合:", centers)
        await b.shot("docs/shots/v53-nav-alignment.png")
        print("[ok] docs/shots/v53-nav-alignment.png")
        return 0 if len(centers) == 1 else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
