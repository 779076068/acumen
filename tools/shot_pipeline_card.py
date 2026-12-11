"""截图：多步管线在对话里现在会显示卡片（步骤链 + 查看进度）。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v50-pipeline-card.png")
MSG = "使用 yolo26s 模型对 mask-demo 进行训练，epoch 设置为 10，然后评估并保存 pt 到项目模型中"


async def main() -> int:
    b = Browser(width=1500, height=1000, port=9998)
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
        await b.eval("""(() => {
          const i = document.getElementById('composer-input');
          if (!i) return false;
          i.value = %s;
          const btn = document.getElementById('composer-send');
          if (btn) btn.click();
          return true;
        })()""" % ('"' + MSG + '"'))
        await asyncio.sleep(30)

        cards = await b.eval("""(() => {
          return [...document.querySelectorAll('.chat-card')].map(c => ({
            text: (c.innerText || '').replace(/\\n+/g, ' | ').slice(0, 160),
            hasSteps: Boolean(c.querySelector('.cc-steps')),
          }));
        })()""")
        for c in cards:
            print(("步骤卡" if c["hasSteps"] else "卡片") + ":", c["text"])
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("[ok]", OUT)
        return 0 if any(c["hasSteps"] for c in cards) else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
