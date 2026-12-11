"""截图：助手没能启动时，原因会显示成红色「未执行」卡片。

做法：临时把 mask-demo 的 classes.txt 挪走，让 VLM 标注确实起不来，
截完图再放回去。
"""

from __future__ import annotations

import asyncio
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v45-chat-answer-card.png")
CLASSES = Path("projects/p-068e58/datasets/mask-demo/classes.txt")
BACKUP = CLASSES.with_suffix(".txt.bak")


async def main() -> int:
    shutil.move(str(CLASSES), str(BACKUP))
    b = Browser(width=1500, height=1000, port=9981)
    try:
        await b.start()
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
          i.value = "用 vlm-4b 对 mask-demo 批量标注并更新数据集";
          const btn = document.getElementById('composer-send');
          if (btn) btn.click();
          return true;
        })()""")
        await asyncio.sleep(25)

        cards = await b.eval("""(() => {
          return [...document.querySelectorAll('.chat-card')].map(c => ({
            warn: c.classList.contains('is-warn'),
            text: ((c.querySelector('.cc-body') || {}).textContent || '').trim(),
          }));
        })()""")
        for c in cards:
            print("卡片:", "[未执行]" if c["warn"] else "[普通]", c["text"][:90])
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        return 0 if any(c["warn"] for c in cards) else 1
    finally:
        await b.close()
        if BACKUP.exists():
            shutil.move(str(BACKUP), str(CLASSES))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
