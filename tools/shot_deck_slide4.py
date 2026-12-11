"""截一张第 4 页（两段式示例），确认排版没塌。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770/static/share/index.html"
OUT = Path("docs/shots/v49-deck-two-prompts.png")


async def main() -> int:
    b = Browser(width=1280, height=720, port=9997)
    await b.start()
    try:
        await b.goto(f"{BASE}?theme=dark", 3.0)
        # 第 4 页：用键盘导航翻过去（舞台是变换的，scrollIntoView 不管用）
        await b.eval("""(() => {
          for (let i = 0; i < 3; i += 1) {
            document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
          }
          return document.querySelectorAll('.slide').length;
        })()""")
        await asyncio.sleep(1.5)
        texts = await b.eval("""(() => {
          const s = document.querySelectorAll('.slide')[3];
          return s ? s.innerText.slice(0, 300) : '';
        })()""")
        print(texts.replace("\n", " | ")[:280])
        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        print("[ok]", OUT)
        return 0
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
