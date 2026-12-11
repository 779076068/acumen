"""证明自动刷新有效：页面开着的时候改 CSS，页面会自己重新加载。"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
CSS = Path("src/visionagent/server/static/style.css")

SRC = """(() => {
  const tag = document.querySelector('script[type="module"][src*="app.js"]');
  return tag ? new URL(tag.src, location.href).searchParams.get('v') : null;
})()"""


async def main() -> int:
    b = Browser(width=1200, height=800, port=9892)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        before = await b.eval(SRC)
        print("加载时的 v :", before)

        time.sleep(0.5)
        CSS.touch()          # 模拟「我改了样式」
        print("已 touch style.css，等页面自己发现…")

        after = before
        for i in range(40):          # 最多等 80 秒（轮询间隔 60 秒）
            await asyncio.sleep(2.0)
            try:
                after = await b.eval(SRC)
            except Exception:        # 刷新过程中取不到
                continue
            if after and after != before:
                print(f"第 {i + 1} 次检查后 v 变了：{after}")
                break

        ok = bool(after) and after != before
        print()
        print("[ok] 页面自动重新加载，拿到新样式" if ok else "[x] 没有自动刷新")
        return 0 if ok else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
