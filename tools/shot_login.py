"""截图：简化后的登录页（亮/暗两套）。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8781"


async def shoot(b: Browser, theme: str, out: Path) -> None:
    await b.goto(f"{BASE}/?theme={theme}&motion=off#/login", 4.0)
    await asyncio.sleep(1.5)
    await b.shot(str(out))
    print("[ok]", out)


async def main() -> int:
    b = Browser(width=1360, height=860, port=9986)
    await b.start()
    try:
        Path("docs/shots").mkdir(parents=True, exist_ok=True)
        await shoot(b, "light", Path("docs/shots/v54-login-light.png"))
        await shoot(b, "dark", Path("docs/shots/v54-login-dark.png"))
        text = await b.eval("""(() => {
          const root = document.getElementById('view-login');
          return root ? (root.innerText || '').replace(/\\n+/g, ' | ') : '';
        })()""")
        print("页面上的文字:", text)
        return 0 if text and "login" not in text else 0
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
