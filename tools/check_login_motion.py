"""登录页：动效在跑、动效开关能关、还能正常登录进去。"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8781"
ROOT = Path(__file__).resolve().parent.parent


def password() -> str:
    text = (ROOT / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    found = re.search(r"密码：(.+)", text)
    return found.group(1).strip() if found else ""


async def main() -> int:
    b = Browser(width=1360, height=860, port=9985)
    await b.start()
    try:
        # 1) 动效在跑
        await b.goto(f"{BASE}/?theme=dark&motion=on#/login", 3.5)
        anim = await b.eval("""(() => {
          const pick = (sel) => {
            const n = document.querySelector(sel);
            if (!n) return null;
            const s = getComputedStyle(n);
            return { name: s.animationName, dur: s.animationDuration, iter: s.animationIterationCount };
          };
          return {
            ring: pick('.fx-ring'),
            sweep: pick('.fx-sweep'),
            scan: pick('.fx-scan'),
            pulse: pick('.fx-pulses > span'),
            card: pick('.login-card'),
            bracket: pick('.login-bracket'),
          };
        })()""")
        for key, value in anim.items():
            print(f"{key:8} {value}")

        # 2) 动效开关关掉后应该没有动画
        await b.goto(f"{BASE}/?theme=dark&motion=off#/login", 3.0)
        off = await b.eval("""(() => {
          const s = getComputedStyle(document.querySelector('.fx-ring'));
          return { name: s.animationName, dur: s.animationDuration };
        })()""")
        print("motion=off:", off)

        # 3) 能登录
        pwd = password()
        await b.eval(f"""(() => {{
          document.getElementById('login-user').value = 'admin';
          document.getElementById('login-pass').value = {pwd!r};
          document.getElementById('login-submit').click();
          return true;
        }})()""")
        await asyncio.sleep(4.0)
        logged = await b.eval("""(() => ({
          hash: location.hash,
          hasSidebar: Boolean(document.querySelector('#sidebar .nav-btn')),
          isLogin: document.body.classList.contains('is-login'),
        }))()""")
        print("登录后:", logged)
        await b.shot("docs/shots/v54-login-after.png")

        tiny = off["dur"].startswith("1e-06") or off["dur"] in ("0.001ms", "0s")
        ok = (anim["ring"]["dur"] not in ("0s", None) and tiny
              and logged["hasSidebar"] and not logged["isLogin"])
        print("结论:", "通过" if ok else "有问题")
        return 0 if ok else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
