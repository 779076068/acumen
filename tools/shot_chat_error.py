"""截一张「模型调用失败」的界面图：真实把 provider 切坏，发一句话，截图，切回来。"""

from __future__ import annotations

import asyncio
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v28-chat-error.png")


def post(path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else b"{}"
    req = urllib.request.Request(BASE + path, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def main() -> int:
    print("切换默认 provider → deepseek（无 Key）")
    post("/api/providers/deepseek/default")
    try:
        browser = Browser(width=1500, height=1000, port=9811)
        await browser.start()
        try:
            await browser.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
            await browser.eval("""(() => {
              const p = document.querySelector('[data-id="p-cce8a3"]') || document.querySelector('[data-action="project-open"]');
              if (p) p.click();
              return true;
            })()""")
            await asyncio.sleep(2.2)
            await browser.eval("""(() => {
              const b = document.querySelector('[data-action="chat-open"]');
              if (b) b.click();
              return true;
            })()""")
            await asyncio.sleep(1.0)

            ok = await browser.eval("""(() => {
              const input = document.getElementById('composer-input');
              if (!input) return 'no-input';
              input.value = '帮我总结一下这个项目目前的进展';
              input.dispatchEvent(new Event('input', { bubbles: true }));
              const send = document.getElementById('composer-send');
              if (!send) return 'no-send';
              send.click();
              return 'sent';
            })()""")
            print("发送结果：", ok)
            await asyncio.sleep(3.0)

            alert = await browser.eval("(() => document.querySelector('.chat-alert')?.innerText || '')()")
            print("提示内容：", str(alert)[:200])
            if not alert:
                print("[x] 没有出现失败提示")
                return 1

            OUT.parent.mkdir(parents=True, exist_ok=True)
            await browser.shot(str(OUT))
            print(f"[ok] {OUT}")
            return 0
        finally:
            await browser.close()
    finally:
        print("切回 example")
        post("/api/providers/example/default")


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
