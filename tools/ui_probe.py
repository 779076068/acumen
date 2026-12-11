"""UI 探针：用 CDP 驱动 headless Edge，做布局诊断 / 点击 / 截图。

用法（需要 Edge 已安装）：
    python tools/ui_probe.py --url "http://127.0.0.1:8771/?theme=light&motion=off" --shot out.png
    python tools/ui_probe.py --url "..." --eval "document.documentElement.scrollWidth"
    python tools/ui_probe.py --url "..." --overflow          # 列出超出视口的元素

设计：只用标准库 + websockets（venv 已装），不引入 Playwright。
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]

_VK = {
    "a": 65, "d": 68, "s": 83, "c": 67, "v": 86, "z": 90, "y": 89, "h": 72, "f": 70,
    "0": 48, "1": 49, "2": 50, "3": 51, "4": 52, "5": 53, "6": 54, "7": 55, "8": 56, "9": 57,
    "ArrowLeft": 37, "ArrowUp": 38, "ArrowRight": 39, "ArrowDown": 40,
    "Delete": 46, "Backspace": 8, "Escape": 27, "Enter": 13, " ": 32,
}


def _vk(key: str) -> int:
    return _VK.get(key, _VK.get(key.lower(), 0))


def find_browser() -> str:
    for p in EDGE_CANDIDATES:
        if os.path.exists(p):
            return p
    raise SystemExit("找不到 Edge/Chrome 可执行文件")


class Browser:
    def __init__(self, width: int = 1440, height: int = 1000, port: int = 9333):
        self.port = port
        self.width = width
        self.height = height
        self.proc: subprocess.Popen | None = None
        self.ws = None
        self.msg_id = 0
        self.profile = tempfile.mkdtemp(prefix="va-uiprobe-")

    async def start(self) -> None:
        browser = find_browser()
        args = [
            browser,
            "--headless=new",
            # 本机 Edge 158 在自动化父进程下可能无法创建 renderer；仅用于本地无界面验收。
            "--no-sandbox",
            "--disable-features=RendererCodeIntegrity",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--remote-debugging-port={self.port}",
            f"--user-data-dir={self.profile}",
            f"--window-size={self.width},{self.height}",
            "--no-first-run",
            "--no-default-browser-check",
            "about:blank",
        ]
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        url = None
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json", timeout=1) as resp:
                    targets = json.load(resp)
                pages = [t for t in targets if t.get("type") == "page"]
                if pages:
                    url = pages[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                time.sleep(0.2)
        if not url:
            raise SystemExit("CDP 端口未就绪")
        # max_size 给足：printToPDF 会以 base64 形式一次回传整个 PDF，
        # 十几页带内嵌字体的 PDF 能到 50 MB 以上，默认 40 MB 会被拒（1009 message too big）。
        self.ws = await websockets.connect(url, max_size=None)
        await self.send("Page.enable")
        await self.send("Runtime.enable")

    async def send(self, method: str, params: dict | None = None) -> dict:
        self.msg_id += 1
        mid = self.msg_id
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method} 失败：{msg['error']}")
                return msg.get("result", {})

    async def goto(self, url: str, wait: float = 1.6) -> None:
        await self.send("Page.navigate", {"url": url})
        await asyncio.sleep(wait)

    async def set_cookie(self, name: str, value: str, url: str, *, http_only: bool = True) -> None:
        await self.send("Network.enable")
        await self.send("Network.setCookie", {
            "name": name, "value": value, "url": url,
            "path": "/", "httpOnly": http_only, "sameSite": "Lax",
        })

    async def login(self, base_url: str, username: str, password: str) -> bool:
        """用 httpx 登录拿会话 cookie，再写进浏览器（截图需要登录态时用）。"""
        import httpx

        with httpx.Client(timeout=20) as c:
            res = c.post(f"{base_url}/api/auth/login",
                         json={"username": username, "password": password})
            if res.status_code != 200:
                print(f"login 失败：{res.status_code} {res.text[:120]}")
                return False
            token = res.cookies.get("va_session")
        if not token:
            return False
        await self.set_cookie("va_session", token, base_url + "/")
        return True

    async def eval(self, expr: str):
        res = await self.send("Runtime.evaluate", {
            "expression": expr, "returnByValue": True, "awaitPromise": True,
        })
        if res.get("exceptionDetails"):
            raise RuntimeError(f"JS 异常：{res['exceptionDetails'].get('text')}")
        return res.get("result", {}).get("value")

    async def shot(self, path: str, full: bool = False) -> None:
        params = {"format": "png"}
        if full:
            metrics = await self.send("Page.getLayoutMetrics")
            size = metrics.get("cssContentSize") or metrics.get("contentSize")
            params["clip"] = {"x": 0, "y": 0, "width": size["width"],
                              "height": size["height"], "scale": 1}
            params["captureBeyondViewport"] = True
        res = await self.send("Page.captureScreenshot", params)
        Path(path).write_bytes(base64.b64decode(res["data"]))

    async def resize(self, width: int, height: int) -> None:
        await self.send("Emulation.setDeviceMetricsOverride", {
            "width": width, "height": height, "deviceScaleFactor": 1, "mobile": False,
        })

    # ---- 真实输入（CDP Input 域，走浏览器 hit-testing，等价真人操作） ----
    async def mouse(self, kind: str, x: float, y: float, *, button: str = "left",
                    buttons: int = 1, click_count: int = 1) -> None:
        await self.send("Input.dispatchMouseEvent", {
            "type": kind, "x": x, "y": y, "button": button,
            "buttons": buttons, "clickCount": click_count,
        })

    async def drag(self, x0: float, y0: float, x1: float, y1: float, steps: int = 8) -> None:
        await self.mouse("mouseMoved", x0, y0, buttons=0)
        await self.mouse("mousePressed", x0, y0, buttons=1)
        for i in range(1, steps + 1):
            await self.mouse("mouseMoved", x0 + (x1 - x0) * i / steps,
                             y0 + (y1 - y0) * i / steps, buttons=1)
        await self.mouse("mouseReleased", x1, y1, buttons=0)

    async def click_at(self, x: float, y: float, *, count: int = 1) -> None:
        await self.mouse("mouseMoved", x, y, buttons=0)
        await self.mouse("mousePressed", x, y, buttons=1, click_count=count)
        await self.mouse("mouseReleased", x, y, buttons=0, click_count=count)

    async def key(self, key: str, *, code: str | None = None, modifiers: int = 0) -> None:
        """modifiers: 1=Alt 2=Ctrl 4=Meta 8=Shift"""
        params = {
            "type": "keyDown", "key": key, "modifiers": modifiers,
            "code": code or key, "windowsVirtualKeyCode": _vk(key),
        }
        await self.send("Input.dispatchKeyEvent", params)
        await self.send("Input.dispatchKeyEvent", {**params, "type": "keyUp"})

    async def rect(self, selector: str) -> dict | None:
        """元素在视口中的位置（真实点击用）。"""
        expr = ("(() => { const e = document.querySelector(%s); if (!e) return null;"
                " const r = e.getBoundingClientRect();"
                " return {x: r.left, y: r.top, w: r.width, h: r.height}; })()"
                % json.dumps(selector))
        return await self.eval(expr)

    async def close(self) -> None:
        try:
            if self.ws:
                await self.ws.close()
        finally:
            if self.proc:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            if self.profile:
                shutil.rmtree(self.profile, ignore_errors=True)


async def main_async(args) -> int:
    b = Browser(args.width, args.height, args.port)
    await b.start()
    try:
        await b.resize(args.width, args.height)
        if args.login:
            user, _, pwd = args.login.partition(":")
            base = args.url.split("/?", 1)[0].split("#", 1)[0]
            base = base.rstrip("/")
            if await b.login(base, user, pwd):
                print(f"login: {user} ok")
        await b.goto(args.url, args.wait)
        if args.click:
            for sel in args.click:
                ok = await b.eval(
                    "(() => { const e = document.querySelector(%s); if (!e) return false;"
                    " e.click(); return true; })()" % json.dumps(sel)
                )
                print(f"click {sel}: {ok}")
                await asyncio.sleep(args.click_wait)
        if args.eval or args.eval_file:
            exprs = list(args.eval or [])
            for f in args.eval_file or []:
                exprs.append(Path(f).read_text(encoding="utf-8"))
            for expr in exprs:
                value = await b.eval(expr)
                print(f"{'(file)' if expr is exprs[-1] else ''} => {json.dumps(value, ensure_ascii=False)}")
        if args.overflow:
            rows = await b.eval(
                "(() => {"
                " const vw = document.documentElement.clientWidth;"
                " return [...document.querySelectorAll('body *')]"
                "   .filter(e => { const r = e.getBoundingClientRect();"
                "     return r.width > 0 && r.right > vw + 1; })"
                "   .slice(0, 25)"
                "   .map(e => ({ tag: e.tagName.toLowerCase(), cls: (e.className || '').toString().slice(0, 60),"
                "                right: Math.round(e.getBoundingClientRect().right),"
                "                width: Math.round(e.getBoundingClientRect().width) }));"
                "})()"
            )
            print(f"viewport width = {await b.eval('document.documentElement.clientWidth')}, "
                  f"scrollWidth = {await b.eval('document.documentElement.scrollWidth')}")
            for row in rows or []:
                print(row)
        if args.shot:
            await b.shot(args.shot, full=args.full)
            print(f"saved {args.shot}")
    finally:
        await b.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--shot")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--eval", action="append")
    ap.add_argument("--eval-file", action="append", help="从文件读取 JS 表达式（避免命令行引号问题）")
    ap.add_argument("--click", action="append")
    ap.add_argument("--overflow", action="store_true")
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--login", help="user:password（先登录再截图/评估）")
    ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--wait", type=float, default=1.6)
    ap.add_argument("--click-wait", type=float, default=0.8, help="每次点击后的等待秒数")
    ap.add_argument("--port", type=int, default=9333)
    args = ap.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
