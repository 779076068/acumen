"""把分享会页面按打印媒体整页截一张，用来核对 PDF 的实际观感。

没有 PDF 渲染器（无 ghostscript / pdftoppm / pymupdf），
所以走「打印媒体 + 整页截图」：布局和 PDF 一致，只是不经过分页。

    python tools/preview_talk_print.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "talk-202612-ai-collab" / "index.html"
OUT = ROOT / "docs" / "shots" / "talk-print.png"


async def run() -> int:
    url = "file:///" + PAGE.as_posix().lstrip("/") + "?static=1"
    browser = Browser(width=900, height=1200, port=9796)
    await browser.start()
    try:
        await browser.goto(url, 3.0)
        await browser.send("Emulation.setEmulatedMedia", {"media": "print"})
        await asyncio.sleep(0.6)
        info = await browser.eval("""(() => ({
          h: Math.round(document.body.scrollHeight),
          w: Math.round(document.documentElement.scrollWidth),
          sections: document.querySelectorAll('.sec, .end').length,
        }))()""")
        print(f"[..] 打印媒体下 {info['sections']} 节，{info['w']}x{info['h']}")

        # 整页高约 8000px，分三段截，避免单张图过大看不清
        third = info["h"] // 3 + 1
        for i in range(3):
            await browser.send("Emulation.setDeviceMetricsOverride", {
                "width": info["w"], "height": min(3000, third),
                "deviceScaleFactor": 1, "mobile": False,
            })
            await browser.send("Runtime.evaluate", {
                "expression": f"window.scrollTo(0, {i * third})",
            })
            await asyncio.sleep(0.3)
            target = OUT.with_name(f"talk-print-{i + 1}.png")
            await browser.shot(str(target))
            print(f"[ok] {target.name}")
        return 0
    finally:
        await browser.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run()))
