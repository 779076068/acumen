"""把分享会滚动页导出成 PDF。

和 export_share_pdf.py 的区别：那个导的是 7 页翻页 deck（按 .slide 分页），
这个是滚动式单页（按 .sec / .end 分段），靠 `?static=1` 关掉进场动画再打印。

    python tools/export_talk_pdf.py

默认先起本地服务不需要：直接读 file:// 即可（图片是 base64 内嵌的）。
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "talk-202612-ai-collab" / "index.html"
OUT = ROOT / "docs" / "talk-202612-ai-collab" / "分享会.pdf"


def file_url(path: Path) -> str:
    return "file:///" + path.as_posix().lstrip("/")


async def run(url: str, out: Path) -> int:
    browser = Browser(width=1440, height=900, port=9793)
    await browser.start()
    try:
        await browser.goto(url, 3.0)

        # 1) 检查：动效已关闭、所有分节都可见、没有横向溢出
        state = await browser.eval("""(() => {
          const secs = [...document.querySelectorAll('.sec, .end')];
          const hidden = secs.filter(s => getComputedStyle(s).visibility === 'hidden');
          const overflow = document.documentElement.scrollWidth - window.innerWidth;
          const imgs = [...document.images];
          return {
            sections: secs.length,
            hidden: hidden.length,
            overflow: Math.round(overflow),
            imgs: imgs.length,
            broken: imgs.filter(i => !i.complete || i.naturalWidth === 0).length,
            static: document.documentElement.classList.contains('static'),
            height: Math.round(document.body.scrollHeight),
          };
        })()""")
        print(f"[..] 分节 {state['sections']}，图片 {state['imgs']}，整页高 {state['height']}px")
        if state["hidden"]:
            print(f"[x] 有 {state['hidden']} 节不可见")
            return 1
        if state["broken"]:
            print(f"[x] 有 {state['broken']} 张图没加载出来")
            return 1
        if state["overflow"] > 2:
            print(f"[x] 横向溢出 {state['overflow']}px，打印会被裁")
            return 1
        if not state["static"]:
            print("[x] 没进 static 模式，动画会让打印出来是空白")
            return 1
        print("[ok] 静态模式、分节齐全、图片全加载、无横向溢出")

        # 2) 打印
        result = await browser.send("Page.printToPDF", {
            "printBackground": True,
            "preferCSSPageSize": False,
            "paperWidth": 8.27,      # A4 横向放不下，这里用纵向 A4
            "paperHeight": 11.69,
            "marginTop": 0.39, "marginBottom": 0.39,
            "marginLeft": 0.39, "marginRight": 0.39,
            "scale": 0.72,           # 1120px 内容缩到 A4 宽度内
        })
        data = base64.b64decode(result["data"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        print(f"[ok] 已导出 {out}（{len(data) / 1024 / 1024:.1f} MB）")
        return 0
    finally:
        await browser.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="导出分享会滚动页为 PDF")
    parser.add_argument("--url", default="")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    url = args.url or (file_url(PAGE) + "?static=1")
    return asyncio.run(run(url, Path(args.out)))


if __name__ == "__main__":
    raise SystemExit(main())
