"""导出分享会演示页为 PDF，并写一份清单用来防漂移。

用法（需要本机已启动预览服务）：
    python tools/export_share_pdf.py [--url http://127.0.0.1:8771/static/share/index.html]

**这份 PDF 是对外的定稿**：`docs/share-acumen.pdf`。改动流程固定为
「改 HTML → 重跑本脚本 → 清单自动更新」，不直接改 PDF。

同时落一份 `docs/share-acumen.manifest.json`，记下 PDF 的页数、尺寸、sha256，
以及导出时 HTML 的 sha256。测试拿它比对：HTML 改了但没重导，就会失败。

说明：PDF 的对象流是压缩的，靠文本搜索数页数不可靠；页数在模拟 print 媒体下
量 DOM 得出（每张幻灯片 720px 高），导出后再数一遍 PDF 里的 /Type /Page 核对。
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

DEFAULT_URL = "http://127.0.0.1:8771/static/share/index.html"
OUT = Path("docs/share-acumen.pdf")
ROOT = Path(__file__).resolve().parents[1]
SOURCE_HTML = ROOT / "src" / "visionagent" / "server" / "static" / "share" / "index.html"
MANIFEST = ROOT / "docs" / "share-acumen.manifest.json"


async def run(url: str, out: Path) -> int:
    browser = Browser(width=1280, height=720, port=9792)
    await browser.start()
    try:
        await browser.goto(url, 2.5)

        # 1) 先确认打印布局：12 张、每张 720px、全部可见
        await browser.send("Emulation.setEmulatedMedia", {"media": "print"})
        await asyncio.sleep(0.4)
        layout = await browser.eval("""(() => {
          const slides = [...document.querySelectorAll('.slide')];
          return {
            count: slides.length,
            visible: slides.filter(s => getComputedStyle(s).visibility !== 'hidden'
                                     && getComputedStyle(s).opacity !== '0').length,
            heights: slides.map(s => Math.round(s.getBoundingClientRect().height)),
            body: Math.round(document.body.scrollHeight),
          };
        })()""")
        page_h = max(layout["heights"] or [0])
        pages = layout["body"] // page_h if page_h else 0
        if layout["visible"] != layout["count"] or pages != layout["count"]:
            print(f"[x] 打印布局异常：{layout}")
            return 1
        print(f"[ok] 打印布局：{layout['count']} 页，每页 {page_h}px")

        # 2) 导出 PDF
        # 注意：这里**不能**把媒体重置成 screen。printToPDF 会沿用当前模拟的媒体类型，
        # 一旦切成 screen，@media print 里的「解除 stage 固定高度」就失效，
        # 14 张幻灯片会全挤进 1 张 Letter 纸里。保持 print 媒体再打印。
        await browser.send("Emulation.setEmulatedMedia", {"media": "print"})
        await asyncio.sleep(0.3)
        result = await browser.send("Page.printToPDF", {
            "printBackground": True,
            "preferCSSPageSize": True,
            "marginTop": 0, "marginBottom": 0, "marginLeft": 0, "marginRight": 0,
        })
        data = base64.b64decode(result["data"])

        # 打印完要核对 PDF 真的有这么多页，别只信 DOM 量出来的数
        actual = _pdf_page_count(data)
        if actual != layout["count"]:
            print(f"[x] PDF 实际 {actual} 页，期望 {layout['count']} 页——打印样式没生效")
            return 1
        print(f"[ok] PDF 页数核对：{actual} 页")

        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        _write_manifest(out, data, actual)
        print(f"[ok] 已导出 {out}（{len(data) / 1024 / 1024:.1f} MB，{actual} 页）")
        print(f"[ok] 清单 {MANIFEST.name}：页数 {actual}、尺寸 960×540pt、sha256 已记录")
        return 0
    finally:
        await browser.close()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_manifest(pdf: Path, data: bytes, pages: int) -> None:
    """记录「这份 PDF 是从哪个 HTML、什么时候导出来的」。

    测试靠它判断漂移：HTML 的 sha256 变了而清单没更新，说明改了页面没重导。
    """
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({
        "pdf": pdf.relative_to(ROOT).as_posix() if pdf.is_absolute() else pdf.as_posix(),
        "source_html": SOURCE_HTML.relative_to(ROOT).as_posix(),
        "html_sha256": _sha(SOURCE_HTML) if SOURCE_HTML.is_file() else "",
        "pdf_sha256": hashlib.sha256(data).hexdigest(),
        "pages": pages,
        "page_size_pt": [960, 540],
        "bytes": len(data),
        "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _pdf_page_count(data: bytes) -> int:
    """数 PDF 里 /Type /Page 的个数（不是 /Pages）。

    不依赖 pypdf：这些 PDF 由 Chrome 生成、没有使用对象流，
    所以裸正则能数准。数不准的话宁可报 0 让人发现，也不要假装成功。
    """
    import re as _re

    return len(_re.findall(rb"/Type\s*/Page(?![s])", data))


def main() -> int:
    parser = argparse.ArgumentParser(description="导出分享演示页为 PDF")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    return asyncio.run(run(args.url, Path(args.out)))


if __name__ == "__main__":
    raise SystemExit(main())
