"""把 deck 打成单文件 HTML：`docs/share-acumen.html`。

为什么需要：
`src/visionagent/server/static/share/index.html` 是**服务端页面**，字体和截图都是
相对路径（`../assets/fonts/...`、`img/results-panel.png`）。双击打开会因为
`file://` 下解析不到而掉字体、掉图，看起来就和 PDF 不一样了。

这个脚本把外部资源全部转成 data URI 内嵌，产出一个**自包含**的同款页面：
双击就能开，发给别人也能开，和 `docs/share-acumen.pdf` 的 7 页一致。

用法：
    python tools/build_share_html.py

校验（两边逐页像素比对）：
    python tools/verify_share_html.py
"""

from __future__ import annotations

import base64
import mimetypes
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "visionagent" / "server" / "static"
SOURCE = STATIC / "share" / "index.html"
OUT = ROOT / "docs" / "share-acumen.html"

# 需要内嵌的扩展名 → MIME
TYPES = {
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def data_uri(path: Path) -> str:
    mime = TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    raw = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{raw}"


def resolve(base_dir: Path, ref: str) -> Path | None:
    """把页面里的相对路径解析成磁盘文件；解析不到就返回 None。"""
    if not ref or ref.startswith(("data:", "http://", "https://", "#", "//")):
        return None
    clean = ref.split("?", 1)[0].split("#", 1)[0]
    candidate = (base_dir / clean).resolve()
    return candidate if candidate.is_file() else None


def inline(html: str, base_dir: Path, *, verbose: bool = True) -> tuple[str, list[str]]:
    """把 src= / href= / url(...) 指向的本地文件替换成 data URI。"""
    replaced: list[str] = []
    missing: list[str] = []

    # 1) url(...) —— @font-face 里的字体
    def _url(m: re.Match[str]) -> str:
        ref = m.group(1).strip().strip('"\'')
        # 已经是 data URI 的直接放过：噪点纹理里就嵌了一个 svg，
        # 它内部还有 `url(#n)` 滤镜引用，不能被当成文件路径
        if ref.startswith("data:") or ref.startswith("#"):
            return m.group(0)
        path = resolve(base_dir, ref)
        if path is None:
            missing.append(ref)
            return m.group(0)
        replaced.append(ref)
        return f'url("{data_uri(path)}")'

    html = re.sub(r"url\(([^)]+)\)", _url, html)

    # 2) src="..." / href="..." —— 图片、图标
    def _attr(m: re.Match[str]) -> str:
        attr, ref = m.group(1), m.group(2)
        path = resolve(base_dir, ref)
        if path is None:
            missing.append(ref)
            return m.group(0)
        replaced.append(ref)
        return f'{attr}="{data_uri(path)}"'

    html = re.sub(r'\b(src|href)="([^"]+)"', _attr, html)

    if verbose:
        for ref in replaced:
            print(f"  内嵌 {ref}")
        for ref in missing:
            print(f"  [跳过] {ref}（不是本地文件或不存在）")
    return html, missing


def main() -> int:
    if not SOURCE.is_file():
        print(f"[x] 源文件不存在：{SOURCE}")
        return 1

    print(f"[1/3] 读取 {SOURCE.relative_to(ROOT)}")
    html = SOURCE.read_text(encoding="utf-8")
    slides = len(re.findall(r'<section class="slide[^"]*"', html))
    print(f"      {slides} 张幻灯片，{len(html.encode('utf-8')) / 1024:.0f} KB")

    print("[2/3] 内嵌外部资源")
    html, missing = inline(html, SOURCE.parent)

    # 剩下的 http(s) 外链必须为零，否则现场断网就废
    external = re.findall(r'"(https?://[^"]+)"', html)
    if external and not all("www.w3.org" in e for e in external):
        print(f"[x] 还有外链：{external[:3]}")
        return 1

    print("[3/3] 写出")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    size = OUT.stat().st_size / 1024 / 1024
    print(f"[ok] {OUT.relative_to(ROOT)}（{size:.2f} MB，单文件，双击可开）")

    if missing:
        print(f"[!] 有 {len(missing)} 个引用没内嵌：{sorted(set(missing))[:5]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
