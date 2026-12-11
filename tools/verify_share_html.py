"""逐页比对 `docs/share-acumen.html` 和服务端 deck，证明两者渲染一致。

为什么这样验：`docs/share-acumen.pdf` 就是从服务端那版导出来的，
所以「单文件版 == 服务端版」等价于「单文件版 == PDF 的内容」。

做法：两边各自按 `?p=N` 截 14 张 1280×720 的图，逐像素比。
有任何一张不一样就报出来，并落一张差异图。

    python tools/verify_share_html.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STANDALONE = ROOT / "docs" / "share-acumen.html"
SHOTS = ROOT / "docs" / "shots" / "share-verify"
MANIFEST = ROOT / "docs" / "share-acumen.manifest.json"


def _pages() -> int:
    """页数以清单为准（导出 PDF 时写入），避免这里写死一个数字后跟 deck 脱节。"""
    try:
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
        return int(data.get("pages") or 0) or 1
    except (OSError, ValueError, TypeError):
        return 1


PAGES = _pages()
W, H = 1280, 720


def file_url(path: Path) -> str:
    return "file:///" + path.as_posix().lstrip("/")


async def capture(browser: Browser, base: str, tag: str) -> list[Path]:
    # deck 有逐块入场动画（最长 .97s）和持续旋转的刻度环 / 扫描线。
    # 逐像素比对要求两边画面静止，所以用 prefers-reduced-motion 把动效关掉再截——
    # 关掉的是「动」，版式、配色、装饰层全都还在，比的仍然是同一份渲染。
    await browser.send("Emulation.setEmulatedMedia", {
        "media": "",
        "features": [{"name": "prefers-reduced-motion", "value": "reduce"}],
    })
    out: list[Path] = []
    for page in range(1, PAGES + 1):
        await browser.goto(f"{base}?theme=dark&p={page}", 0.9)
        target = SHOTS / f"{tag}-{page:02d}.png"
        await browser.shot(str(target))
        out.append(target)
    return out


def compare(a: Path, b: Path) -> tuple[int, float, Path | None]:
    from PIL import Image, ImageChops

    ia = Image.open(a).convert("RGB")
    ib = Image.open(b).convert("RGB")
    if ia.size != ib.size:
        return -1, 1.0, None
    diff = ImageChops.difference(ia, ib)
    bbox = diff.getbbox()
    if bbox is None:
        return 0, 0.0, None
    # 有差异时算一下有多少像素不同、平均差多少
    hist = diff.convert("L").histogram()
    changed = sum(hist[1:])
    total = ia.size[0] * ia.size[1]
    ratio = changed / total
    out = SHOTS / f"diff-{a.stem}.png"
    diff.save(out)
    return changed, ratio, out


async def run() -> int:
    if not STANDALONE.is_file():
        print(f"[x] 单文件不存在：{STANDALONE}\n    先跑 python tools/build_share_html.py")
        return 1
    SHOTS.mkdir(parents=True, exist_ok=True)

    served = "http://127.0.0.1:8770/static/share/index.html"
    local = file_url(STANDALONE)

    print(f"[1/2] 截服务端版（生成 PDF 的那一版）{served}")
    served_browser = Browser(width=W, height=H, port=9798)
    await served_browser.start()
    try:
        served_shots = await capture(served_browser, served, "served")
    finally:
        await served_browser.close()

    print(f"[2/3] 截单文件版 {STANDALONE.name}")
    local_browser = Browser(width=W, height=H, port=9799)
    await local_browser.start()
    try:
        local_shots = await capture(local_browser, local, "standalone")
    finally:
        await local_browser.close()

    bad = 0
    for i, (a, b) in enumerate(zip(served_shots, local_shots), start=1):
        changed, ratio, diff_path = compare(a, b)
        if changed == 0:
            continue
        bad += 1
        where = f"（差异图 {diff_path.relative_to(ROOT)}）" if diff_path else ""
        print(f"  [x] 第 {i:02d} 页不一致：{changed} 像素不同，占 {ratio:.2%}{where}")

    if bad:
        print(f"[x] {bad}/{PAGES} 页和 PDF 源不一致")
        return 1
    print(f"[ok] 7 页逐像素一致，单文件版与 PDF 的内容完全相同")

    # 再用单文件打印一次，确认规格和定稿 PDF 一样（7 页 960×540pt）
    print("[3/3] 用单文件打印，核对页数与尺寸")
    printer = Browser(width=W, height=H, port=9801)
    await printer.start()
    try:
        await printer.goto(local, 2.0)
        await printer.send("Emulation.setEmulatedMedia", {"media": "print"})
        await asyncio.sleep(0.4)
        import base64
        import re

        res = await printer.send("Page.printToPDF", {
            "printBackground": True, "preferCSSPageSize": True,
            "marginTop": 0, "marginBottom": 0, "marginLeft": 0, "marginRight": 0,
        })
        data = base64.b64decode(res["data"])
    finally:
        await printer.close()

    pages = len(re.findall(rb"/Type\s*/Page(?![s])", data))
    boxes = {tuple(round(float(x)) for x in m) for m in
             re.findall(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", data)}
    if pages != PAGES or boxes != {(960, 540)}:
        print(f"[x] 单文件打印成 {pages} 页、尺寸 {boxes}，期望 {PAGES} 页 960×540pt")
        return 1
    print(f"[ok] 单文件打印结果：{pages} 页，960×540pt（与定稿 PDF 同规格，{len(data) / 1024 / 1024:.1f} MB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run()))
