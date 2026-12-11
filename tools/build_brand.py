"""品牌资产：从矢量真源派生 PNG 兜底图，并校验一致性。

矢量 `acumen-mark.svg`（大尺寸）与 `acumen-mark-small.svg`（≤38px，线宽更粗）是唯一真源；
PNG 只用于 apple-touch-icon、旧浏览器 favicon 与文档插图。

用法：
    python tools/build_brand.py           # 从 512 主图重算 256/128/64/32
    python tools/build_brand.py --check   # 只校验资产是否齐全
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BRAND = ROOT / "src" / "visionagent" / "server" / "static" / "assets" / "brand"
SOURCE = ROOT / "docs" / "brand" / "acumen-512.png"
SIZES = (256, 128, 64, 32)
BRAND_RED = (200, 16, 46)


def check() -> int:
    problems = []
    for name in ("acumen-mark.svg", "acumen-mark-small.svg"):
        path = BRAND / name
        if not path.is_file():
            problems.append(f"缺少矢量标 {name}")
        elif "#C8102E" not in path.read_text(encoding="utf-8").upper():
            problems.append(f"{name} 不是品牌红底")
    for size in SIZES:
        path = BRAND / f"acumen-{size}.png"
        if not path.is_file():
            problems.append(f"缺少 acumen-{size}.png")
            continue
        with Image.open(path) as image:
            if image.size != (size, size):
                problems.append(f"{path.name} 尺寸是 {image.size}")
            corner = image.convert("RGB").getpixel((1, 1))
            if corner != BRAND_RED:
                problems.append(f"{path.name} 底色不是品牌红（{corner}）")
    if problems:
        for item in problems:
            print(f"[x] {item}")
        return 1
    print("[ok] 品牌资产齐全（2 份矢量 + %d 档 PNG）" % len(SIZES))
    return 0


def build() -> int:
    if not SOURCE.is_file():
        print(f"[x] 缺少栅格化主图：{SOURCE}")
        print("    用浏览器把 acumen-mark-small.svg 以 512×512 截图为该文件后重跑。")
        return 1
    with Image.open(SOURCE) as raw:
        master = raw.convert("RGB")
    for size in SIZES:
        target = BRAND / f"acumen-{size}.png"
        master.resize((size, size), Image.LANCZOS).save(target, format="PNG", optimize=True)
        print(f"  {target.name}: {target.stat().st_size / 1024:.1f} KB")
    return check()


def main() -> int:
    if "--check" in sys.argv:
        return check()
    return build()


if __name__ == "__main__":
    raise SystemExit(main())
