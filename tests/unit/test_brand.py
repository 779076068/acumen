"""品牌：名称集中管理、图标资源齐全、界面上不再出现旧名。"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "src" / "visionagent" / "server" / "static"
BRAND_DIR = STATIC / "assets" / "brand"


def test_brand_constants_are_single_source():
    from visionagent import brand

    assert brand.PRODUCT_NAME == "Acumen"
    assert brand.PRODUCT_AUTHOR == brand.PRODUCT_NAME
    assert brand.PRODUCT_NAME in brand.PRODUCT_TITLE
    assert brand.PRODUCT_VENDOR == "Acumen"


def test_brand_assets_are_vector_first():
    """矢量是真源：两档线宽，小尺寸用更粗的一档，避免 16px 糊掉。"""
    big = BRAND_DIR / "acumen-mark.svg"
    small = BRAND_DIR / "acumen-mark-small.svg"
    assert big.is_file() and small.is_file()

    def stroke(path: Path) -> float:
        match = re.search(r'stroke-width="([\d.]+)"', path.read_text(encoding="utf-8"))
        assert match, f"{path.name} 没有 stroke-width"
        return float(match.group(1))

    assert stroke(small) > stroke(big), "小尺寸变体的线宽应当更粗"
    for path in (big, small):
        assert "#C8102E" in path.read_text(encoding="utf-8").upper()


def test_brand_png_fallbacks_are_small():
    for size in (32, 64, 128, 256):
        path = BRAND_DIR / f"acumen-{size}.png"
        assert path.is_file(), f"缺少 {path.name}"
        assert path.stat().st_size < 40 * 1024, f"{path.name} 过大"


def test_no_stale_icon_assets():
    leftovers = [p.name for p in BRAND_DIR.glob("*") if "dongwei" in p.name.lower()]
    assert not leftovers, f"旧图标没有清理：{leftovers}"


def test_index_uses_brand_icon_and_favicon():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "acumen-mark-small.svg" in html, "侧栏图标没有换"
    assert 'rel="icon"' in html and "acumen-mark-small.svg" in html, "缺少矢量 favicon"
    assert "acumen-64.png" in html, "缺少 PNG favicon 兜底"
    assert "<title>Acumen" in html
    assert ">Acumen</b>" in html


def test_brand_mark_helper_picks_variant_by_size():
    kit = (STATIC / "ui-kit.js").read_text(encoding="utf-8")
    marker = kit.split("export function brandMark")[1][:520]
    assert "acumen-mark-small.svg" in marker
    assert "acumen-mark.svg" in marker
    assert "big" in marker


@pytest.mark.parametrize("name", ["index.html", "app.js", "manual.html", "ui-kit.js"])
def test_no_legacy_brand_in_ui(name):
    """界面文案里不允许残留旧品牌名（包名/环境变量等技术标识另算）。"""
    text = (STATIC / name).read_text(encoding="utf-8")
    cleaned = text.replace("VisionAgent Sans", "").replace("visionagent-sans", "")
    for legacy in ("洞微", "DONGWEI"):
        assert legacy not in cleaned, f"{name} 仍有旧品牌名 {legacy}"
    assert not re.findall(r"VisionAgent(?!Error|Sans)", cleaned), f"{name} 仍有旧品牌名"


def test_python_side_uses_brand_constant():
    """报告与交付包是给客户看的，署名必须走常量。"""
    for rel in ("skills/viz/report.py", "skills/log/delivery.py", "skills/log/report.py"):
        text = (ROOT / "src" / "visionagent" / rel).read_text(encoding="utf-8")
        assert "PRODUCT_NAME" in text or "PRODUCT_AUTHOR" in text, rel
        assert "VisionAgent" not in text, f"{rel} 仍硬编码旧名"


def test_brand_build_script_checks_assets():
    script = (ROOT / "tools" / "build_brand.py").read_text(encoding="utf-8")
    assert "--check" in script
    assert "acumen-mark.svg" in script and "acumen-mark-small.svg" in script
