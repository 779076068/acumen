"""字体子集覆盖检查：界面静态文案用到的字必须都在内嵌字体里，否则会退回系统字体。"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[2] / "src" / "visionagent" / "server" / "static"
FONT_DIR = STATIC / "assets" / "fonts"
FONT = FONT_DIR / "visionagent-sans.woff2"
MANIFEST = FONT_DIR / "font-manifest.json"
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]")


def _cmap() -> set[str]:
    from fontTools.ttLib import TTFont

    font = TTFont(str(FONT), lazy=True)
    try:
        chars: set[str] = set()
        for table in font["cmap"].tables:
            chars.update(chr(code) for code in table.cmap)
        return chars
    finally:
        font.close()


def test_font_asset_and_license_present():
    assert FONT.is_file(), "缺少内嵌字体，请运行 python tools/build_font.py"
    assert FONT.stat().st_size < 3 * 1024 * 1024, "字体过大，首屏会变慢"
    assert (FONT_DIR / "OFL.txt").is_file(), "缺少 SIL OFL 授权文件"
    meta = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert meta["license"] == "SIL OFL 1.1"
    assert meta["file"] == FONT.name


def test_css_declares_embedded_font():
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert '@font-face' in css and "visionagent-sans.woff2" in css
    assert '"VisionAgent Sans"' in css
    # 中文标题不应再带负字距
    assert "letter-spacing: -.035em" not in (STATIC / "views.css").read_text(encoding="utf-8")


def test_ui_text_is_covered_by_font_subset():
    pytest.importorskip("fontTools")
    covered = _cmap()
    missing: dict[str, list[str]] = {}
    for name in ("app.js", "views.css", "index.html", "overview-view.js",
                 "workflow-view.js", "asset-view.js", "ui-kit.js", "manual.html"):
        text = (STATIC / name).read_text(encoding="utf-8")
        gaps = sorted({ch for ch in text if CJK.match(ch) and ch not in covered})
        if gaps:
            missing[name] = gaps
    assert not missing, f"这些字不在字体子集内：{missing}"
