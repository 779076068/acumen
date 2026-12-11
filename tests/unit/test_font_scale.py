"""字号缩放：CSS 可缩放、偏好可持久化、首帧不跳变。"""

from __future__ import annotations

import re
from pathlib import Path

STATIC = Path(__file__).resolve().parents[2] / "src" / "visionagent" / "server" / "static"


def _read(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


def test_no_hardcoded_px_font_sizes_left():
    """字号必须走 --fs，否则设置里的档位对它们无效。

    `font-size: 0` 例外：它表示"不显示这段文字"（比如收起侧栏时藏掉徽标数字），
    零不需要跟着档位缩放。
    """
    offenders: dict[str, list[str]] = {}
    for name in ("style.css", "views.css"):
        text = _read(name)
        hard = [
            line.strip() for line in text.splitlines()
            if re.search(r"font-size:\s*[1-9]", line)
        ]
        shorthand = [
            line.strip() for line in text.splitlines()
            if re.search(r"font:\s*(?:\d{3}\s+)?[1-9]", line)
        ]
        if hard or shorthand:
            offenders[name] = (hard + shorthand)[:5]
    assert not offenders, f"仍有写死的字号：{offenders}"


def test_root_declares_scale_variable():
    css = _read("style.css")
    assert re.search(r":root\s*\{[^}]*--fs:\s*1", css), "缺少 --fs 默认值"
    # 字号形如 calc(14px * var(--fs))
    assert css.count("var(--fs)") > 40
    assert "calc(16px * var(--fs))" in css, "正文字号也应参与缩放"
    # 两个样式表都要覆盖，避免只有主体缩放、页面布局没缩放
    assert _read("views.css").count("var(--fs)") > 100


def test_theme_module_owns_font_preference():
    theme = _read("theme.js")
    assert "va-font-scale" in theme
    assert "setFont: setFont" in theme
    for key in ("small", "normal", "large", "xlarge"):
        assert key in theme, f"缺少档位 {key}"
    # 本地偏好优先，URL 仅首次默认（否则点了按钮不会生效）
    assert "read(STORE_FONT, queryFont() || 'normal')" in theme
    assert "root.style.setProperty('--fs'" in theme


def test_boot_script_sets_scale_before_stylesheets():
    html = _read("index.html")
    script_at = html.find("va-font-scale")
    css_at = html.find('rel="stylesheet"')
    assert script_at != -1, "首屏脚本没有处理字号偏好"
    assert script_at < css_at, "字号必须在样式表之前落地，否则会闪一下再跳变"


def test_settings_page_offers_four_steps():
    app = _read("app.js")
    for key in ("small", "normal", "large", "xlarge"):
        assert f"fontChoice('{key}'" in app, f"设置页缺少档位 {key}"
    assert "data-font-label" in app
    assert "data-font-group" in app


def test_virtual_list_row_height_can_follow_font():
    """行高写死会被放大后的文字撑破，必须支持每次重新取值。"""
    lib = _read("virtual-list.js")
    assert "typeof rowHeight === 'function'" in lib
    app = _read("app.js")
    assert "scaledRow(84)" in app and "scaledRow(79)" in app
    views = _read("views.css")
    assert "height: calc(80px * var(--fs))" in views
    assert "height: calc(73px * var(--fs))" in views


def test_font_scales_are_monotonic():
    """档位必须递增，否则「大」比「标准」还小就闹笑话了。"""
    theme = _read("theme.js")
    match = re.search(r"FONT_SCALES = \{([^}]+)\}", theme)
    assert match, "找不到档位表"
    pairs = re.findall(r"(\w+):\s*([\d.]+)", match.group(1))
    values = [float(v) for _, v in pairs]
    assert len(pairs) == 4
    assert values == sorted(values), "档位顺序不对"
    assert 0.8 < values[0] and values[-1] < 1.3, "缩放幅度应保持克制"
