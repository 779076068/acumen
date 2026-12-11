"""分享会演示页：离线可用、页数完整、不引外链。"""

from __future__ import annotations

import re
from pathlib import Path

DECK = (Path(__file__).resolve().parents[2]
        / "src" / "visionagent" / "server" / "static" / "share" / "index.html")


def _html() -> str:
    assert DECK.is_file(), "演示页不存在"
    return DECK.read_text(encoding="utf-8")


def test_deck_has_expected_slide_count():
    html = _html()
    # 只统计真正的幻灯片容器，避免把样式里的类名算进去
    count = len(re.findall(r'<section class="slide[^"]*"', html))
    assert count == 7, f"幻灯片数量是 {count}，期望 7（封面 + 6 页正文；已按“言简意赅”砍掉逐条提升页）"


def test_deck_stays_offline():
    html = _html()
    assert not re.search(r'(?:src|href)="https?://', html), "演示页不应引用外部资源"
    assert "fonts/visionagent-sans.woff2" in html, "应使用内嵌字体以保证在不同机器上观感一致"
    assert "assets/brand/acumen-mark" in html, "页头应使用品牌标"


def test_deck_has_presenter_controls():
    html = _html()
    for key in ("ArrowRight", "ArrowLeft", "Home", "End"):
        assert key in html, f"缺少键盘导航：{key}"
    assert "printToPDF" not in html  # 导出靠浏览器打印，不内嵌脚本
    assert "@media print" in html, "缺少打印样式"
    assert "prefers-reduced-motion" in html, "缺少动效降级"
    assert 'id="notes"' in html, "缺少演讲者备注面板"
    assert "toggleNotes" in html and "case 'n'" in html, "备注没有快捷键"


def test_every_slide_has_speaker_notes():
    """备注是逐页对应的数组，页数与幻灯片必须一致，否则讲到一半会对不上。"""
    html = _html()
    slides = len(re.findall(r'<section class="slide[^"]*"', html))
    block = html.split("var NOTES = [", 1)[1].split("];", 1)[0]
    # 每个元素带 /* NN */ 编号标记，编号必须从 01 连续排到页数
    marks = re.findall(r"/\* (\d\d) \*/", block)
    assert len(marks) == slides, f"备注 {len(marks)} 条，幻灯片 {slides} 页"
    assert marks == [f"{i:02d}" for i in range(1, slides + 1)], f"备注编号不连续：{marks}"


def test_deck_print_layout_is_uncapped():
    """打印时必须解除舞台的固定高度与裁剪，否则多页会被裁成一两张。"""
    html = _html()
    print_block = html.split("@media print", 1)[1].split("@media", 1)[0]
    assert "height: auto" in print_block and "overflow: visible" in print_block
    assert "#notes" in print_block, "打印时备注面板必须隐藏"


def test_deck_images_are_local_and_exist():
    """有截图时必须是本地相对路径且文件真实存在，否则现场会开天窗。

    7 页精简版把逐条提升页砍掉后暂时没有截图；这条只在有图时校验。
    """
    html = _html()
    root = DECK.parent
    refs = re.findall(r'<img[^>]+src="([^"]+)"', html)
    for ref in refs:
        assert not ref.startswith(("http://", "https://", "data:")), f"不应引用外部图片：{ref}"
        assert (root / ref).is_file(), f"图片不存在：{ref}"


def test_deck_mentions_real_evidence():
    """数字必须来自真实运行，避免讲的时候被追问。

    token 跟着 deck 自己的说法走：目标页现在是「两段式」示例
    （抽 20 张 + vlm-4b 标注 → yolo26s 训 10 个 epoch 并存 pt），
    所以这里校验的是这组数字与产物名。
    """
    html = _html()
    for token in ("20", "vlm-4b", "mask-demo", "yolo26s", "10", "853", "run.json"):
        assert token in html, f"缺少真实数据：{token}"


def test_deck_theme_can_be_forced_by_query():
    """会议室太亮时用 ?theme=light 直接切，方便现场。"""
    html = _html()
    assert "get('theme')" in html
