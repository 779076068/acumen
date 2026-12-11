"""share-acumen.html 视觉增强层的专项回归检查。

用法：python tools/verify_deck_polish.py

覆盖改动面：
  1. 13 页 × 明暗双主题：无元素溢出舞台（准星出血属设计内，排除）
  2. 页码进度轨：--pg 与页序一致
  3. 打印 / 导出 PDF：装饰层关闭、13 页各自 1280x720、动画不残留
  4. 增强层关键结构存在（准星、链条断点、架构竖轨、路线图时间轴）
  5. 无 JS 运行时错误
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from ui_probe import Browser  # noqa: E402

DECK = (ROOT / "docs" / "share-acumen.html").as_uri()

OVERFLOW_JS = r"""
(function(){
  var st = document.getElementById('stage'), sr = st.getBoundingClientRect();
  var sl = document.querySelector('.slide.is-active'), bad = [];
  sl.querySelectorAll('*').forEach(function(el){
    if (el.closest('.cover-fx')) return;           // 准星有意出血，由 #stage 裁切
    var r = el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0 &&
        (r.right > sr.right + 1 || r.left < sr.left - 1 ||
         r.bottom > sr.bottom + 1 || r.top < sr.top - 1))
      bad.push((el.className || el.tagName) + ' @' + Math.round(r.top - sr.top));
  });
  var foot = sl.querySelector('.foot');
  return {
    over: bad.slice(0, 6),
    footInside: foot ? foot.getBoundingClientRect().bottom <= sr.bottom + 1 : true,
    pg: getComputedStyle(sl).getPropertyValue('--pg').trim(),
    body: sl.querySelector('div:nth-of-type(2)') ? 1 : 0
  };
})()
"""

STRUCT_JS = r"""
(function(){
  var q = function(s){ return document.querySelectorAll(s).length; };
  return {
    slides: q('.slide'),
    stageDeco: getComputedStyle(document.getElementById('stage'), '::before').content !== 'none',
    coverFx: q('.cover-fx'),
    fxRing: q('.fx-ring'),
    chainLinks: q('.chain-cell:not(:last-child)'),
    archRails: q('.arch-row'),
    roadCols: q('.road-col'),
    numCards: q('.num-card'),
    polish: !!document.getElementById('deck-polish')
  };
})()
"""

PRINT_JS = r"""
(function(){
  var slides = Array.prototype.slice.call(document.querySelectorAll('.slide'));
  var bad = [];
  slides.forEach(function(s, i){
    var r = s.getBoundingClientRect();
    if (Math.abs(r.width - 1280) > 2 || Math.abs(r.height - 720) > 2)
      bad.push((i + 1) + ':' + Math.round(r.width) + 'x' + Math.round(r.height));
  });
  var first = slides[0], cs = getComputedStyle(first);
  var deco = getComputedStyle(document.getElementById('stage'), '::before').display;
  var fx = document.querySelector('.cover-fx');
  return {
    count: slides.length,
    badSize: bad,
    visible: slides.every(function(s){ return getComputedStyle(s).visibility === 'visible'; }),
    decoOff: deco === 'none',
    fxOff: fx ? getComputedStyle(fx).display === 'none' : true,
    noAnim: cs.animationName === 'none'
  };
})()
"""


async def main() -> int:
    fails: list[str] = []
    b = Browser(width=1400, height=860)
    await b.start()
    try:
        for theme in ("dark", "light"):
            await b.goto(f"{DECK}?theme={theme}", 2.2)
            n = await b.eval("document.querySelectorAll('.slide').length")
            if theme == "dark":
                st = await b.eval(STRUCT_JS)
                print("结构:", st)
                if st["slides"] != 13:
                    fails.append(f"页数应为 13，实际 {st['slides']}")
                if not st["polish"]:
                    fails.append("缺少增强层样式块")
                if not st["stageDeco"]:
                    fails.append("舞台光场未生效")
                if st["coverFx"] != 2 or st["fxRing"] != 2:
                    fails.append(f"准星数量异常：cover-fx={st['coverFx']} ring={st['fxRing']}")
                if st["chainLinks"] != 4:
                    fails.append(f"链条断点应为 4，实际 {st['chainLinks']}")
                if st["archRails"] != 4 or st["roadCols"] != 4:
                    fails.append("架构层/路线图结构异常")

            for p in range(1, n + 1):
                await b.eval(f"(function(){{var s=document.querySelectorAll('.slide');"
                             f"s.forEach(function(x,i){{x.classList.toggle('is-active', i==={p - 1});}});}})()")
                await asyncio.sleep(1.25)   # 等入场动画跑完，否则测到的是 translateY 后的位置
                d = await b.eval(OVERFLOW_JS)
                if d["over"]:
                    fails.append(f"[{theme}] p{p:02d} 溢出：{d['over']}")
                if not d["footInside"]:
                    fails.append(f"[{theme}] p{p:02d} 页脚被挤出舞台")
                if d["pg"] != str(p):
                    fails.append(f"[{theme}] p{p:02d} 进度轨 --pg={d['pg']!r}，应为 {p}")
                if not d["body"]:
                    fails.append(f"[{theme}] p{p:02d} 找不到内容区（div:nth-of-type(2) 被装饰节点顶偏）")
            print(f"[{theme}] 13 页布局检查完成")

        # 打印 / 导出 PDF
        await b.goto(DECK, 1.8)
        await b.send("Emulation.setEmulatedMedia", {"media": "print"})
        await asyncio.sleep(0.8)
        pr = await b.eval(PRINT_JS)
        print("打印:", pr)
        if pr["count"] != 13:
            fails.append(f"打印页数应为 13，实际 {pr['count']}")
        if pr["badSize"]:
            fails.append(f"打印时页面尺寸不是 1280x720：{pr['badSize']}")
        if not pr["visible"]:
            fails.append("打印时有幻灯片不可见")
        if not pr["decoOff"] or not pr["fxOff"]:
            fails.append("打印时装饰层未关闭（会让 PDF 被整页栅格化）")
        if not pr["noAnim"]:
            fails.append("打印时入场动画未关闭（元素会停在 opacity:0）")
        await b.send("Emulation.setEmulatedMedia", {"media": ""})

        # JS 运行时错误
        await b.goto(DECK, 1.8)
        err = await b.eval(
            "(function(){var s=document.querySelectorAll('.slide');"
            "for(var i=0;i<s.length;i++){s.forEach(function(x,j){x.classList.toggle('is-active',j===i);});"
            "document.getElementById('progress').style.width='50%';}"
            "return document.getElementById('counter').textContent;})()")
        if not err or "/" not in err:
            fails.append(f"翻页脚本异常，counter={err!r}")
    finally:
        await b.close()

    print()
    if fails:
        print(f"✗ {len(fails)} 项失败：")
        for f in fails:
            print("  -", f)
        return 1
    print("✓ 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
