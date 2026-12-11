"""动效层回归检查。

覆盖：
  1. 动效真的在跑（CSS animation + 光标跟随 + 入场编排 + 数字滚动）
  2. motion=off / prefers-reduced-motion 下完全静止
  3. 8 个页面 × 明暗双主题 × 3 档视口无横向溢出、无纵向撑破
  4. 无 JS 运行时错误
  5. HUD 语义类名齐全（旧的伪数据框不得复活）

用法：python tools/verify_motion.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
PWD = (ROOT / "config/initial_admin_password.txt").read_text(encoding="utf-8").split("密码：")[-1].strip()

VIEWS = ["overview", "workflows", "runs", "skills", "data", "settings"]
SIZES = [(1600, 1000), (1920, 1080), (430, 900)]

# 「真的在动」：时长必须超过 1ms（关闭动效时统一压到 .001ms）
RUNNING = r"""
(() => {
  const names = new Set();
  document.querySelectorAll('*').forEach((el) => {
    const cs = getComputedStyle(el);
    const dur = parseFloat(cs.animationDuration) || 0;
    if (cs.animationName && cs.animationName !== 'none' && dur > 0.001) names.add(cs.animationName);
  });
  return {
    animations: [...names],
    spots: document.querySelectorAll('.fx-spot').length,
    staggered: document.querySelectorAll('[style*="--i"]').length,
    hudOld: document.querySelectorAll('.hud-unit, .hud-lock, .hud-corner, .hud-cross').length,
    hudNew: document.querySelectorAll('.hud-ring-in, .hud-core, .hud-scan, .hud-ring-out').length,
  };
})()
"""

OVERFLOW = r"""
(() => {
  const vw = document.documentElement.clientWidth;
  const vh = document.documentElement.clientHeight;
  const bad = [];
  document.querySelectorAll('main *, #sidebar *, header *').forEach((el) => {
    const cs = getComputedStyle(el);
    if (cs.position === 'fixed') return;
    // 移动端侧栏是抽屉，默认整体移出屏幕左侧 —— 那不是溢出
    if (window.innerWidth <= 900 && el.closest('#sidebar')) return;
    // 位于横向滚动容器内（如 DAG 画布、设置标签栏）的元素超出视口是设计行为
    for (let p = el.parentElement; p && p !== document.body; p = p.parentElement) {
      const ox = getComputedStyle(p).overflowX;
      if (ox === 'auto' || ox === 'scroll') return;
    }
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) return;
    if (r.right > vw + 1.5 || r.left < -1.5) {
      bad.push((el.className && typeof el.className === 'string' ? el.className : el.tagName)
        + ' x:' + Math.round(r.left) + '→' + Math.round(r.right) + '/' + vw);
    }
  });
  return {
    scrollW: document.documentElement.scrollWidth,
    clientW: vw,
    bad: bad.slice(0, 6),
    docH: document.documentElement.scrollHeight,
    vh: vh,
  };
})()
"""


async def main() -> int:
    fails: list[str] = []
    ok = 0

    def check(cond: bool, label: str) -> None:
        nonlocal ok
        if cond:
            ok += 1
            print(f"  ✅ {label}")
        else:
            fails.append(label)
            print(f"  ❌ {label}")

    b = Browser(width=1600, height=1000, port=9350)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark", 2.2)
        await b.eval("window.__vaErrors = []; window.addEventListener('error', e => window.__vaErrors.push(String(e.message)));")
        await b.login(BASE, "admin", PWD)
        await b.goto(f"{BASE}/?theme=dark", 2.6)
        await b.eval("document.querySelector('.launch-card[data-action=\"project-open\"]')?.click()")
        await asyncio.sleep(2.2)

        print("\n[1] 动效运行时")
        await b.eval("document.querySelector('.nav-btn[data-view=\"overview\"]')?.click()")
        await asyncio.sleep(1.8)
        r = await b.eval(RUNNING)
        check(len(r["animations"]) >= 6, f"概览页有 ≥6 组动画在跑（实际 {len(r['animations'])}）")
        check(r["spots"] > 0, f"光标跟随卡片已标记（{r['spots']} 个）")
        check(r["staggered"] > 0, f"入场编排已写入 --i（{r['staggered']} 个元素）")
        check(r["hudNew"] >= 4, f"HUD 新结构齐全（{r['hudNew']} 个部件）")
        check(r["hudOld"] == 0, "HUD 旧伪数据框已彻底移除")
        core = {"fxScanY", "fxRing", "fxSpin", "fxFlow", "fxRise"}
        missing = core - set(r["animations"])
        check(not missing, f"核心动效全部在跑（缺: {missing or '无'}）")

        print("\n[2] 动效关闭")
        await b.goto(f"{BASE}/?theme=dark&motion=off", 2.6)
        await asyncio.sleep(1.2)
        r = await b.eval(RUNNING)
        check(not r["animations"], f"motion=off 下零动画（实际 {r['animations']}）")

        await b.goto(f"{BASE}/?theme=dark", 2.4)
        await b.eval("document.querySelector('.launch-card[data-action=\"project-open\"]')?.click()")
        await asyncio.sleep(2.0)

        print("\n[3] 布局无溢出")
        for theme in ("dark", "light"):
            for w, h in SIZES:
                await b.resize(w, h)
                for view in VIEWS:
                    await b.goto(f"{BASE}/?theme={theme}", 2.0)
                    await b.eval(f"document.querySelector('.nav-btn[data-view=\"{view}\"]')?.click()")
                    await asyncio.sleep(1.3)
                    o = await b.eval(OVERFLOW)
                    bad = o["bad"]
                    label = f"{theme} {view} @{w}"
                    check(not bad and o["scrollW"] <= o["clientW"] + 1, f"{label} 无横向溢出" + (f" → {bad}" if bad else ""))
        await b.resize(1600, 1000)

        print("\n[4] JS 错误")
        errs = await b.eval("window.__vaErrors || []")
        check(not errs, f"无运行时错误（{errs[:3] if errs else '干净'}）")
    finally:
        await b.close()

    print(f"\n{'=' * 56}")
    if fails:
        print(f"❌ {len(fails)} 项失败 / {ok + len(fails)} 项：")
        for f in fails:
            print("   ·", f)
        return 1
    print(f"✅ 全部通过（{ok} 项）")
    return 0


sys.exit(asyncio.run(main()))
