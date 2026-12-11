"""视觉增强层（static/polish.css + 概览/运行结果的新可视化）的专项回归检查。

只覆盖改动面：启动器底部、概览能力地图、运行结果步骤瀑布，以及
7 个页面 × 3 种视口 × 4 档字号的无横向溢出、无 JS 运行时错误。

依赖：控制台已在 8770 端口运行（`va serve --port 8770`）。
用法：python tools/verify_polish.py
"""
import asyncio, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8770"
PWD = re.search(r"密码：(.+)", (ROOT / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")).group(1).strip()

PAGES = {
    "overview": ("overview", "!!document.querySelector('#view-overview.active .hero h1')"),
    "data": ("data/datasets", "!!document.querySelector('#view-data.active .asset-card')"),
    "workflows": ("workflows/audit-labels", "!!document.querySelector('#view-workflows.active #wf-detail .wf-steps')"),
    "skills": ("skills", "!!document.querySelector('#view-skills.active .skill-card')"),
    "settings": ("settings/appearance", "!!document.querySelector('#view-settings.active .setting-row')"),
    "runs": ("runs", "!!document.querySelector('#view-runs.active #run-list')"),
}

CATCH = """
window.__errs = [];
window.addEventListener('error', e => window.__errs.push('error: ' + (e.message || e.type)));
window.addEventListener('unhandledrejection', e => window.__errs.push('rejection: ' + (e.reason && e.reason.message || e.reason)));
"""

failures = []


def check(cond, label):
    if cond:
        print(f"  ok   {label}")
    else:
        print(f"  FAIL {label}")
        failures.append(label)


async def wait(browser, expr, timeout=18):
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if await browser.eval(expr):
            return True
        await asyncio.sleep(0.15)
    return False


async def main():
    b = Browser(1600, 1000, port=9391)
    await b.start()
    try:
        await b.resize(1600, 1000)
        await b.login(BASE, "admin", PWD)
        await b.send("Page.addScriptToEvaluateOnNewDocument", {"source": CATCH})

        for theme in ("dark", "light"):
            print(f"\n== 主题 {theme} ==")
            await b.goto(f"{BASE}/?theme={theme}&motion=off", 2.2)
            # 每次都强制回到启动器（上一轮已选项目，localStorage 会直接进工作台）
            await b.eval("localStorage.removeItem('va-project-v1')")
            await b.goto(f"{BASE}/?theme={theme}&motion=off#/launcher", 2.2)

            # 启动器
            check(await wait(b, "document.body.dataset.view === 'launcher'"), "启动器渲染")
            check(await b.eval("document.querySelectorAll('#view-launcher .launcher-foot > div').length === 3"),
                  "启动器底部三张主张卡")
            check(await b.eval("!!document.querySelector('#view-launcher .launcher-sign')"), "启动器签名行")

            await b.eval("document.querySelector('.launch-card[data-action=\"project-open\"]')?.click()")
            check(await wait(b, "document.body.dataset.view === 'overview'"), "进入项目")

            # 概览：能力地图新结构
            check(await wait(b, "document.querySelectorAll('#view-overview .cap-strip i').length > 3"), "能力占比条")
            check(await b.eval("[...document.querySelectorAll('#view-overview .cap-item')].every(e => e.style.getPropertyValue('--cap-heat') !== '')"),
                  "能力卡热度变量已写入")

            # 运行详情：步骤瀑布
            await b.eval("location.hash = '#/runs'")
            await wait(b, "!!document.querySelector('#run-list [data-id]')")
            await b.eval("document.querySelector('#run-list [data-id]')?.click()")
            await wait(b, "!!document.querySelector('#run-main [data-run-tab=\"results\"]')")
            await b.eval("document.querySelector('#run-main [data-run-tab=\"results\"]')?.click()")
            await asyncio.sleep(0.8)
            bars = await b.eval("document.querySelectorAll('#run-main .step-waterfall i').length")
            steps = await b.eval("document.querySelectorAll('#run-main .step-result').length")
            check(bars == steps and bars > 0, f"步骤瀑布段数 {bars} == 步骤数 {steps}")
            check(await b.eval("!!document.querySelector('#run-main .waterfall-legend')"), "瀑布图例")

            # 七个页面：三种视口 + 无横向溢出
            for w, h in ((1600, 1000), (1920, 1080), (430, 900)):
                await b.resize(w, h)
                await asyncio.sleep(0.25)
                for name, (route, ready) in PAGES.items():
                    await b.eval(f"location.hash = '#/{route}'")
                    ok = await wait(b, ready)
                    over = await b.eval("document.querySelector('main').scrollWidth - document.querySelector('main').clientWidth")
                    check(ok and over <= 1, f"{name} @{w}x{h} 渲染且无横向溢出（溢出 {over}px）")

            await b.resize(1600, 1000)

            # 字号四档
            for scale in ("small", "normal", "large", "xlarge"):
                await b.eval(f"window.VATheme.setFont('{scale}')")
                await asyncio.sleep(0.3)
                bad = []
                for name, (route, ready) in PAGES.items():
                    await b.eval(f"location.hash = '#/{route}'")
                    await wait(b, ready)
                    over = await b.eval("document.querySelector('main').scrollWidth - document.querySelector('main').clientWidth")
                    if over > 1:
                        bad.append(f"{name}({over}px)")
                check(not bad, f"字号档 {scale} 无溢出 {bad or ''}")
            await b.eval("window.VATheme.setFont('normal')")

            # 样式表与 JS 报错
            loaded = await b.eval("""[...document.styleSheets].map(s => (s.href || '').split('/').pop().split('?')[0])""")
            check("polish.css" in loaded, f"polish.css 已加载：{loaded}")
            errs = await b.eval("window.__errs || []")
            check(not errs, f"无 JS 运行时错误 {errs[:3] if errs else ''}")

            # 增强层确实生效（取几个可计算特征）
            await b.eval("location.hash = '#/overview'")
            await wait(b, "!!document.querySelector('#view-overview.active .hero h1')")
            hero_after = await b.eval("getComputedStyle(document.querySelector('.hero-visual'), '::before').animationName")
            check(hero_after == "fxScan", f"hero 扫描线动画已应用（{hero_after}）")
            rail = await b.eval("getComputedStyle(document.querySelector('#nav .nav-btn.active'), '::before').boxShadow")
            check(rail != "none", "侧栏选中光轨已应用")

    finally:
        await b.close()

    print("\n" + ("全部通过" if not failures else f"失败 {len(failures)} 项：{failures}"))
    return 1 if failures else 0


sys.exit(asyncio.run(main()))
