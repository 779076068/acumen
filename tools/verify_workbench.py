"""在独立临时工作区验收控制台，并输出双主题截图。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from PIL import Image

from ui_probe import Browser

ROOT = Path(__file__).resolve().parents[1]
DEMO = "demo-yolo"


def local_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def wait_service(client: httpx.Client, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + 35
    while process.poll() is None and time.monotonic() < deadline:
        try:
            health = client.get("/api/health").json()
            assert health["skills"] >= 31 and health["workflows"] >= 8 and not health["load_errors"], health
            return
        except httpx.ConnectError:
            time.sleep(0.2)
    raise RuntimeError("本机验收服务未就绪")


def seed(client: httpx.Client, password: str, home: Path) -> tuple[str, str, str]:
    client.post("/api/auth/login", json={"username": "admin", "password": password}).raise_for_status()
    project_ids = []
    for name, description in [
        ("视觉质检演示", "使用合成图片验证人工标注、体检报告与离线交付。"),
        ("第二项目 · 隔离验证", "用于检查切换项目后的数据与权限。"),
    ]:
        body = client.post("/api/projects", json={"name": name, "description": description}).raise_for_status().json()
        project_ids.append(body["project"]["id"])
    client.post(
        f"/api/projects/{project_ids[0]}/assets",
        json={"type": "dataset", "name": DEMO, "source_path": str(home / "data" / "demo"), "copy": True},
    ).raise_for_status()
    operator_password = secrets.token_urlsafe(18)
    client.post("/api/users", json={
        "username": "operator", "password": operator_password, "display_name": "验收操作员", "role": "operator",
    }).raise_for_status()
    return *project_ids, operator_password


async def wait(browser: Browser, expression: str, timeout: float = 18):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = await browser.eval(expression)
        if value:
            return value
        await asyncio.sleep(0.12)
    details = await browser.eval("document.body.dataset.view + ' ' + document.querySelector('.view.active')?.innerText.slice(0, 360)")
    raise AssertionError(f"界面检查超时：{expression}\n{details}")


async def click(browser: Browser, selector: str) -> None:
    query = f"document.querySelector({json.dumps(selector)})"
    await wait(browser, f"!!{query} && !{query}.disabled && {query}.getClientRects().length > 0")
    await browser.eval(f"{query}.scrollIntoView({{block:'nearest'}})")
    rect = await browser.rect(selector)
    assert rect
    cx, cy = rect["x"] + rect["w"] / 2, rect["y"] + rect["h"] / 2
    viewport = await browser.eval("[innerWidth, innerHeight]")
    assert 0 <= cx <= viewport[0] and 0 <= cy <= viewport[1], (
        f"元素中心在视口外，真实点击会落空：{selector} at ({cx:.0f}, {cy:.0f})，视口 {viewport}"
    )
    await browser.click_at(cx, cy)


async def enter(browser: Browser, selector: str, text: str) -> None:
    query = f"document.querySelector({json.dumps(selector)})"
    await wait(browser, f"!!{query}")
    await browser.eval(f"{query}.focus(); {query}.select()")
    await browser.send("Input.insertText", {"text": text})


async def login(browser: Browser, username: str, password: str) -> None:
    await enter(browser, "#login-user", username)
    await enter(browser, "#login-pass", password)
    await click(browser, "#login-submit")


async def navigate(browser: Browser, route: str, ready: str) -> None:
    await browser.eval(f"location.hash = {json.dumps('#/' + route)}")
    await wait(browser, ready)


async def audit(browser: Browser, client: httpx.Client, project: str) -> str:
    await click(browser, '#view-data [data-action="asset-audit"]')
    await wait(browser, "document.querySelector('#wf-inputs [data-port=images]')?.value.includes('demo-yolo')")
    path = await browser.eval("document.querySelector('#wf-inputs [data-port=images]').value")
    await enter(browser, '#wf-inputs [data-port="images"]', "")
    await browser.eval("document.querySelector('#wf-inputs [data-port=images]').value = ''")
    await click(browser, '#wf-detail [data-action="wf-run"]')
    await wait(browser, "document.querySelector('#wf-inputs [data-port=images]').getAttribute('aria-invalid') === 'true'")
    await enter(browser, '#wf-inputs [data-port="images"]', path)
    await click(browser, '#wf-detail [data-action="wf-run"]')
    await wait(browser, "location.hash.startsWith('#/runs/') && document.querySelector('#run-progress progress')?.value === 7", 45)
    run_id = await browser.eval("decodeURIComponent(location.hash.split('/').at(-1))")
    detail = client.get(f"/api/runs/{run_id}").raise_for_status().json()
    assert detail["status"] == "succeeded" and detail["project"] == project
    assert detail["progress"] == {"done": 7, "total": 7} and detail["artifact_count"] > 0
    await click(browser, '#run-main [data-run-tab="events"]')
    await wait(browser, "document.querySelector('#event-console').innerText.includes('audit-labels')")
    await click(browser, '#run-main [data-run-tab="artifacts"]')
    await wait(browser, "document.querySelectorAll('#artifact-grid .art').length > 0")
    await click(browser, '[data-action="run-deliverable"]')
    await click(browser, "#dv-ok")
    await wait(browser, "!!document.querySelector('.delivery-row a[download]')")
    await click(browser, '[data-action="run-mode"][data-mode="delivery"]')
    await wait(browser, f"!!document.querySelector('#run-list [data-id={json.dumps(run_id)}]') && !!document.querySelector('.delivery-row a')")
    return run_id


async def screenshots(browser: Browser, run_id: str, output: Path) -> None:
    await wait(browser, "!document.querySelector('#toasts .toast')")
    pages = (
        ("overview", "overview", "!!document.querySelector('#view-overview.active .hero h1')"),
        ("data", "data/datasets", "!!document.querySelector('#view-data.active .asset-card')"),
        ("annotate", f"annotate/{DEMO}", "document.body.dataset.view==='annotate' && !!window.__ann?.img"),
        ("runs", f"runs/{run_id}", "!!document.querySelector('#view-runs.active #run-steps .step')"),
        ("workflows", "workflows/audit-labels", "!!document.querySelector('#view-workflows.active #wf-detail .wf-steps')"),
        ("skills", "skills", "!!document.querySelector('#view-skills.active .skill-card')"),
        ("settings", "settings/appearance", "!!document.querySelector('#view-settings.active .setting-row')"),
    )
    for width, height in ((1600, 1000), (1920, 1080)):
        await browser.resize(width, height)
        for theme in ("light", "dark"):
            await browser.eval(f"window.VATheme.set('{theme}')")
            for name, route, ready in pages:
                await navigate(browser, route, ready)
                await browser.eval("document.querySelector('main').scrollTop = 0; document.activeElement.blur()")
                await asyncio.sleep(0.14)
                assert await browser.eval("document.querySelector('main').scrollWidth <= document.querySelector('main').clientWidth + 1"), name
                target = output / f"{name}-{theme}-{width}x{height}.png"
                await browser.shot(str(target))
                with Image.open(target) as image:
                    assert image.size == (width, height), target


    await browser.resize(430, 900)
    mobile_pages = tuple(page for page in pages if page[0] in {"overview", "data", "runs", "workflows", "settings"})
    for theme in ("light", "dark"):
        await browser.eval(f"window.VATheme.set('{theme}')")
        for name, route, ready in mobile_pages:
            await navigate(browser, route, ready)
            await browser.eval("document.querySelector('main').scrollTop = 0; document.activeElement.blur()")
            await asyncio.sleep(0.1)
            assert await browser.eval("document.querySelector('main').scrollWidth <= document.querySelector('main').clientWidth + 1"), f"mobile-{name}"
            target = output / f"{name}-{theme}-430x900.png"
            await browser.shot(str(target))
            with Image.open(target) as image:
                assert image.size == (430, 900), target
    # 恢复桌面视口，避免后续按桌面坐标点击左侧导航时仍处于窄屏布局。
    await browser.resize(1600, 1000)

    # 字号档位：每一档都要能整体缩放，且不产生横向溢出或裁切
    base_size = await browser.eval("getComputedStyle(document.body).fontSize")
    seen: dict[str, float] = {}
    for scale in ("small", "normal", "large", "xlarge"):
        await browser.eval(f"window.VATheme.setFont('{scale}')")
        await asyncio.sleep(0.25)
        applied = await browser.eval("getComputedStyle(document.documentElement).getPropertyValue('--fs')")
        seen[scale] = float(str(applied).strip())
        for name, route, ready in pages:
            await navigate(browser, route, ready)
            assert await browser.eval(
                "document.querySelector('main').scrollWidth <= document.querySelector('main').clientWidth + 1"
            ), f"font-{scale}-{name}"
        await browser.eval("window.VATheme.setFont('normal')")
    assert seen["normal"] == 1.0, seen
    assert seen["small"] < seen["normal"] < seen["large"] < seen["xlarge"], seen
    await browser.eval("window.VATheme.setFont('normal')")
    assert await browser.eval("getComputedStyle(document.body).fontSize") == base_size, "字号复位失败"
    print(f"字体档位通过：{seen}，基准 {base_size}，四档在 7 个页面均无溢出")

    # 品牌：标题、侧栏图标与新名字
    title = await browser.eval("document.title")
    assert "Acumen" in title, title
    assert await browser.eval(
        "!!document.querySelector('#sidebar .logo img[src*=\"acumen\"]')"
    ), "侧栏图标不是新品牌图"
    loaded = await browser.eval(
        "document.querySelector('#sidebar .logo img').naturalWidth"
    )
    assert int(loaded) > 0, "侧栏图标加载失败"
    print(f"品牌通过：标题「{title}」，侧栏图标 {loaded}px 已加载")

    # 路径选择器：曾因删除「文件素材」页连带删掉 crumbsHtml，点「浏览」直接抛未定义错误。
    # 这里跑一遍真实交互，确保选择器两种模式都能渲染面包屑。
    await navigate(browser, "data/datasets", "!!document.querySelector('#view-data.active .asset-card')")
    await browser.eval("document.querySelector('[data-action=\"ds-edit\"]').click()")
    await asyncio.sleep(1.0)
    await browser.eval("document.querySelector('#modal [data-action=\"ds-pick\"]').click()")
    await asyncio.sleep(1.2)
    crumbs = await browser.eval(
        "[...document.querySelectorAll('#picker-toolbar .crumb')].map(b => b.textContent.trim())"
    )
    assert crumbs, "路径选择器没有渲染面包屑（crumbsHtml 或 pickerPaint 出错）"
    assert "全局" in crumbs, f"磁盘模式标签不是「全局」：{crumbs}"

    await browser.eval("document.querySelector('[data-action=\"picker-root\"][data-root=\"data\"]').click()")
    await asyncio.sleep(1.2)
    project_crumbs = await browser.eval(
        "[...document.querySelectorAll('#picker-toolbar .crumb')].map(b => b.textContent.trim())"
    )
    assert project_crumbs and project_crumbs[0] == "data", f"项目模式面包屑异常：{project_crumbs}"
    await browser.eval("document.querySelector('[data-action=\"picker-close\"]').click()")
    await asyncio.sleep(0.3)
    print(f"路径选择器通过：全局模式 {crumbs}，项目模式 {project_crumbs}")


async def verify_live_and_large(browser: Browser, client: httpx.Client, home: Path, project: str) -> None:
    workflow = """apiVersion: visionagent/v1
kind: Workflow
name: live-check
execution: {mode: parallel, max_workers: 2}
steps:
  - id: first
    name: first
    skill: core.echo
    params: {sleep_s: 2}
  - id: second
    name: second
    skill: core.echo
    params: {sleep_s: 5}
"""
    run_id = client.post("/api/runs", json={
        "workflow": workflow, "project": project,
    }).raise_for_status().json()["run_id"]
    await navigate(browser, f"runs/{run_id}", "!!document.querySelector('#run-progress progress')")
    await wait(browser, "document.querySelector('#run-progress')?.innerText.includes('first、second')")
    await wait(browser, "document.querySelector('#run-progress progress')?.value === 1")
    await wait(browser, "document.querySelector('#run-progress progress')?.value === 2")

    for index in range(1100):
        name = f"fixture-{index:04}"
        directory = home / "runs" / name
        directory.mkdir()
        (directory / "run.json").write_text(json.dumps({
            "run_id": name, "workflow": "历史记录样例", "status": "succeeded",
            "project": project, "started_at": f"2026-11-01T00:{index // 60:02}:{index % 60:02}Z",
        }), encoding="utf-8")
    await click(browser, '[data-action="runs-refresh"]')
    await click(browser, '[data-action="runs-more"]')
    await wait(browser, "document.querySelector('#run-count')?.innerText.includes('/ 200')")
    await browser.eval("document.querySelector('#run-list').scrollTop = 12000")
    await wait(browser, "document.querySelector('#run-list .run-item .rid')?.textContent.startsWith('fixture-')")
    assert await browser.eval("document.querySelectorAll('#run-list .run-item').length < 40")

    client.post(f"/api/projects/{project}/datasets", json={
        "name": "large-sample", "classes": ["sample"],
    }).raise_for_status()
    images = home / "projects" / project / "datasets" / "large-sample" / "images"
    sources = sorted((home / "data" / "demo" / "images").glob("*.jpg"))
    for index in range(1100):
        os.link(sources[index % len(sources)], images / f"sample-{index:04}.jpg")
    await navigate(browser, "annotate/large-sample", "window.__ann?.ds === 'large-sample' && !!window.__ann?.img")
    for expected in (120, 180, 240):
        await browser.eval("document.querySelector('#ann-thumbs').scrollTop = document.querySelector('#ann-thumbs').scrollHeight")
        await wait(browser, f"window.__ann.images.length >= {expected}")
    assert await browser.eval("document.querySelectorAll('#ann-thumbs button').length < 70")
    assert await browser.eval("document.querySelector('#ann-thumb-count').textContent.includes('1100')")
    print("实时并行步骤与 1100 条运行 / 1100 张图片的分页和虚拟滚动通过", flush=True)


async def verify_frontend_contracts(browser: Browser, home: Path) -> None:
    """覆盖本轮视觉重构同步修复的前端状态契约。"""
    await navigate(browser, "workflows/train-from-labels", "!!document.querySelector('#wf-detail .wf-steps')")
    rows = await browser.eval("[...document.querySelectorAll('.wf-steps tbody tr')].map(row => row.innerText)")
    assert any("train, export" in row for row in rows), rows
    await click(browser, '#wf-list [data-action="wf-open"][data-name="audit-labels"]')
    await wait(browser, "location.hash === '#/workflows/audit-labels' && !!document.querySelector('#wf-inputs')")

    await navigate(browser, "settings/models", "!!document.querySelector('#view-settings.active .provider-card')")
    await click(browser, '[data-action="provider-new"]')
    await browser.eval("document.querySelector('#pf-kind').value = 'ollama'; document.querySelector('#pf-kind').dispatchEvent(new Event('change', {bubbles:true}))")
    assert await browser.eval("document.querySelector('#pf-base').value === 'http://127.0.0.1:11434'")
    await click(browser, '#modal [data-action="modal-close"]')

    sample = home / "sample-model.pt"
    sample.write_bytes(b"visionagent-ui-fixture")
    await navigate(browser, "data/models", "!!document.querySelector('#view-data.active [data-kind=model]')")
    await click(browser, '#view-data [data-action="asset-import"][data-kind="model"]')
    await enter(browser, "#asset-src", str(sample))
    await click(browser, "#asset-ok")
    await wait(browser, "document.body.dataset.view === 'data' && location.hash === '#/data/models' && !!document.querySelector('#view-data .asset-card')")
    await click(browser, '#view-data [data-action="asset-delete"][data-kind="model"]')
    await click(browser, "#confirm-ok")
    await wait(browser, "location.hash === '#/data/models' && !document.querySelector('#view-data .asset-card')")
    print("工作流依赖与 URL、Provider 预设、模型 Tab 状态契约通过", flush=True)


async def run_browser(base: str, client: httpx.Client, password: str, home: Path, output: Path) -> None:
    first, other, operator_password = seed(client, password, home)
    browser = Browser(1600, 1000, port=local_port())
    try:
        await browser.start()
        await browser.resize(1600, 1000)
        await browser.goto(base + "/?motion=off")
        await login(browser, "admin", password)
        await click(browser, f'#view-launcher [data-id="{first}"]')
        await click(browser, '#view-overview .hero [data-view="data"]')
        await click(browser, '#view-data [data-action="annotate-open"][data-name]')
        await wait(browser, "!!window.__ann?.img && document.querySelectorAll('#ann-thumbs button').length === 8")
        await click(browser, '[data-action="ann-help"]')
        await wait(browser, "document.querySelector('#modal h2')?.textContent === '标注快捷键'")
        await click(browser, '#modal [data-action="modal-close"]')
        first_image = await browser.eval("window.__ann.images[0].name")
        box_count = await browser.eval("window.__ann.boxes.length")
        canvas = await browser.rect("#ann-canvas")
        assert canvas
        spot = await browser.eval("""(() => {
          for (const x of [0.1, 0.3, 0.5, 0.7, 0.9]) for (const y of [0.1, 0.3, 0.5, 0.7, 0.9]) {
            if (window.__ann.boxes.every(b => Math.abs(b.cx-x)>b.w/2+0.03 || Math.abs(b.cy-y)>b.h/2+0.03)) return [x,y];
          }
        })()""")
        assert spot
        x, y = spot
        await browser.drag(
            canvas["x"] + canvas["w"] * x, canvas["y"] + canvas["h"] * y,
            canvas["x"] + canvas["w"] * (x + 0.05), canvas["y"] + canvas["h"] * (y + 0.05),
        )
        await wait(browser, f"window.__ann.boxes.length === {box_count + 1}")
        await browser.key("d", code="KeyD")
        await wait(browser, "window.__ann.index === 1 && !window.__ann.imageLoading")
        boxes = client.get(f"/api/projects/{first}/datasets/{DEMO}/labels/{first_image}").raise_for_status().json()["boxes"]
        assert len(boxes) == box_count + 1
        await click(browser, '#view-annotate [data-view="data"]')
        run_id = await audit(browser, client, first)
        manifest = client.get(f"/api/runs/{run_id}/artifacts").raise_for_status().json()["artifacts"]
        assert any(len(artifact.get("sha256") or "") == 64 for artifact in manifest)
        package = client.get(f"/api/runs/{run_id}/deliverable.html").raise_for_status()
        assert "sha256" in package.text.lower() and "data:image/" in package.text
        offline_path = home / "offline-delivery.html"
        offline_path.write_bytes(package.content)
        await click(browser, '[data-action="run-mode"][data-mode="runs"]')
        await wait(browser, "!!document.querySelector('#run-steps .step')")
        await screenshots(browser, run_id, output)
        await browser.goto(offline_path.as_uri())
        await wait(browser, "location.protocol === 'file:' && document.body.innerText.includes('audit-labels')")
        assert await browser.eval("[...document.images].every(img=>img.complete && img.naturalWidth>0)")
        print(f"浏览器主链路通过：{run_id}，7/7 步，{len(manifest)} 个产物，交付包 {len(package.content)} 字节", flush=True)
        await browser.goto(base + "/?motion=off#/overview")
        await click(browser, "#project-chip")
        await click(browser, f'#view-launcher [data-id="{other}"]')
        await click(browser, '#nav [data-view="runs"]')
        await wait(browser, "document.querySelector('#run-list')?.innerText.includes('还没有运行')")
        await click(browser, "#chat-trigger")
        await enter(browser, "#composer-input", "上次运行怎么样")
        await click(browser, "#composer-send")
        await wait(browser, "document.querySelector('#chat-body').innerText.includes('规则处理') && document.querySelector('#chat-body').innerText.includes('还没有运行')")
        await click(browser, '#chat-drawer [data-action="chat-close"]')
        await verify_live_and_large(browser, client, home, other)
        await verify_frontend_contracts(browser, home)
        await click(browser, "#user-chip")
        await click(browser, '#modal [data-action="logout"]')
        await login(browser, "operator", operator_password)
        await click(browser, "#project-chip")
        await click(browser, f'#view-launcher [data-id="{first}"]')
        await navigate(browser, f"runs/{run_id}", "!!document.querySelector('#run-progress progress')")
        assert await browser.eval("!document.querySelector('#run-main [data-action=run-delete]')")
        await navigate(browser, "settings/models", "!!document.querySelector('#view-settings.active .provider-card')")
        assert await browser.eval("!document.querySelector('#view-settings [data-action=provider-new]')")
        await navigate(browser, "settings/project", "!!document.querySelector('#view-settings.active .settings-project')")
        assert await browser.eval("!document.querySelector('#view-settings [data-action=project-edit]') && !document.querySelector('#view-settings [data-action=project-delete]')")
        await navigate(browser, f"annotate/{DEMO}", "document.body.dataset.view==='annotate' && !!window.__ann?.img")
        assert await browser.eval("document.querySelector('#ann-save').textContent === '只读' && !document.querySelector('.ann-class-add').getClientRects().length")
        await browser.eval("localStorage.removeItem('va-project-v1')")
        await browser.goto(base + "/?motion=off#/launcher")
        await wait(browser, "document.body.dataset.view === 'launcher' && !!document.querySelector('#view-launcher [data-view=settings]')")
        await click(browser, '#view-launcher [data-view="settings"]')
        await wait(browser, "document.body.dataset.view === 'settings' && !!document.querySelector('#view-settings.active .theme-choice-grid')")
        print("浏览器项目切换、规则处理、操作员权限与无项目设置入口通过", flush=True)
    finally:
        await browser.close()
        if browser.proc:
            browser.proc.wait(timeout=10)
        shutil.rmtree(browser.profile, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", type=Path, required=True)
    args = parser.parse_args()
    output = args.shots.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="va-console-") as directory:
        home = Path(directory)
        shutil.copytree(ROOT / "config" / "workflows", home / "config" / "workflows")
        shutil.copyfile(ROOT / "config" / "platform.yaml", home / "config" / "platform.yaml")
        shutil.copytree(ROOT / "data" / "demo", home / "data" / "demo")
        password = secrets.token_urlsafe(24)
        env = {key: value for key, value in os.environ.items() if not key.startswith("VISIONAGENT_")}
        env.update(VISIONAGENT_AUTH="on", VISIONAGENT_ADMIN_PASSWORD=password)
        port = local_port()
        base = f"http://127.0.0.1:{port}"
        process = subprocess.Popen(
            [sys.executable, "-m", "visionagent.cli", "--home", str(home), "serve", "--port", str(port)],
            cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            with httpx.Client(base_url=base, timeout=25, trust_env=False) as client:
                wait_service(client, process)
                asyncio.run(run_browser(base, client, password, home, output))
        finally:
            process.terminate()
            process.wait(timeout=15)


if __name__ == "__main__":
    main()
