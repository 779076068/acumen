"""控制台静态资源与双主题回归测试（不启动服务端口）。"""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from visionagent.kernel.config import load_config
from visionagent.server.app import create_app

STATIC = Path(__file__).resolve().parents[2] / "src" / "visionagent" / "server" / "static"


@pytest.fixture()
def app(home):
    (home.workflows_dir).mkdir(parents=True, exist_ok=True)
    return create_app(load_config(home=home.home))


def _get(app, path: str) -> httpx.Response:
    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get(path)

    return asyncio.run(go())


def _styles() -> str:
    """基础设计系统与视图组合共同构成控制台样式契约。"""
    return "\n".join((STATIC / name).read_text(encoding="utf-8") for name in ("style.css", "views.css"))


def test_ui_files_exist():
    for name in ("index.html", "style.css", "theme.js", "app.js", "manual.html"):
        assert (STATIC / name).is_file(), name
    for name in ("hero-dark.jpg", "hero-light.jpg"):
        f = STATIC / "assets" / name
        assert f.is_file(), name
        assert f.stat().st_size < 400 * 1024, f"{name} 太大，影响首屏"


def test_manual_is_built_and_up_to_date():
    """manual.html 必须由 docs/manual.md 生成，且内容不漂移。"""
    import subprocess
    import sys

    root = STATIC.parents[3]
    proc = subprocess.run(
        [sys.executable, str(root / "tools" / "build_manual.py"), "--check"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_manual_page_structure():
    html = (STATIC / "manual.html").read_text(encoding="utf-8")
    assert "使用说明书" in html
    assert 'class="toc"' in html
    assert html.count("<h2 id=") >= 10
    assert "<table>" in html
    assert "返回控制台" in html
    assert "va-theme" in html  # 与平台共享主题偏好
    assert 'href="/"' in html


def test_console_links_to_manual():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert html.count("/static/manual.html") >= 3, "侧边栏/顶栏/设置都应能进手册"
    assert 'target="_blank"' in html


def test_index_has_theme_bootstrap_and_settings():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'data-theme="dark"' in html
    assert "va-theme" in html  # 内联脚本先落主题，避免闪屏
    assert "settings-mask" in html
    assert "data-theme-choice" in html
    assert "data-motion-switch" in html
    assert "/static/theme.js" in html


def test_style_has_both_themes_and_motion_guard():
    css = _styles()
    assert ':root[data-theme="light"]' in css
    assert "--hero-img" in css
    assert "prefers-reduced-motion" in css
    assert 'data-motion="off"' in css
    assert "@keyframes viewIn" in css


def test_theme_js_contract():
    js = (STATIC / "theme.js").read_text(encoding="utf-8")
    assert "localStorage" in js and "va-theme" in js
    assert "prefers-color-scheme" in js
    assert "data-theme" in js
    assert "VATheme" in js


def test_app_js_overview_widgets():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    view = (STATIC / "overview-view.js").read_text(encoding="utf-8")
    assert "overviewTemplate" in js and "overview-view.js" in js
    assert "capabilityPanel" in view
    assert "hydrateOverviewGallery" in js


def test_v09_modules_and_accessibility_wired():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert '/static/views.css?v=0.9.0' in html
    assert 'class="skip-link"' in html and 'id="main-content"' in html
    assert 'aria-controls="sidebar"' in html and 'id="sidebar-backdrop"' in html
    assert 'id="model-repo-list"' in html
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for module in ("ui-kit.js", "overview-view.js", "workflow-view.js", "asset-view.js"):
        assert module in js
    assert "function trapFocus" in js and "function initNavigation" in js
    assert "model-upload" in js and "model-repo-list" in js and "/models/upload" in js
    theme = (STATIC / "theme.js").read_text(encoding="utf-8")
    assert "ArrowRight" in theme and "Home" in theme and "tabIndex" in theme


def test_workflow_dependencies_include_explicit_needs():
    """真实执行依赖既包括 needs，也包括 ${steps.*} 引用。"""
    import json
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("需要 Node.js 执行原生 ES Module 契约测试")
    source = (STATIC / "workflow-view.js").as_uri()
    script = (
        f"import {{ stepDeps }} from {json.dumps(source)};"
        "const deps = stepDeps({needs: ['train'], with: {model: '${steps.prepare.outputs.model}'}});"
        "console.log(JSON.stringify(deps));"
    )
    result = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True, text=True, encoding="utf-8", timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert set(json.loads(result.stdout)) == {"train", "prepare"}


def test_models_page_wired():
    """模型配置不再是左侧一级导航，而是设置子页面的一个分区。"""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'id="view-settings"' in html
    assert 'data-view="settings"' in html
    assert 'data-view="models"' not in html      # 不再挂在主导航
    assert 'data-view="projects"' not in html    # 项目是上层的启动器
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for fn in ("renderModelsView", "openProviderEditor", "saveProviderForm",
               "testProvider", "showProviderModels", "makeDefaultProvider"):
        assert fn in js, fn
    assert "renderSettingsView" in js
    assert "SETTINGS_TABS" in js  # 模型配置在设置分区里


def test_launcher_wired():
    """第一层：进平台先选项目。"""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'id="view-launcher"' in html
    assert 'data-view="overview"' in html and 'data-view="data"' in html
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for fn in ("renderLauncher", "openProject", "renderDataView", "renderSettingsView"):
        assert fn in js, fn
    assert "is-launcher" in js
    css = _styles()
    for cls in ("body.is-launcher", ".launch-card", ".launcher-wrap", ".settings-layout", ".settings-tab"):
        assert cls in css, cls


def test_login_page_styles():
    """登录页：密码框必须有样式（否则退回浏览器默认，视觉会歪）。"""
    css = _styles()
    assert 'input[type="password"]' in css
    assert "body.is-login" in css
    # 隐藏侧栏时栅格要塌成单列，否则内容整体偏右下
    assert 'grid-template-areas: "main"' in css
    for cls in (".login-card", ".login-field", ".login-error"):
        assert cls in css, cls
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for fn in ("renderLogin", "initAuth", "logout", "userMenu"):
        assert fn in js, fn
    # 登录页只留标题、两个字段、一个按钮；不要说明性长文案
    assert "login-hint" not in js, "登录页别再加提示文案"
    assert "initial_admin_password.txt</code>" not in js
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'id="view-login"' in html and 'id="user-chip"' in html


def test_layout_guardrails():
    """布局回归护栏：底部留白要够，内容区不能无限拉伸。"""
    css = _styles()
    assert "padding-bottom: 160px" in css          # composer 不遮挡内容
    assert "max-width: 960px" in css               # 设置面板不被拉太宽
    assert "@media (max-width: 760px)" in css


def test_annotate_wired():
    """上传 + YOLO 标注界面接线。"""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'id="view-annotate"' in html
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for fn in ("renderAnnotateView", "drawAnn", "fitAnnCanvas", "saveAnn",
               "annGoto", "openUploadModal", "bindAnnCanvas", "addAnnClass"):
        assert fn in js, fn
    for act in ("annotate-open", "ann-goto", "ann-del-box", "ann-filter", "ds-upload"):
        assert "'" + act + "':" in js, act
    css = _styles()
    for cls in (".ann-layout", ".ann-stage", ".ann-thumb", ".ann-class", ".ann-box-row"):
        assert cls in css, cls


def test_annotate_resize_handles():
    """框必须能改长宽：8 个手柄 + 边热区 + 方向光标 + 切图不覆盖。"""
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "ANN_HANDLES" in js
    assert "annHitHandle" in js and "annResizeTo" in js
    # 四角 + 四边中点
    for direction in ("'nw'", "'n'", "'ne'", "'e'", "'se'", "'s'", "'sw'", "'w'"):
        assert direction in js, direction
    assert "nwse-resize" in js and "ns-resize" in js and "ew-resize" in js
    # LabelImg 手感：整条边框也是热区（拖边就能改大小，不必点中小方块）
    assert "ANN_EDGE_HIT" in js
    # 自动保存的目标图片绑定（防止切图后把新图覆盖成空）
    assert "targetName" in js
    assert "ann.saving" in js


def test_annotate_focus_handling():
    """点画布要收焦点，否则 A/D 等快捷键会被输入框吞掉。"""
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "active.blur()" in js
    assert "bindAnnClassInput" in js
    assert "if (ev.key === 'Enter') { ev.preventDefault(); addAnnClass(); }" in js
    idx = (STATIC / "index.html").read_text(encoding="utf-8")
    # 静态资源必须带版本号（改完才不会被浏览器缓存），具体版本不锁死
    import re as _re

    assert _re.search(r"app\.js\?v=\d+\.\d+\.\d+", idx)
    assert _re.search(r"style\.css\?v=\d+\.\d+\.\d+", idx)


def test_annotate_paging_and_thumbnails():
    """大数据集：分页加载 + 缩略图接口 + 本地增量统计。"""
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "ANN_PAGE" in js and "ANN_THUMB" in js
    assert "annThumbUrl" in js and "?thumb=" in js
    assert "loadAnnImages(true)" in js          # 首次/筛选重置
    assert "bindAnnScroll" in js                # 滚动加载
    assert "with_stats=false" in js             # 列表不统计框数（快）
    assert "totalBoxes" in js                   # 与当前图 boxes 数组区分
    assert "annPrefetch" in js                  # 预取相邻图
    py = (STATIC.parent / "routers" / "datasets.py").read_text(encoding="utf-8")
    assert "def _make_thumb" in py
    assert "with_stats: bool" in py
    css = _styles()
    # 缩略图必须用 padding-bottom 撑高（aspect-ratio 在 grid 里会塌）
    assert "padding-bottom: 75%" in css
    assert ".ann-thumb img { position: absolute" in css


def test_annotate_boxes_never_leave_image():
    """框不能越出图片：前端所有写入点都要过 annClampBox。"""
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "function annClampBox" in js
    assert "1 - w / 2" in js and "Math.max(w / 2" in js
    for site in ("ann.boxes[ann.drag.idx] = annClampBox(", "ann.boxes.push(annClampBox(",
                 "ann.boxes[ann.selected] = annClampBox(", "const copy = annClampBox("):
        assert site in js, site
    py = (STATIC.parent / "routers" / "datasets.py").read_text(encoding="utf-8")
    assert "def _clamp_box" in py
    assert '"clamped"' in py


def test_annotate_maximize():
    """标注页可最大化：隐藏侧栏/顶栏、F 切换、离开自动退出。"""
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for fn in ("annToggleMax", "annIsMax", "annExitMax"):
        assert fn in js, fn
    assert "classList.toggle('ann-max'" in js
    assert "view !== 'annotate'" in js
    css = _styles()
    assert "body.ann-max" in css
    assert "body.ann-max #sidebar" in css and "body.ann-max header" in css
    assert "body.ann-max #view-annotate.active" in css


def test_static_cache_control(app):
    """静态资源必须 no-cache，改完刷新即生效（不用手动强刷）。"""
    res = _get(app, "/static/app.js")
    assert "no-cache" in (res.headers.get("cache-control") or "")


def test_annotate_labelimg_parity():
    """交互对齐 LabelImg：撤销重做、复制粘贴、微调、双击改类、缩放、帮助。"""
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for fn in ("annUndo", "annRedo", "annCopy", "annPaste", "annNudge",
               "annDeleteSelected", "annDeleteAll", "annSetZoom",
               "openAnnClassPicker", "openAnnHelp", "annSnapshot",
               "pushAnnHistory", "pushAnnHistorySnapshot"):
        assert fn in js, fn
    # 快捷键绑定
    assert "ctrlKey || ev.metaKey" in js
    for combo in ("'z'", "'y'", "'s'", "'c'", "'v'", "'d'", "'a'", "'0'"):
        assert combo in js, combo
    assert "ArrowUp" in js and "ArrowDown" in js
    assert "dblclick" in js and "wheel" in js
    # 工具栏按钮
    for act in ("ann-undo", "ann-redo", "ann-copy", "ann-paste", "ann-duplicate",
                "ann-del", "ann-del-all", "ann-zoom", "ann-zoom-reset",
                "ann-help", "ann-set-class"):
        assert "'" + act + "':" in js, act
    css = _styles()
    for cls in (".ann-tools", ".ann-pick", ".ann-help", ".ann-sep"):
        assert cls in css, cls


def test_chat_composer_wired():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for node in ("composer", "composer-input", "chat-drawer", "chat-body", "chat-provider"):
        assert f'id="{node}"' in html, node
    assert "数据-action" not in html  # 防止手误写坏属性
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for fn in ("sendChat", "renderChat", "initComposer", "saveChatPlan", "chatActionCard"):
        assert fn in js, fn
    assert "/agent/chat" in js
    css = _styles()
    for cls in (".composer", ".chat-drawer", ".chat-card", ".composer-hints"):
        assert cls in css, cls


def test_served_static_returns_ok(app):
    assert _get(app, "/static/style.css").status_code == 200
    js = _get(app, "/static/theme.js")
    assert js.status_code == 200
    assert "va-theme" in js.text
    img = _get(app, "/static/assets/hero-dark.jpg")
    assert img.status_code == 200
    assert img.headers["content-type"].startswith("image/jpeg")
    manual = _get(app, "/static/manual.html")
    assert manual.status_code == 200
    assert "text/html" in manual.headers["content-type"]
    assert "使用说明书" in manual.text


def test_index_served_is_new_shell(app):
    res = _get(app, "/")
    assert res.status_code == 200
    assert "theme.js" in res.text
    assert "设置" in res.text


def test_manual_short_route(app):
    for path in ("/manual", "/docs"):
        res = _get(app, path)
        assert res.status_code == 200
        assert "使用说明书" in res.text
