"""打一份可直接运行的干净发布包。

流程
----
1. 用 PyInstaller 把 CLI 打成 onedir 可执行（目标机器不需要装 Python）；
2. 组装发布目录：可执行 + 配置模板 + 工作流 + 文档 + 启动脚本；
3. 脱敏：源码/配置里不允许出现任何真实密钥，只留占位符；
4. 自检：解压后真的跑一次 `/api/health` 与静态资源，再校验没有密钥泄漏。

用法
----
    python tools/make_release.py                # 完整打包（PyInstaller + zip）
    python tools/make_release.py --skip-build   # 复用已有 build，只重打 zip
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
BUILD = ROOT / "build"
NAME = "Acumen"
VERSION = "0.1.0"
RELEASE_DIR = DIST / f"{NAME}-{VERSION}-win64"
ZIP_PATH = DIST / f"{NAME}-{VERSION}-win64.zip"

# 需要脱敏的密钥模式：真实值一律不允许出现在产物里
SECRET_PATTERNS = [
    re.compile(r"ul_[0-9a-f]{20,}", re.I),
    re.compile(r"ul_[0-9a-zA-Z]{6,}…"),  # 掩码里露出的真实前后缀
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"(?i)api[_-]?key\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}"),
]

LOCAL_EXAMPLE = """\
# 本机私有配置模板。复制为 local.yaml 后填写自己的密钥。
# local.yaml 已在 .gitignore 中：只留在这台机器上，不要提交、不要外传。
#
# 也可以不写这个文件，直接在控制台「设置 → 模型与 API → 托管 VLM」里填写，
# 平台会自动把密钥写入 config/local.yaml（同样不入库）。

# ---- 托管 VLM（Ultralytics Platform，用于 autolabel.ultralytics 零样本标注）----
# 申请地址：https://platform.ultralytics.com  →  API Keys
ultralytics_api_key: ""

# 可选：换推理地址或默认模型（不填就用内置默认）
# vlm_endpoint: "https://api.ultralytics.com/v1/predict"
# vlm_model: "vlm-2b"

# ---- 大模型 provider 密钥 ----
# 一般不需要手写：在控制台「设置 → 模型与 API」里新增/编辑 provider 时填写即可，
# 平台会自动写进这个文件的 provider_keys 段。
#
# 如果习惯用环境变量，也可以设置：
#   EXAMPLE_GATEWAY_API_KEY / DEEPSEEK_API_KEY / ...
"""

START_BAT = """\
@echo off
chcp 65001 >nul
title Acumen 视觉智能工作台
cd /d "%~dp0"

if not exist "config\\local.yaml" (
  if exist "config\\local.example.yaml" (
    copy /y "config\\local.example.yaml" "config\\local.yaml" >nul
    echo [提示] 已从模板生成 config\\local.yaml，可稍后在界面里填密钥。
  )
)

echo.
echo   Acumen 正在启动，浏览器会自动打开 http://127.0.0.1:8770
echo   关闭这个窗口即可停止服务。
echo.

set ACUMEN_URL=http://127.0.0.1:8770
start "" /min cmd /c "timeout /t 3 >nul & start "" %ACUMEN_URL%"
"%~dp0Acumen.exe" serve --port 8770

echo.
echo 服务已停止。
pause
"""

START_PS1 = """\
# Acumen 启动脚本（PowerShell）
$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot

if (-not (Test-Path 'config/local.yaml') -and (Test-Path 'config/local.example.yaml')) {
    Copy-Item 'config/local.example.yaml' 'config/local.yaml'
    Write-Host '[提示] 已从模板生成 config/local.yaml' -ForegroundColor Yellow
}

$url = 'http://127.0.0.1:8770'
Write-Host ''
Write-Host "  Acumen 正在启动：$url" -ForegroundColor Red
Write-Host '  关闭窗口即可停止服务。'
Write-Host ''

Start-Job -ScriptBlock { param($u) Start-Sleep -Seconds 3; Start-Process $u } -ArgumentList $url | Out-Null
& "$PSScriptRoot\\Acumen.exe" serve --port 8770
"""

QUICKSTART = """\
# {name} {ver} 快速开始

## 运行环境

Windows 10/11 x64，**不需要安装 Python**，双击即用。

## 三步启动

1. 解压整个目录到任意位置（路径别带空格更稳妥，例如 `D:\\Acumen`）
2. 双击 **`启动.bat`**
3. 浏览器会自动打开 <http://127.0.0.1:8770>

首次启动会自动生成 `config/local.yaml` 与运行时目录，无需手动创建。

## 首次配置（不发密钥也能先跑）

不配任何密钥时，平台用内置 mock 模型，可以完整跑通「上传图片 → 跑工作流 → 出交付包」的主流程。

要用真实模型时，进 **设置 → 模型与 API**：

| 要做什么 | 在这里配 |
|---|---|
| 云端零样本标注（不用训练） | 「托管 VLM」卡片：填 Ultralytics API Key，点「测试连通」 |
| Agent 规划 / 审阅 / 失败解释 | 「+ 新增 Provider」：填 base_url、模型名、API Key |

密钥只写入本机 `config/local.yaml`，接口只回传掩码（形如 `ul_ab…9f2c`），不会出现在日志和响应里。
填完点「测试连通」会真发一次请求，能立刻看出密钥是否有效。

## 这个包里有什么 / 没有什么

| 能做 | 说明 |
|---|---|
| 数据与标注 | 数据集管理、版本快照与回滚、内置标注器 |
| 工作流 | 11 条预置流程，任意组合、断点续跑 |
| 云端零样本标注 | `autolabel.ultralytics`，配好 VLM 密钥即可用，**不需要 GPU** |
| 报告与交付 | HTML 体检报告、单文件交付包（含哈希与复现命令） |
| 本地 YOLO 训练与推理 | **本包未包含**（去掉了 torch / ultralytics / opencv，体积从 300MB 降到 43MB） |

需要本地训练时，用源码方式安装：

```powershell
pip install -e ".[yolo]"
.\\Acumen.exe run train-from-labels -i dataset=你的数据集
```

或用源码直接跑：`python -m visionagent.cli serve --port 8770`。

## 目录说明

```
Acumen.exe              主程序
启动.bat                一键启动（会顺带打开浏览器）
config/
  platform.yaml         平台配置（目录、并发、默认 provider）
  providers.yaml        大模型连接信息（不含密钥）
  local.example.yaml    密钥模板，首次启动自动复制为 local.yaml
  workflows/*.yaml      预置工作流
runs/                   运行记录与产物
data/                   素材与模型库
projects/               项目隔离目录（数据集、模型）
docs/manual.md          完整说明书
_内部文件/              PyInstaller 运行时（不要动）
```

## 命令行用法

```powershell
.\\Acumen.exe doctor            # 自检：依赖、目录、skill 装载
.\\Acumen.exe skills list       # 列出所有能力
.\\Acumen.exe run hello -i name=世界   # 跑一个 demo 工作流
.\\Acumen.exe serve --port 8770 # 启动控制台
```

## 常见问题

- **8770 被占用**：`启动.bat` 里改成别的端口，或用 `Acumen.exe serve --port 8780`
- **端口只能本机访问**：默认只监听 `127.0.0.1`，这是安全设计，不要随意改成 `0.0.0.0`
- **想换机器**：整个目录拷走即可，`runs/`、`projects/` 会一起带走
- **忘了管理员密码**：删掉 `config/users.json` 重启，会用 `config/initial_admin_password.txt` 重新初始化
"""


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("$", " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, check=True, **kw)


def build_exe() -> Path:
    """用 PyInstaller 打出 onedir 可执行。"""
    static = ROOT / "src" / "visionagent" / "server" / "static"
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean",
        "--name", NAME,
        "--onedir",
        "--console",
        "--distpath", str(DIST),
        "--workpath", str(BUILD / "pyinstaller"),
        "--specpath", str(BUILD),
        "--paths", str(ROOT / "src"),
        "--add-data", f"{static}{os.pathsep}visionagent/server/static",
        "--hidden-import", "uvicorn.logging",
        "--hidden-import", "uvicorn.loops.auto",
        "--hidden-import", "uvicorn.protocols.http.auto",
        "--hidden-import", "uvicorn.protocols.websockets.auto",
        "--hidden-import", "uvicorn.lifespan.on",
        # skill 是 pkgutil.walk_packages 动态发现的，PyInstaller 静态分析看不到，必须显式收集
        "--collect-submodules", "visionagent.skills",
        "--collect-submodules", "visionagent.agent",
        "--collect-submodules", "visionagent.workflow",
        # 这些是 ultralytics 的传递依赖，平台自身不用；排除后体积从 300MB 降到约 60MB
        "--exclude-module", "polars",
        "--exclude-module", "matplotlib",
        "--exclude-module", "pandas",
        "--exclude-module", "scipy",
        "--exclude-module", "seaborn",
        "--exclude-module", "IPython",
        "--exclude-module", "jupyter",
        "--exclude-module", "torch",
        "--exclude-module", "torchvision",
        "--exclude-module", "ultralytics",
        "--exclude-module", "cv2",
        "--exclude-module", "onnxruntime",
        str(ROOT / "tools" / "release_entry.py"),
    ]
    run(cmd)
    exe = DIST / NAME / f"{NAME}.exe"
    if not exe.is_file():
        raise SystemExit(f"[x] 构建失败：找不到 {exe}")
    return DIST / NAME


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def assemble(app_dir: Path) -> Path:
    if RELEASE_DIR.exists():
        shutil.rmtree(RELEASE_DIR)
    RELEASE_DIR.mkdir(parents=True)

    # 1) 可执行与运行时
    for item in app_dir.iterdir():
        target = RELEASE_DIR / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)

    # 2) 配置模板
    cfg_src = ROOT / "config"
    cfg_dst = RELEASE_DIR / "config"
    cfg_dst.mkdir(exist_ok=True)
    shutil.copy2(cfg_src / "platform.yaml", cfg_dst / "platform.yaml")
    (cfg_dst / "local.example.yaml").write_text(LOCAL_EXAMPLE, encoding="utf-8")
    # providers.yaml 只保留连接信息（已确认不含密钥），若不存在则留空模板
    if (cfg_src / "providers.yaml").is_file():
        shutil.copy2(cfg_src / "providers.yaml", cfg_dst / "providers.yaml")
    copy_tree(cfg_src / "workflows", cfg_dst / "workflows")

    # 3) 文档
    docs = RELEASE_DIR / "docs"
    docs.mkdir(exist_ok=True)
    for name in ("manual.md", "ui-design.md", "WORKBENCH.md"):
        src = ROOT / "docs" / name
        if src.is_file():
            shutil.copy2(src, docs / name)
    shutil.copy2(ROOT / "README.md", RELEASE_DIR / "README.md")
    if (ROOT / "ARCHITECTURE.md").is_file():
        shutil.copy2(ROOT / "ARCHITECTURE.md", RELEASE_DIR / "ARCHITECTURE.md")

    # 4) 运行时空目录
    for name in ("runs", "data", "projects", ".cache"):
        (RELEASE_DIR / name).mkdir(exist_ok=True)

    # 5) 启动脚本与说明
    (RELEASE_DIR / "启动.bat").write_text(START_BAT, encoding="utf-8", newline="\r\n")
    (RELEASE_DIR / "启动.ps1").write_text(START_PS1, encoding="utf-8")
    (RELEASE_DIR / "快速开始.md").write_text(
        QUICKSTART.format(name=NAME, ver=VERSION), encoding="utf-8"
    )
    return RELEASE_DIR


def scan_secrets(root: Path) -> list[str]:
    """扫描产物里的密钥残留，返回问题列表。"""
    problems: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() in {".exe", ".dll", ".pyd", ".zip", ".png", ".jpg", ".woff2", ".ico"}:
            continue
        if path.stat().st_size > 4_000_000:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pattern in SECRET_PATTERNS:
            for match in pattern.finditer(text):
                snippet = match.group(0)
                # 允许明显的占位写法
                if any(token in snippet.lower() for token in ("xxx", "your", "example", "placeholder", "sk-...", "ul_...")):
                    continue
                problems.append(f"{path.relative_to(root)}: {snippet[:28]}…")
    return problems


def verify(release: Path) -> int:
    """用发布目录里的 exe 真启一次服务，检查健康接口与静态资源。"""
    exe = release / f"{NAME}.exe"
    port = 8791
    env = dict(os.environ)
    env["VISIONAGENT_AUTH"] = "off"
    proc = subprocess.Popen(
        [str(exe), "serve", "--port", str(port)],
        cwd=str(release), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        health = None
        for _ in range(60):
            time.sleep(0.5)
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                print(f"[x] 进程提前退出（code={proc.returncode}）\n{out[-1500:]}")
                return 1
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                break
            except Exception:  # noqa: BLE001
                continue
        if not health:
            print("[x] 服务在 30s 内没有就绪")
            return 1
        print(f"[ok] /api/health -> skills={health.get('skills')} workflows={health.get('workflows')}")

        for path, label in (("/", "首页"), ("/static/app.js", "前端脚本"),
                            ("/static/manual.html", "说明书"), ("/api/vlm", "VLM 配置")):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
                size = len(resp.read())
            print(f"[ok] {label} {path} -> {resp.status}，{size} 字节")

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/vlm", timeout=5) as resp:
            vlm = json.loads(resp.read().decode("utf-8"))["vlm"]
        print(f"[ok] 托管 VLM：has_key={vlm['has_key']} model={vlm['model']}（干净包应为 False）")
        if vlm["has_key"]:
            print("[x] 发布包里带着密钥，必须脱敏")
            return 1
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def clean_runtime(release: Path) -> None:
    """清掉自检/试跑写进去的运行数据，保证发布包是"全新未使用"状态。"""
    for name in ("runs", "projects", "data", ".cache"):
        target = release / name
        if not target.exists():
            continue
        for child in target.iterdir():
            if child.name.startswith("."):
                # .cache/visionagent 这类保留目录本身，清里面的内容
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
    # 试跑可能留下 local.yaml（含密钥路径），务必删掉，让用户从模板生成
    for stale in ("config/local.yaml", "config/users.json",
                  "config/session_secret", "config/initial_admin_password.txt"):
        (release / stale).unlink(missing_ok=True)
    # PyInstaller 偶发留下的临时目录
    for junk in release.glob("tmp*"):
        if junk.is_dir():
            shutil.rmtree(junk, ignore_errors=True)


def make_zip(release: Path) -> Path:
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(release.rglob("*")):
            # 空目录也要进包（否则首次启动少目录），但不能把自检数据带进去
            zf.write(path, path.relative_to(release.parent))
    return ZIP_PATH


def main() -> int:
    parser = argparse.ArgumentParser(description="构建可分发的干净发布包")
    parser.add_argument("--skip-build", action="store_true", help="复用 dist/Acumen，不重新编译")
    parser.add_argument("--skip-verify", action="store_true", help="跳过启动自检")
    args = parser.parse_args()

    app_dir = DIST / NAME
    if args.skip_build and app_dir.is_dir():
        print(f"复用已有构建：{app_dir}")
    else:
        print("== 1/4 编译可执行 ==")
        app_dir = build_exe()

    print("== 2/4 组装发布目录 ==")
    release = assemble(app_dir)
    print(f"    {release}")

    print("== 3/4 密封检查（密钥脱敏） ==")
    problems = scan_secrets(release)
    if problems:
        print("[x] 发现疑似密钥：")
        for p in problems:
            print("   ", p)
        return 1
    print("[ok] 未发现明文密钥")

    if not args.skip_verify:
        print("== 4/4 启动自检 ==")
        code = verify(release)
        if code:
            return code
        print("== 清理自检数据 ==")
        clean_runtime(release)
        print("[ok] 运行目录已还原为空，config/local.yaml 已移除")

    print("== 打包 ==")
    zip_path = make_zip(release)
    size_mb = zip_path.stat().st_size / 1024 / 1024
    print(f"[ok] {zip_path}（{size_mb:.1f} MB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
