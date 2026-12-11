"""一键自检：跑测试 + 校验 skill/工作流 + 冒烟跑一个工作流。

用法：
    python tools/dev_check.py            # 全量
    python tools/dev_check.py --quick    # 跳过 pytest
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd: list[str], *, timeout: int = 900) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def section(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只跑 skill/工作流校验，不跑 pytest")
    args = ap.parse_args()
    failures: list[str] = []

    if not args.quick:
        section("1. 单元测试 / 端到端测试")
        code, out = run([PY, "-m", "pytest", "tests", "-q"])
        tail = "\n".join(out.strip().splitlines()[-12:])
        print(tail)
        if code != 0:
            failures.append("pytest")

    section("2. Skill 注册校验")
    code, out = run([PY, "-m", "visionagent.cli", "skills", "validate"])
    print(out.strip()[-3000:])
    if code != 0:
        failures.append("skills validate")

    section("3. 内置工作流校验")
    code, out = run([PY, "-m", "visionagent.cli", "workflows", "validate"])
    print(out.strip()[-4000:])
    if code != 0:
        failures.append("workflows validate")

    section("4. 冒烟：hello 工作流")
    code, out = run([PY, "-m", "visionagent.cli", "run", "hello", "-i", "name=自检", "-q"])
    print("\n".join(out.strip().splitlines()[-12:]))
    if code != 0:
        failures.append("hello run")

    section("5. 使用说明书是否与 docs/manual.md 同步")
    code, out = run([PY, "tools/build_manual.py", "--check"])
    print(out.strip())
    if code != 0:
        failures.append("manual check（运行 python tools/build_manual.py 重新生成）")

    section("5b. 内嵌字体子集")
    code, out = run([PY, "tools/build_font.py", "--check"])
    print(out.strip())
    if code != 0:
        failures.append("font check（运行 python tools/build_font.py 重新生成）")

    section("6. 控制台 JavaScript 语法")
    node = shutil.which("node")
    if node:
        for source in sorted((ROOT / "src" / "visionagent" / "server" / "static").glob("*.js")):
            code, out = run([node, "--check", str(source)])
            if code != 0:
                failures.append(source.name)
                print(out.strip())
        print("已检查静态 JavaScript。")
    else:
        print("跳过语法检查：本机未安装 Node.js。")

    section("结果")
    if failures:
        print("❌ 失败项：" + ", ".join(failures))
        return 1
    print("✅ 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
