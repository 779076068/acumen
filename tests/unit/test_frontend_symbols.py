"""前端静态守卫：调用的函数必须存在、导出不得重名。

这两类错误 `node --check` 都发现不了（语法合法），但会在浏览器里直接白屏或抛
`xxx is not defined`：
  - 删代码时连带删掉了仍被调用的函数（crumbsHtml 就是这样漏掉的）；
  - 两个模块导出同名符号（fmtClock 冲突导致整站白屏）。
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[2] / "src" / "visionagent" / "server" / "static"

# 浏览器/JS 内建与全局，允许直接调用
BUILTINS = {
    "if", "for", "while", "switch", "catch", "function", "return", "typeof", "new",
    "Number", "String", "Boolean", "Array", "Object", "Math", "JSON", "Date", "Map",
    "Set", "Promise", "RegExp", "Error", "parseInt", "parseFloat", "isNaN", "isFinite",
    "setTimeout", "clearTimeout", "setInterval", "clearInterval", "requestAnimationFrame",
    "cancelAnimationFrame", "fetch", "encodeURIComponent", "decodeURIComponent",
    "encodeURI", "decodeURI", "alert", "confirm", "prompt", "url", "await", "else",
    "do", "try", "finally", "throw", "delete", "void", "in", "of", "case", "yield",
    "async", "get", "set", "static", "super", "this", "structuredClone",
    "ResizeObserver", "IntersectionObserver", "AbortController", "URLSearchParams",
    "localStorage", "sessionStorage", "document", "window", "console", "Intl", "Symbol",
    # 浏览器内建构造器与全局函数
    "Event", "CustomEvent", "FormData", "Image", "Blob", "FileReader", "URL",
    "getComputedStyle", "matchMedia", "queueMicrotask", "atob", "btoa", "history",
    "location", "navigator", "performance", "crypto", "TextEncoder", "TextDecoder",
    "requestIdleCallback", "cancelIdleCallback", "DOMParser", "XMLHttpRequest",
}

IDENT = re.compile(r"[A-Za-z_$][\w$]*")


def _collect_params(group: str, into: set[str]) -> None:
    """从参数列表里提取标识符，兼容解构与默认值。"""
    for piece in group.split(","):
        piece = piece.split("=")[0]
        piece = piece.split(":")[-1]           # { a: b } 取 b
        for token in IDENT.findall(piece):
            into.add(token)



def _source(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


def _strip_noise(text: str) -> str:
    """去掉注释与字符串字面量，避免把中文说明里的词当成代码。"""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"(?m)//.*$", " ", text)
    text = re.sub(r"`(?:\\.|[^`\\])*`", " `` ", text, flags=re.S)
    text = re.sub(r"'(?:\\.|[^'\\\n])*'", " '' ", text)
    text = re.sub(r'"(?:\\.|[^"\\\n])*"', ' "" ', text)
    return text


def _defined_names(text: str) -> set[str]:
    names: set[str] = set()
    names |= set(re.findall(r"\bfunction\s+([A-Za-z_$][\w$]*)", text))
    names |= set(re.findall(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=", text))
    # 解构赋值：const { a, b: c } = ...
    for group in re.findall(r"\b(?:const|let|var)\s*\{([^}]*)\}\s*=", text):
        for piece in group.split(","):
            alias = piece.split(":")[-1].split("=")[0].strip()
            if re.fullmatch(r"[A-Za-z_$][\w$]*", alias):
                names.add(alias)
    # 函数参数（含解构与默认值）
    for group in re.findall(r"function\s*[A-Za-z_$\w]*\s*\(([^()]*)\)", text):
        _collect_params(group, names)
    for group in re.findall(r"\(([^()]*)\)\s*=>", text):
        _collect_params(group, names)
    for group in re.findall(r"([A-Za-z_$][\w$]*)\s*=>", text):
        names.add(group)
    names |= set(re.findall(r"\bclass\s+([A-Za-z_$][\w$]*)", text))
    for group in re.findall(r"import\s*\{([^}]*)\}", text):
        for piece in group.split(","):
            alias = piece.split(" as ")[-1].strip()
            if re.fullmatch(r"[A-Za-z_$][\w$]*", alias):
                names.add(alias)
    # 对象字面量里的简写方法：dispose() { ... }
    names |= set(re.findall(r"(?m)^\s{2,}([A-Za-z_$][\w$]*)\s*\([^()]*\)\s*\{", text))
    return names


def _bare_calls(text: str) -> set[str]:
    # 只取「前面不是 . 或 字母」的裸调用，排除 obj.method(...)
    calls = set(re.findall(r"(?<![\w$.])([A-Za-z_$][\w$]*)\s*\(", text))
    return calls - BUILTINS


def test_app_js_calls_only_defined_functions():
    text = _strip_noise(_source("app.js"))
    defined = _defined_names(text) | _defined_names(_strip_noise(_source("ui-kit.js")))
    for module in ("run-monitor.js", "overview-view.js", "workflow-view.js", "asset-view.js",
                   "form-fields.js", "virtual-list.js", "theme.js"):
        defined |= _defined_names(_strip_noise(_source(module)))
    missing = sorted(call for call in _bare_calls(text) if call not in defined)
    assert not missing, f"app.js 调用了未定义的函数：{missing}"


def test_helper_modules_call_only_defined_functions():
    defined: set[str] = set()
    for module in ("ui-kit.js", "run-monitor.js", "overview-view.js", "workflow-view.js",
                   "asset-view.js", "form-fields.js", "virtual-list.js"):
        defined |= _defined_names(_strip_noise(_source(module)))
    problems: dict[str, list[str]] = {}
    for module in ("ui-kit.js", "run-monitor.js", "overview-view.js", "workflow-view.js",
                   "asset-view.js", "form-fields.js", "virtual-list.js"):
        text = _strip_noise(_source(module))
        missing = sorted(call for call in _bare_calls(text) if call not in defined)
        if missing:
            problems[module] = missing
    assert not problems, f"模块内部调用了未定义的函数：{problems}"


def test_no_duplicate_exports_across_modules():
    """同名导出会让 app.js 的 import 直接 SyntaxError，整站白屏。"""
    seen: dict[str, list[str]] = {}
    for module in ("ui-kit.js", "run-monitor.js", "overview-view.js", "workflow-view.js",
                   "asset-view.js", "form-fields.js", "virtual-list.js", "theme.js"):
        text = _source(module)
        for name in re.findall(r"export\s+(?:async\s+)?function\s+([A-Za-z_$][\w$]*)", text):
            seen.setdefault(name, []).append(module)
    clashes = {name: mods for name, mods in seen.items() if len(mods) > 1}
    assert not clashes, f"多个模块导出了同名符号：{clashes}"


@pytest.mark.skipif(shutil.which("node") is None, reason="需要 node 才能做语法校验")
@pytest.mark.parametrize("module", ["app.js", "ui-kit.js", "run-monitor.js", "run-results.js",
                                    "overview-view.js", "workflow-view.js", "asset-view.js",
                                    "form-fields.js", "virtual-list.js", "theme.js"])
def test_modules_parse_as_esm(module: str, tmp_path):
    """按 ES module 语法校验。

    注意：`node --check x.js` 会按 CommonJS 解析，对少一个大括号的模块文件仍然通过，
    但浏览器按 module 解析会直接 SyntaxError、整站白屏。所以复制成 .mjs 再校验。
    """
    target = tmp_path / f"{module[:-3]}.mjs"
    target.write_text(_source(module), encoding="utf-8")
    result = subprocess.run(["node", "--check", str(target)], capture_output=True, text=True)
    assert result.returncode == 0, f"{module} 不是合法的 ES module：\n{result.stderr[:800]}"


@pytest.mark.skipif(shutil.which("node") is None, reason="需要 node 才能跑前端单测")
def test_frontend_unit_tests_pass():
    """前端纯函数的单测（tests/js/*.test.mjs）也要进 CI。

    这些函数负责渲染运行结果面板，靠 Python 侧断言覆盖不到。
    """
    root = Path(__file__).resolve().parents[2]
    tests_dir = root / "tests" / "js"
    if not tests_dir.is_dir() or not any(tests_dir.glob("*.test.mjs")):
        pytest.skip("没有前端单测")
    files = sorted(str(p) for p in tests_dir.glob("*.test.mjs"))
    # 注意：`node --test <目录>` 在部分 Node 版本上不认目录，必须逐个传文件
    result = subprocess.run(
        ["node", "--test", *files],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=root,
    )
    assert result.returncode == 0, f"前端单测失败：\n{result.stdout[-2000:]}\n{result.stderr[-1000:]}"
