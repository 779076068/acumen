"""权重的统一查找：把「用户怎么叫」和「文件在哪」对上。

为什么需要单独一层：
用户和助手说的是资产名（`mask-demo-pt`），磁盘上叫 `best.pt`，还可能在项目目录里。
以前每个 skill 各写一套查找逻辑，结果 chat 认得、导出不认得，同一个模型在对话里能用、
一到工作流里就报「模型文件不存在」。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

WEIGHT_SUFFIXES = (".pt", ".onnx", ".engine", ".pth")


def run_project(ctx: Any) -> str:
    """从运行记录里读这次运行属于哪个项目（skill 自己不知道）。"""
    try:
        run_json = Path(ctx.run_dir) / "run.json"
        if not run_json.is_file():
            return ""
        return str(json.loads(run_json.read_text(encoding="utf-8")).get("project") or "")
    except Exception:  # noqa: BLE001 - 读不到就当没有项目
        return ""


def search_dirs(ctx: Any) -> list[Path]:
    """权重可能出现的目录，按优先级排。"""
    dirs: list[Path] = []
    config = getattr(ctx, "config", None)
    if config is not None:
        cache = Path(config.cache_dir) / "models" if config.cache_dir else None
        if cache is not None:
            dirs.append(cache)
        if getattr(config, "data_dir", ""):
            dirs.append(Path(config.data_dir) / "models")
        project = run_project(ctx)
        if project and getattr(config, "projects_dir", ""):
            dirs.append(Path(config.projects_dir) / project / "models")
    return [d for d in dirs if d]


def resolve_weight(
    value: Any,
    *,
    dirs: Iterable[Path] = (),
    kind_hint: str = "",
) -> Path | None:
    """把「路径 / 资产名 / 资产名/文件名」解析成真实文件；找不到返回 None。

    查找顺序：
    1. 原样当路径（绝对或相对当前工作目录）
    2. 各目录下同名文件
    3. 各目录下以该名字命名的资产目录里的权重（`models/mask-demo-pt/best.pt`）
    """
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    raw = str(value or "").strip()
    if not raw:
        return None

    direct = Path(raw).expanduser()
    try:
        if direct.is_file():
            return direct.resolve()
    except OSError:
        pass

    name = Path(raw).name
    for base in dirs:
        base = Path(base)
        try:
            if not base.is_dir():
                continue
        except OSError:
            continue
        for cand in (base / raw, base / name):
            try:
                if cand.is_file():
                    return cand.resolve()
            except OSError:
                continue
        # 资产目录：名字本身就是目录名
        asset = base / raw.split("/")[0].split("\\")[0]
        try:
            if asset.is_dir():
                files = sorted(p for p in asset.rglob("*")
                               if p.is_file() and p.suffix.lower() in WEIGHT_SUFFIXES)
                if kind_hint:
                    files.sort(key=lambda p: p.suffix.lower() != f".{kind_hint}")
                if files:
                    return files[0].resolve()
        except OSError:
            continue
    return None
