"""把一份工作流 YAML 安装进 `config/workflows/`。

被两处复用：
    - Skill `workflow.install`（在工作流里显式落盘，可审计）
    - HTTP `POST /api/workflows`（控制台/助手保存草案）

安全约束：
    - 先 parse + compile 校验，校验不过不写盘；
    - 文件名 slug 化，禁止路径穿越；
    - 重名默认改名（`-2`、`-3`），可选覆盖或报错。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from ..kernel.errors import InvalidInputError
from ..kernel.registry import SkillRegistry
from .compile import compile_workflow
from .spec import WorkflowSpec, dump_workflow, parse_workflow

_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
ON_CONFLICT = ("rename", "overwrite", "error")


def slugify(text: str, fallback: str = "workflow") -> str:
    s = _SLUG_RE.sub("-", str(text or "").strip().lower())
    s = re.sub(r"-{2,}", "-", s).strip("-_")
    return (s or fallback)[:48]


def _unique_path(base: Path, name: str, on_conflict: str) -> Path:
    target = base / f"{name}.yaml"
    if not target.exists():
        return target
    if on_conflict == "overwrite":
        return target
    if on_conflict == "error":
        raise InvalidInputError(f"工作流 `{name}` 已存在（on_conflict=error）")
    for i in range(2, 100):
        cand = base / f"{name}-{i}.yaml"
        if not cand.exists():
            return cand
    raise InvalidInputError(f"`{name}` 重名过多，请手动指定 name")


def install_workflow(
    yaml_text: str,
    workflows_dir: str | Path,
    registry: SkillRegistry,
    *,
    name: str | None = None,
    on_conflict: str = "rename",
    dry_run: bool = False,
) -> dict[str, Any]:
    """校验并写入工作流目录，返回 {name, path, spec, overwritten}。"""
    text = (yaml_text or "").strip()
    if not text:
        raise InvalidInputError("工作流 YAML 为空")
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise InvalidInputError(f"YAML 解析失败：{exc}") from exc
    if not isinstance(data, dict):
        raise InvalidInputError("工作流 YAML 顶层必须是 mapping")

    spec: WorkflowSpec = parse_workflow(data)
    compile_workflow(spec, registry)  # 校验不过直接抛 WorkflowValidationError

    if on_conflict not in ON_CONFLICT:
        raise InvalidInputError(f"on_conflict 只能是 {', '.join(ON_CONFLICT)}")

    base = Path(workflows_dir)
    base.mkdir(parents=True, exist_ok=True)
    final_name = slugify(name or spec.name or "workflow")
    target = _unique_path(base, final_name, on_conflict)
    final_stem = target.stem
    overwritten = target.exists()

    # 文件名即工作流名：把 YAML 内 name 同步成最终文件名，
    # 否则列表里显示旧名、且会和已有同名工作流冲突
    if spec.name != final_stem:
        spec = spec.model_copy(update={"name": final_stem})

    if not dry_run:
        target.write_text(
            "# 由 VisionAgent 生成/保存；可直接 `va run <name>` 或在工作流页打开\n" + dump_workflow(spec),
            encoding="utf-8",
        )
    return {
        "name": final_stem,
        "path": str(target),
        "spec": spec,
        "overwritten": overwritten,
        "dry_run": dry_run,
    }
