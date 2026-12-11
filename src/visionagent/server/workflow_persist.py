"""把助手生成的工作流持久化到 config/workflows/，供工作流页复用。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from ..kernel.errors import VisionAgentError
from ..workflow.install import install_workflow
from ..workflow.spec import parse_workflow

_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{1,40}$")


def _candidate_names(preferred: str) -> list[str]:
    base = (preferred or "generated-workflow").strip().lower()
    base = re.sub(r"[^a-z0-9_-]+", "-", base).strip("-_") or "generated-workflow"
    if not base[0].isalpha():
        base = f"wf-{base}"
    # 留出 -v19 后缀的余量，同时给「vlm-check-pack-split-train-exp-eval」这类名字留够字符
    base = base[:36]
    names = [base]
    names.extend(f"{base}-v{i}" for i in range(2, 20))
    return [name for name in names if _NAME_RE.match(name)]


def _structure(yaml_text: str) -> dict[str, Any] | None:
    """解析成规范结构并去掉 name。

    name 只是「这份文件叫什么」，同一套步骤换个名字还是同一个工作流；
    如果把它算进比较，一旦第一次因为重名存成了 -v2，之后每次都匹配不上，
    就会无限堆出 -v3/-v4/-v5。
    """
    try:
        spec = parse_workflow(yaml.safe_load(yaml_text)).model_dump(mode="json")
    except Exception:  # noqa: BLE001 - 解析不了就当作不可比较
        return None
    spec.pop("name", None)
    return spec


def _same_workflow(left: str, right: str) -> bool:
    """按解析后的规范比较，忽略注释、默认字段与保存时的格式差异。"""
    a, b = _structure(left), _structure(right)
    if a is None or b is None:
        return left.strip() == right.strip()
    return a == b


def find_equivalent(state: Any, yaml_text: str) -> str:
    """在整个工作流库里找结构等价的已有工作流，返回它的名字（没有则空串）。"""
    target = _structure(yaml_text)
    if target is None:
        return ""
    for path in sorted(Path(state.workflows_dir).glob("*.yaml")):
        try:
            if _structure(path.read_text(encoding="utf-8")) == target:
                return path.stem
        except OSError:
            continue
    return ""


def save_generated_workflow(state: Any, yaml_text: str, preferred_name: str = "") -> dict[str, Any]:
    """保存并校验工作流；结构相同就复用，重名才加 -v2/-v3，绝不覆盖用户流程。

    返回 {name, path, created}；保存失败会抛出带说明的异常，由调用方决定是否吞掉。
    """
    text = (yaml_text or "").strip()
    if not text:
        raise ValueError("工作流 YAML 为空")
    names = _candidate_names(preferred_name)

    # 1) 库里有结构完全一样的工作流 → 直接沿用（哪怕它叫 -v2）
    same = find_equivalent(state, text)
    if same:
        return {"name": same, "path": str(Path(state.workflows_dir) / f"{same}.yaml"),
                "created": False}

    last_error: Exception | None = None
    for name in names:
        try:
            out = install_workflow(
                text,
                state.workflows_dir,
                state.registry,
                name=name,
                on_conflict="error",
            )
        except VisionAgentError as exc:
            last_error = exc
            if "已存在" in str(exc) or "exist" in str(exc).lower():
                continue
            raise
        return {"name": out["name"], "path": str(out["path"]), "created": True}
    raise ValueError(f"工作流保存失败：{last_error or '没有可用名称'}")
