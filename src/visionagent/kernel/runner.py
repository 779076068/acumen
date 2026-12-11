"""直接调用单个 skill（不经过工作流引擎），供单测/调试/UI 单步执行使用。"""

from __future__ import annotations

import json
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from .config import PlatformConfig, load_config
from .contracts import SkillResult
from .context import SkillContext
from .log import EventLogger
from .registry import SkillRegistry, get_registry


def run_skill_direct(
    skill_id: str,
    inputs: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    workdir: str | Path | None = None,
    config: PlatformConfig | None = None,
    registry: SkillRegistry | None = None,
    echo: bool = False,
    run_dir: str | Path | None = None,
    run_id: str | None = None,
    step_id: str | None = None,
) -> SkillResult:
    """在当前进程同步执行一个 skill。

    - 默认产物写在 `<workdir>/direct-<uuid>/`（不传 workdir 时用临时目录，不自动删除，便于排查）
    - 需要串联多个 skill（上游产物给下游）时，显式传同一个 `run_dir`（可选 run_id），
      产物会登记在该 run 目录内，第二/三次调用的输入就能直接引用。
    """
    reg = registry or get_registry()
    skill = reg.get(skill_id)
    cfg = config or load_config()
    run_id = run_id or f"direct-{uuid.uuid4().hex[:8]}"
    if run_dir is not None:
        root_run = Path(run_dir)
    else:
        root = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="va-direct-"))
        if root.name in ("out", "tmp") or root.parent.name == "steps":
            root_run = root
        else:
            root_run = root / run_id
    run_dir = root_run
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = EventLogger(run_dir=run_dir, run_id=run_id, echo=echo)
    logger.emit("run.started", workflow="direct", skill=skill_id)
    ctx = SkillContext(
        run_id=run_id,
        run_dir=run_dir,
        config=cfg,
        logger=logger,
        step_id=step_id or skill_id.replace(".", "_"),
        cancel_event=threading.Event(),
    )
    model = skill.validate_params(params or {})
    merged_inputs = dict(inputs or {})
    for name, port in skill.manifest().inputs.items():
        if merged_inputs.get(name) is None and port.default is not None:
            merged_inputs[name] = port.default
    missing = [k for k in skill.manifest().required_inputs() if merged_inputs.get(k) is None]
    if missing:
        from .errors import InvalidInputError

        raise InvalidInputError(f"{skill_id} 缺少必需输入：{', '.join(missing)}")
    try:
        result = skill.run(ctx, merged_inputs, model)
    finally:
        logger.emit("run.finished", workflow="direct", skill=skill_id)
        logger.close()
    if not isinstance(result, SkillResult):  # 宽容一下，帮作者省事
        result = SkillResult(outputs=dict(result or {}))
    return result


def write_skill_report(result: SkillResult, path: str | Path) -> Path:
    p = Path(path)
    p.write_text(json.dumps(result.model_dump(), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return p
