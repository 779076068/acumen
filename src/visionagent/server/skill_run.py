"""单步执行：把一个 skill 调用包装成单步骤任务（不经工作流编排）。

和「试跑」不同，这里是正式入口：输入/参数会作为工作流输入写进 run.json，
所以运行详情能看到、也能用同样的参数再执行一次。
"""

from __future__ import annotations

from typing import Any

from ..kernel.errors import InvalidInputError
from ..workflow.spec import WorkflowSpec, parse_workflow


def build_single_skill_spec(
    skill: Any,
    inputs: dict[str, Any],
    params: dict[str, Any] | None = None,
) -> WorkflowSpec:
    """构造只跑一个 skill 的 WorkflowSpec。

    输入以 `${inputs.x}` 形式绑定到步骤，参数以 `${params.y}` 绑定；
    这样 start_run 会把它们写进 run.json，重跑时能原样取回。
    """
    manifest = skill.manifest()
    declared: dict[str, Any] = {}
    binding: dict[str, Any] = {}
    for name, port in manifest.inputs.items():
        declared[name] = port.model_dump(exclude_none=True)
        if name in inputs and inputs[name] not in (None, ""):
            binding[name] = "${inputs.%s}" % name

    step_params: dict[str, Any] = {}
    for name in (params or {}):
        step_params[name] = "${params.%s}" % name

    data: dict[str, Any] = {
        "apiVersion": "visionagent/v1",
        "kind": "Workflow",
        "name": f"skill-{manifest.id.replace('.', '-')}",
        "title": f"单步执行：{manifest.name}",
        "description": "由 Web 控制台「技能目录 → 单步执行」生成的一次性任务",
        "group": "单步执行",
        "tags": ["skill-run"],
        "inputs": declared,
        "params": dict(params or {}),
        "steps": [{
            "id": "run",
            "skill": manifest.id,
            "name": manifest.name,
            "with": binding,
            "params": step_params,
        }],
        "outputs": {name: "${steps.run.outputs.%s}" % name for name in manifest.outputs},
    }
    try:
        return parse_workflow(data)
    except Exception as exc:  # noqa: BLE001 - 构造失败要给出可读信息
        raise InvalidInputError(f"构造单步执行任务失败：{exc}") from exc
