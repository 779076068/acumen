"""扫描所有工作流：修好端口类型检查后，哪些流程会冒出新警告。"""

from __future__ import annotations

from pathlib import Path

import yaml

from visionagent.kernel.registry import SkillRegistry
from visionagent.workflow.compile import compile_workflow
from visionagent.workflow.spec import parse_workflow


def main() -> int:
    reg = SkillRegistry()
    root = Path("config/workflows")
    total = 0
    flagged = []
    for path in sorted(root.glob("*.yaml")):
        total += 1
        try:
            spec = parse_workflow(yaml.safe_load(path.read_text(encoding="utf-8")))
            compiled = compile_workflow(spec, reg)
        except Exception as exc:  # noqa: BLE001
            flagged.append((path.name, f"编译失败：{type(exc).__name__}"))
            continue
        type_warns = [w for w in compiled.warnings if "端口类型" in w]
        if type_warns:
            flagged.append((path.name, "; ".join(type_warns)))
    print(f"共 {total} 个工作流，{len(flagged)} 个有端口类型警告：")
    for name, msg in flagged:
        print(f"  {name}: {msg[:140]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
