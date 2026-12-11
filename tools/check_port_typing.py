"""验证：端口类型不是装饰 —— 接错线编译器会拦下来。"""

from __future__ import annotations

import yaml

from visionagent.kernel.registry import SkillRegistry
from visionagent.workflow.compile import compile_workflow
from visionagent.workflow.spec import parse_workflow

BAD = """
apiVersion: visionagent/v1
kind: Workflow
name: type-check-demo
steps:
  - id: scan
    skill: dataset.scan
    with:
      source: "D:/any/dir"
  - id: train
    skill: train.yolo
    with:
      dataset: "${steps.scan.outputs.summary}"
"""

GOOD = """
apiVersion: visionagent/v1
kind: Workflow
name: type-check-good
steps:
  - id: scan
    skill: dataset.scan
    with:
      source: "D:/any/dir"
  - id: ingest
    skill: dataset.ingest
    with:
      images: "${steps.scan.outputs.images}"
  - id: train
    skill: train.yolo
    with:
      dataset: "${steps.ingest.outputs.dataset}"
"""


def main() -> int:
    reg = SkillRegistry()
    for name, text in (("接错（summary → dataset）", BAD), ("接对（dataset → dataset）", GOOD)):
        spec = parse_workflow(yaml.safe_load(text))
        try:
            compiled = compile_workflow(spec, reg)
            warns = [w for w in (compiled.warnings or []) if "端口类型" in w]
            print(f"{name}: 编译通过（不阻断）"
                  + (f"，警告：{warns}" if warns else "，无类型警告"))
        except Exception as exc:  # noqa: BLE001
            print(f"{name}: {type(exc).__name__} — {str(exc).splitlines()[0][:160]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
