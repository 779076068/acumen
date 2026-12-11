"""排查：为什么端口类型不匹配时编译器一声不吭。"""

from __future__ import annotations

import yaml

from visionagent.kernel.registry import SkillRegistry
from visionagent.workflow.compile import compile_workflow, _type_compatible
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


def main() -> int:
    spec = parse_workflow(yaml.safe_load(BAD))
    compiled = compile_workflow(spec, SkillRegistry())
    print("manifests keys:", list(compiled.manifests))
    print("warnings:", compiled.warnings)
    print("json → dataset 兼容吗:", _type_compatible("json", "dataset"))
    for step in spec.steps:
        print("step", step.id, "skill", step.skill, "with", step.with_)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
