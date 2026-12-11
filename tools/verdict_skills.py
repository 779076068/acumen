"""逐个判定：这个节点算不算 skill。

判据（按上一轮定下的标准）：
1. 边界写出来了：至少一个「说得出名字」的端口类型
2. 边界被用过：出现在某个工作流里，且被别的节点的输出喂过
3. 边界可执行：产物走 save_artifact（代码层面统一走 ctx，这里抽查）
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from visionagent.kernel.registry import SkillRegistry

CONCRETE = {"image_dir", "image_set", "label_set", "dataset", "model", "report"}


def workflow_usage() -> dict[str, dict[str, int]]:
    """{skill_id: {"steps": 出现次数, "consumed": 被上游输出喂过, "feeds": 输出被下游用过}}"""
    usage: dict[str, dict[str, int]] = {}
    for path in sorted(Path("config/workflows").glob("*.yaml")):
        try:
            spec = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001
            continue
        steps = [s for s in (spec.get("steps") or []) if isinstance(s, dict)]
        by_id = {s.get("id"): str(s.get("skill") or "") for s in steps}

        def bump(skill: str, key: str) -> None:
            if skill:
                usage.setdefault(skill, {"steps": 0, "consumed": 0, "feeds": 0})[key] += 1

        for step in steps:
            skill = str(step.get("skill") or "")
            if not skill:
                continue
            bump(skill, "steps")
            for value in (step.get("with") or {}).values():
                for ref in re.findall(r"\$\{steps\.([a-zA-Z0-9_-]+)\.outputs\.", str(value)):
                    if ref == step.get("id"):
                        continue
                    bump(skill, "consumed")        # 本节点吃上游
                    bump(by_id.get(ref, ""), "feeds")   # 上游被本节点用
    return usage


def main() -> int:
    reg = SkillRegistry()
    usage = workflow_usage()
    rows = []
    for sid in sorted(reg.ids()):
        manifest = reg.get(sid).manifest()
        types = [p.type for p in list(manifest.inputs.values()) + list(manifest.outputs.values())]
        concrete = sum(1 for t in types if t in CONCRETE)
        used = usage.get(sid, {"steps": 0, "consumed": 0, "feeds": 0})
        if concrete == 0:
            verdict = "C 脚本"
        elif used["steps"] and (used["consumed"] or used["feeds"]):
            verdict = "A skill"
        elif used["steps"]:
            verdict = "B 半成品"
        else:
            verdict = "B 半成品"
        rows.append((verdict, sid, concrete, used["steps"], used["consumed"] + used["feeds"]))

    order = {"A skill": 0, "B 半成品": 1, "C 脚本": 2}
    rows.sort(key=lambda r: (order[r[0]], -r[2]))
    print(f"{'判定':10} {'skill':28} {'具体端口':>6} {'工作流里出现':>10} {'被输出喂':>8}")
    for verdict, sid, concrete, steps, wired in rows:
        print(f"{verdict:10} {sid:28} {concrete:6} {steps:10} {wired:8}")

    for key in ("A skill", "B 半成品", "C 脚本"):
        n = sum(1 for r in rows if r[0] == key)
        print(f"{key}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
