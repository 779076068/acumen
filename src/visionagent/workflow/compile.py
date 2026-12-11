"""静态编译：校验 + 依赖推断 + 拓扑排序 + 端口类型检查。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..kernel.contracts import SkillManifest
from ..kernel.errors import WorkflowValidationError
from ..kernel.expr import extract_output_refs, extract_step_refs
from ..kernel.registry import SkillRegistry
from .spec import StepSpec, WorkflowSpec


@dataclass
class CompiledWorkflow:
    spec: WorkflowSpec
    order: list[str]
    deps: dict[str, set[str]]
    warnings: list[str] = field(default_factory=list)
    manifests: dict[str, SkillManifest] = field(default_factory=dict)

    def step(self, step_id: str) -> StepSpec:
        s = self.spec.step(step_id)
        assert s is not None
        return s


def _iter_step_expressions(step: StepSpec):
    for k, v in step.with_.items():
        yield f"steps.{step.id}.with.{k}", v
    for k, v in step.params.items():
        yield f"steps.{step.id}.params.{k}", v
    if step.when:
        yield f"steps.{step.id}.when", step.when
    if step.foreach:
        yield f"steps.{step.id}.foreach.items", step.foreach.items
        if step.foreach.key:
            yield f"steps.{step.id}.foreach.key", step.foreach.key


def _type_compatible(src: str, dst: str) -> bool:
    if src == dst or "any" in (src, dst):
        return True
    family = {
        "image": {"image", "file", "dir", "image_set"},
        "image_dir": {"image_dir", "dir", "file", "image_set"},
        "image_set": {"image_set", "image_dir", "json", "table", "dir", "file"},
        "label_set": {"label_set", "dir", "file"},
        # 数据集是目录：能按目录处理的下游（如 eval.detect 会自动落到 val）都算兼容
        "dataset": {"dataset", "dir", "file", "label_set", "image_set", "image_dir"},
        "model": {"model", "file"},
        "report": {"report", "file"},
        "json": {"json", "table", "image_set"},
        "table": {"table", "json"},
    }
    return dst in family.get(src, {src})


# 「说得出名字」的类型：两边都是它们且不兼容时，就是真的接错了，
# 直接判错而不是警告——否则端口类型只是注释，编排器无法据它拦问题。
CONCRETE_TYPES = {"image_dir", "image_set", "label_set", "dataset", "model", "report"}


def compile_workflow(spec: WorkflowSpec, registry: SkillRegistry) -> CompiledWorkflow:
    issues: list[dict[str, Any]] = []
    warnings: list[str] = []
    ids = [s.id for s in spec.steps]
    id_set = set(ids)

    manifests: dict[str, SkillManifest] = {}
    for step in spec.steps:
        if step.skill not in registry:
            issues.append({
                "level": "error", "where": f"steps.{step.id}.skill",
                "message": f"未注册的 skill `{step.skill}`（可用：{', '.join(registry.ids()[:8])}…）",
            })
            continue
        manifest = registry.get(step.skill).manifest()
        manifests[step.id] = manifest
        unknown = set(step.with_) - set(manifest.inputs)
        if unknown:
            issues.append({
                "level": "error", "where": f"steps.{step.id}.with",
                "message": f"未知输入 {sorted(unknown)}，{manifest.id} 只接受 {sorted(manifest.inputs)}",
            })
        missing = [k for k in manifest.required_inputs() if k not in step.with_]
        if missing and not step.foreach:
            issues.append({
                "level": "error", "where": f"steps.{step.id}.with",
                "message": f"缺少必需输入 {missing}",
            })
        elif missing:
            issues.append({
                "level": "error", "where": f"steps.{step.id}.with",
                "message": f"缺少必需输入 {missing}（foreach 也需显式绑定）",
            })
        if step.foreach and step.foreach.as_ in manifest.inputs and step.foreach.as_ not in step.with_:
            warnings.append(
                f"{step.id}: foreach 变量 `{step.foreach.as_}` 与同名输入冲突，注意 with 中显式引用"
            )

    # 依赖推断
    deps: dict[str, set[str]] = {sid: set() for sid in ids}
    for step in spec.steps:
        for sid in step.needs:
            if sid not in id_set:
                issues.append({"level": "error", "where": f"steps.{step.id}.needs",
                               "message": f"needs 引用了不存在的步骤 `{sid}`"})
            else:
                deps[step.id].add(sid)
        for where, value in _iter_step_expressions(step):
            for ref in extract_step_refs(value):
                if ref not in id_set:
                    issues.append({"level": "error", "where": where,
                                   "message": f"表达式引用了不存在的步骤 `steps.{ref}`"})
                elif ref == step.id:
                    issues.append({"level": "error", "where": where,
                                   "message": "步骤不能引用自身输出"})
                else:
                    deps[step.id].add(ref)
            if step.id in manifests:
                # 注意：manifests 的 key 是 **步骤 id**，不是 skill id。
                # 这里以前写的 step.skill，永远匹配不上，整段端口类型校验是死代码。
                src_manifest = manifests[step.id]
                for ref_step, ref_port in extract_output_refs(value):
                    if ref_step not in manifests:
                        continue
                    out = manifests[ref_step].outputs.get(ref_port)
                    if out is None:
                        issues.append({"level": "warning", "where": where,
                                       "message": f"`{ref_step}` 未声明输出 `{ref_port}`"})
                        continue
                    if where.startswith(f"steps.{step.id}.with."):
                        port_name = where.rsplit(".", 1)[-1]
                        dst = src_manifest.inputs.get(port_name)
                        if dst and not _type_compatible(out.type, dst.type):
                            message = (f"{step.id}.{port_name}: 端口类型 "
                                       f"{out.type} → {dst.type} 不兼容")
                            if out.type in CONCRETE_TYPES and dst.type in CONCRETE_TYPES:
                                issues.append({"level": "error", "where": where,
                                               "message": message})
                            else:
                                warnings.append(message + "（可能不兼容）")

    # 输出表达式校验
    for name, value in spec.outputs.items():
        for ref in extract_step_refs(value):
            if ref not in id_set:
                issues.append({"level": "error", "where": f"outputs.{name}",
                               "message": f"引用了不存在的步骤 `{ref}`"})

    errors = [i for i in issues if i["level"] == "error"]
    if errors:
        raise WorkflowValidationError("工作流校验未通过", issues)

    order = _toposort(ids, deps)
    if order is None:
        cycle = _find_cycle(deps)
        raise WorkflowValidationError(
            "工作流存在循环依赖",
            [{"level": "error", "where": "steps", "message": f"环：{' → '.join(cycle)}"}],
        )
    return CompiledWorkflow(spec=spec, order=order, deps=deps, warnings=warnings, manifests=manifests)


def _toposort(ids: list[str], deps: dict[str, set[str]]) -> list[str] | None:
    remaining = {sid: set(deps[sid]) for sid in ids}
    order: list[str] = []
    while remaining:
        ready = [sid for sid in ids if sid in remaining and not remaining[sid]]
        if not ready:
            return None
        for sid in ready:
            order.append(sid)
            remaining.pop(sid)
        for rest in remaining.values():
            rest.difference_update(ready)
    return order


def _find_cycle(deps: dict[str, set[str]]) -> list[str]:
    seen: list[str] = []
    for start in deps:
        stack = [(start, [start])]
        visited: set[str] = set()
        while stack:
            node, path = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            for nxt in deps.get(node, ()):  # deps[a] = a 依赖谁
                if nxt in path:
                    return path[path.index(nxt):] + [nxt]
                stack.append((nxt, path + [nxt]))
        seen.append(start)
    return seen[:2] + seen[:1]
