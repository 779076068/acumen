"""Agent 工具目录：把 Skill 清单压缩成 prompt 文本、function schema 与 DSL 规范。

三个输出各司其职：
    - `catalog_for_prompt`：给 LLM 看"能选什么"（紧凑、有预算上限）
    - `skill_tools`        ：function-calling schema，无需手写（复用 manifest）
    - `workflow_schema_text`：给 LLM 看"怎么写"（DSL 精简规范）

设计约束：所有文本都必须有确定长度上限。prompt 随 skill 数量线性膨胀是最容易
被忽视的成本/稳定性问题，这里用"按类别优先级裁剪"把它压住。
"""

from __future__ import annotations

from typing import Any

from ..kernel.contracts import SkillManifest
from ..kernel.registry import SkillRegistry

# 类别优先级：越靠前越重要，超预算时从后往前裁剪
_CATEGORY_ORDER = (
    "dataset",
    "label",
    "autolabel",
    "viz",
    "train",
    "export",
    "convert",
    "eval",
    "agent",
    "log",
    "core",
    "misc",
)


def _short(text: Any, limit: int) -> str:
    """压成单行并截断，避免目录被换行/长描述撑爆。"""
    s = " ".join(str(text or "").replace("｜", "/").split())
    if len(s) <= limit:
        return s
    return s[: max(1, limit - 1)] + "…"


def _literal(value: Any, limit: int = 18) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return _short(value, limit)
    return type(value).__name__


def _catalog_line(manifest: SkillManifest) -> str:
    """单行：id｜名称｜一句话｜输入端口｜输出端口｜关键参数默认值。"""
    inputs = ",".join(
        f"{name}{'' if port.required else '?'}:{port.type}"
        for name, port in manifest.inputs.items()
    )
    outputs = ",".join(f"{name}:{port.type}" for name, port in manifest.outputs.items())
    defaults = ", ".join(
        f"{k}={_literal(v)}" for k, v in list(manifest.defaults.items())[:4]
    )
    return "- " + "｜".join(
        [
            manifest.id,
            _short(manifest.name, 18),
            _short(manifest.summary, 40),
            f"in: {_short(inputs, 64) or '-'}",
            f"out: {_short(outputs, 48) or '-'}",
            f"params: {_short(defaults, 48) or '-'}",
        ]
    )


def catalog_for_prompt(registry: SkillRegistry, max_chars: int = 6000) -> str:
    """把注册表压成紧凑目录文本，保证 `len(result) <= max_chars`。

    超出预算时按 category 优先级整块裁剪（先丢 misc/core，再丢 eval/log…），
    末尾追加一行截断说明，方便模型知道"还有没列出的能力"。
    """
    max_chars = int(max_chars)
    manifests = registry.manifests()
    header = "【skill 目录】id｜名称｜一句话｜输入端口｜输出端口｜关键参数默认值（端口名后 ? 表示可选）"
    if not manifests:
        return header + "\n（注册表为空：没有任何可用 skill）"

    by_cat: dict[str, list[tuple[str, str]]] = {}
    for manifest in manifests:
        by_cat.setdefault(manifest.category, []).append((_catalog_line(manifest), manifest.id))
    order = [c for c in _CATEGORY_ORDER if c in by_cat]
    order += sorted(c for c in by_cat if c not in _CATEGORY_ORDER)

    total = len(manifests)
    lines: list[str] = [header]
    shown: set[str] = set()
    used = len(header) + 1
    reserve = 48  # 给截断提示留的余量
    truncated = False

    for cat in order:
        block_header = f"[{cat}]"
        if used + len(block_header) + 1 + reserve > max_chars:
            truncated = True
            break
        block: list[str] = [block_header]
        used += len(block_header) + 1
        for line, skill_id in by_cat[cat]:
            if used + len(line) + 1 + reserve > max_chars:
                truncated = True
                break
            block.append(line)
            used += len(line) + 1
            shown.add(skill_id)
        lines.extend(block)
        if truncated:
            break

    if truncated or len(shown) < total:
        lines.append(f"…（已按类别优先级截断：列出 {len(shown)}/{total} 个 skill）")
    text = "\n".join(lines)
    if len(text) > max_chars:  # 硬兜底：任何情况下都不超预算
        text = text[: max(0, max_chars - 1)] + "…"
    return text


def skill_tools(registry: SkillRegistry) -> list[dict[str, Any]]:
    """function-calling 工具列表：直接复用每个 manifest 的 tool_schema()。"""
    return [manifest.tool_schema() for manifest in registry.manifests()]


_DSL_SPEC = """【工作流 DSL（visionagent/v1）】
顶层：apiVersion: visionagent/v1 · kind: Workflow · name(必填) · title · description · tags
inputs: 名称: {type: 端口类型, required: true/false, default: 值, description: 说明}
  端口类型：image image_dir label_set dataset model file dir json table report text number bool
params: 名称: 默认值（步骤里用 "${params.名称}" 引用）
steps: 列表，每项字段：
  id: 小写标识（必填、唯一）
  skill: 已注册 skill id（必填）
  with: {端口名: "${表达式}"}  必须覆盖该 skill 的必需输入
  params: {参数名: 值}
  when: "${表达式}"  为假则跳过该步
  foreach: {items: "${列表}", as: item, concurrency: 4}
  retry: {max_attempts: 2, delay_s: 2} · timeout_s: 3600 · continue_on_error: false
outputs: 名称: "${steps.某步.outputs.某端口}"
表达式：整值引用 "${steps.detect.outputs.labels}"；字符串内插 "run-${run.id}"。
  可用命名空间：inputs.* / params.* / steps.<id>.outputs.<port> / steps.<id>.metrics.* / run.id / run.dir / env.*
  支持算术、比较、and/or/not、in、三元 a if c else b、下标、len()/min()/max()/round()。
  禁止方法调用、lambda、赋值。
硬约束：skill 只能取自 skill 目录；with 的 key 必须是该 skill 声明的输入端口；
  必须声明 inputs 与 outputs；不要输出解释文字。

【可运行性】
1. 必需输入必须绑定；上游可给用 ${steps.x.outputs.y}，用户给的暴露成 inputs。
2. 用户会变的量（图片/标签目录、类别表、模型）必须暴露成 inputs。
3. autolabel.vlm 必须给 classes（绑定 ${inputs.classes}）或 allow_new_classes: true。
4. autolabel.yolo 用 ${inputs.model}，params 暴露 backend（auto|mock）。

最小示例（照此结构扩写）：
apiVersion: visionagent/v1
kind: Workflow
name: demo-flow
inputs: {images: {type: image_dir, required: true}}
steps:
  - id: scan
    skill: dataset.scan
    with: {source: "${inputs.images}"}
outputs: {images: "${steps.scan.outputs.images}"}"""


def workflow_schema_text() -> str:
    """给 LLM 的 DSL 精简规范（<=1500 字符）。"""
    return _DSL_SPEC
