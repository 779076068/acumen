"""Agent 层提示词模板：规划（文本→YAML）、VLM 审阅、失败解释。

约定：
    - 提示词里只出现"能力/端口/语法"，绝不出现密钥、绝对路径或环境变量值；
    - 所有模板都要求模型只输出结构化内容（YAML 代码块 / JSON），便于机器校验；
    - 失败反馈（feedback）会被截断后回灌，避免上下文无限增长。
"""

from __future__ import annotations

from ..brand import PRODUCT_NAME

import json
from typing import Any, Iterable

# --------------------------------------------------------------------------- #
# 工作流规划
# --------------------------------------------------------------------------- #
PLANNER_SYSTEM = (
    f"你是{PRODUCT_NAME}的工作流编译器前端。"
    "你的唯一任务是输出一个符合 visionagent/v1 规范的工作流 YAML。"
    "规则：只输出一个 ```yaml 代码块，不写任何解释、寒暄或 Markdown 说明；"
    "steps[].skill 只能使用用户提供的 skill 目录中存在的 id；"
    "steps[].with 的 key 只能使用该 skill 声明的输入端口名；"
    "必须显式声明 inputs 与 outputs；"
    "需求无法完全满足时，用最接近的已注册 skill 组合，不要臆造 skill 或端口。"
)


def planner_prompt(
    request: str,
    catalog: str,
    dsl: str,
    *,
    feedback: Iterable[str] | None = None,
    previous_yaml: str | None = None,
    max_feedback: int = 12,
) -> str:
    """组装规划提示词：需求 + skill 目录 + DSL + 上一轮 YAML 与错误清单。"""
    parts = [
        "## 任务\n把下面的自然语言需求翻译成一个可直接执行的工作流 YAML。",
        f"## 需求\n{request.strip()}",
        f"## 可用 skill 目录\n{catalog}",
        f"## 工作流语法\n{dsl}",
    ]
    if previous_yaml and previous_yaml.strip():
        parts.append(f"## 上一轮生成的 YAML（在此基础上修复）\n```yaml\n{previous_yaml.strip()[:3000]}\n```")
    feedback = [str(x) for x in (feedback or []) if str(x).strip()]
    if feedback:
        lines = feedback[:max_feedback]
        parts.append("## 上一轮输出的问题（必须逐条修正）\n- " + "\n- ".join(lines))
    parts.append(
        "## 输出格式\n只输出 ```yaml 代码块；第一行必须是 apiVersion: visionagent/v1；"
        "不要输出解释，不要输出除 YAML 之外的内容。"
    )
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- #
# 标注结果 VLM 抽样复核
# --------------------------------------------------------------------------- #
REVIEW_VLM_SYSTEM = (
    "你是目标检测数据标注的质检员。"
    "只输出一个 JSON 对象，形如 "
    '{"missing": [{"label": "类别名", "bbox": [cx, cy, w, h]}], "wrong": [{"label": "类别名", '
    '"bbox": [cx, cy, w, h], "reason": "原因"}]}；'
    "bbox 为归一化中心点坐标（0~1）。没有问题就返回空数组。不要解释。"
)


def review_vlm_prompt(
    classes: list[str],
    boxes: list[dict[str, Any]],
    *,
    image_name: str = "",
) -> str:
    """请 VLM 判断漏标/错标：给出类别表与现有框，让它只在必要时补充。"""
    payload = json.dumps(boxes[:50], ensure_ascii=False)
    return (
        f"图片：{image_name or '（未命名）'}\n"
        f"任务类别表：{', '.join(classes) if classes else '（未知）'}\n"
        f"已有标注框（归一化 cx cy w h，最多 50 个）：{payload}\n"
        "请检查这张图：\n"
        "1) 图里明显存在、但上面列表没有覆盖的目标 → 放进 missing；\n"
        "2) 框的位置或类别明显错误 → 放进 wrong 并说明 reason。\n"
        "只返回 JSON，不要解释。"
    )


# --------------------------------------------------------------------------- #
# 运行失败解释
# --------------------------------------------------------------------------- #
EXPLAIN_SYSTEM = (
    f"你是{PRODUCT_NAME}的运行诊断助手，熟悉工作流引擎、Skill 契约与常见工程故障。"
    "只输出一个 JSON 对象："
    '{"summary": "一句话结论", "root_cause": "根因（人话）", '
    '"suggestions": ["可执行建议1", "建议2", "建议3"]}。'
    "不要输出 JSON 之外的任何文字。"
)


def explain_prompt(facts: dict[str, Any], max_chars: int = 6000) -> str:
    """把运行事实（run.json/失败步骤/错误片段）压成诊断提示词。"""
    text = json.dumps(facts, ensure_ascii=False, indent=2, default=str)
    if len(text) > max_chars:
        text = text[: max_chars - 1] + "…"
    return (
        "## 运行事实\n"
        f"```json\n{text}\n```\n\n"
        "## 要求\n"
        "判断失败的直接根因，给出 3 条可直接执行的修复建议（中文，具体到参数/命令/路径级别）。"
        "只输出 JSON，字段：summary / root_cause / suggestions。"
    )
