"""工作流规划器：自然语言 → WorkflowSpec。

两条路径，同一条出口：
    1) 有可用 LLM：prompt = 系统指令 + skill 目录 + DSL 规范 + 需求 → YAML → 编译器校验，
       校验失败把错误清单回灌重试（默认最多 3 轮）；
    2) 无 LLM / 全部轮次失败：`template_plan` 关键词模板降级，只引用**当前已注册**的 skill。

产物始终是 `PlanResult`：成功时带 `WorkflowSpec`，失败时 `spec=None` + 非空 issues，
绝不假装成功，也绝不因为"没有 key"而抛异常（由调用方决定要不要报错）。
"""

from __future__ import annotations

from ..brand import PRODUCT_NAME

import inspect
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..kernel.config import PlatformConfig, load_config
from ..kernel.contracts import PortSpec
from ..kernel.errors import (
    ExternalServiceError,
    InvalidInputError,
    VisionAgentError,
    WorkflowValidationError,
)
from ..kernel.registry import SkillRegistry, get_registry
from ..workflow.compile import _type_compatible, compile_workflow
from ..workflow.spec import StepSpec, WorkflowSpec, dump_workflow, parse_workflow
from . import prompts
from .llm import LLMClient, build_client
from .tools import catalog_for_prompt, workflow_schema_text

# 原始输出最多留这么多字符（防止把几万字塞进 RunRecord/日志）
_RAW_LIMIT = 4000

_FENCE_RE = re.compile(r"```(?:yaml|yml|YAML)?\s*(.*?)```", re.S)


@dataclass
class PlanResult:
    """一次规划的完整结果（含过程证据，便于 UI 展示与排障）。"""

    spec: WorkflowSpec | None = None
    yaml_text: str = ""
    issues: list[str] = field(default_factory=list)
    attempts: int = 0
    provider: str = ""
    raw: list[str] = field(default_factory=list)
    used_fallback: bool = False


# --------------------------------------------------------------------------- #
# LLM 侧小工具
# --------------------------------------------------------------------------- #
def _truncate(text: str, limit: int = _RAW_LIMIT) -> str:
    text = text or ""
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _provider_label(client: Any) -> str:
    if client is None:
        return "template"
    cfg = getattr(client, "cfg", None)
    name = str(getattr(cfg, "name", "") or "")
    kind = str(getattr(cfg, "kind", "") or "")
    return name or kind or type(client).__name__


def _client_usable(client: Any) -> bool:
    """判断客户端能不能真的产出工作流。

    mock provider 只有在配置了 `extra.mock_text`（脚本化输出）时才可能返回 YAML，
    否则它只会回一段固定的 objects JSON——直接判为不可用，省掉三轮无用调用。
    """
    if client is None:
        return False
    if not bool(getattr(client, "available", True)):
        return False
    cfg = getattr(client, "cfg", None)
    if getattr(cfg, "kind", "") == "mock" and not (getattr(cfg, "extra", None) or {}).get("mock_text"):
        return False
    return True


def _try_build_client(config: PlatformConfig | None, provider_name: str | None) -> LLMClient | None:
    if config is None:
        return None
    try:
        provider_cfg = config.provider(provider_name)
    except Exception:  # 未配置 / 名字写错 → 当作无 LLM
        return None
    try:
        # 密钥可能来自控制台保存的本地密钥（config/local.yaml），不只是环境变量
        return build_client(provider_cfg, config.resolve_api_key(provider_cfg))
    except Exception:  # 无密钥 / 依赖缺失 → 当作无 LLM
        return None


def _chat_text(client: Any, prompt: str, system: str) -> str:
    """调用 client.chat，兼容只接受 prompt 的简化 fake client。"""
    fn = getattr(client, "chat", None)
    if fn is None:
        raise ExternalServiceError("LLM 客户端不支持 chat()")
    accepts_system = False
    try:
        sig = inspect.signature(fn)
        accepts_system = "system" in sig.parameters or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_system = False
    resp = fn(prompt, system=system) if accepts_system else fn(prompt)
    if isinstance(resp, str):
        return resp
    return str(getattr(resp, "text", "") or "")


def _extract_yaml(text: str) -> str:
    """从模型输出里抠出 YAML：优先代码块，其次从 apiVersion 起截。"""
    body = (text or "").strip()
    if not body:
        return ""
    match = _FENCE_RE.search(body)
    if match:
        body = match.group(1).strip()
    lines = body.splitlines()
    for idx, line in enumerate(lines):
        if line.strip().startswith("apiVersion:"):
            return "\n".join(lines[idx:]).strip()
    return body


def _issue_lines(exc: WorkflowValidationError, tag: str) -> list[str]:
    lines: list[str] = []
    for item in getattr(exc, "issues", None) or []:
        where = item.get("where") or "?"
        lines.append(f"{tag}[{item.get('level', 'error')}] {where}: {item.get('message', '')}")
    if not lines:
        lines.append(f"{tag}失败：{exc}")
    return lines


def _validate_spec(spec: WorkflowSpec, registry: SkillRegistry, validate: bool) -> list[str]:
    """编译校验；返回问题清单（空表示通过）。"""
    if not validate:
        return []
    try:
        compile_workflow(spec, registry)
    except WorkflowValidationError as exc:
        return _issue_lines(exc, "校验")
    except Exception as exc:  # 编译器内部错误也要变成可回灌的问题
        return [f"校验异常：{type(exc).__name__}: {exc}"]
    return []


def _planner_meta(result: PlanResult, max_attempts: int) -> dict[str, Any]:
    return {
        "provider": result.provider,
        "attempts": result.attempts,
        "max_attempts": max_attempts,
        "used_fallback": result.used_fallback,
    }


_EMPTY_VALUE_RE = re.compile(r"^(\s*)([a-z_]+):\s*(\[\]|\{\}|''|\"\")\s*$")
# 这些字段为空时直接省略，让生成的 YAML 贴近 docs/workflow-spec.md 的示例
_DROP_EMPTY_KEYS = {
    "needs", "params", "name", "notes", "meta", "tags", "version", "title",
    "description", "inputs", "outputs",
}


def render_spec_yaml(spec: WorkflowSpec) -> str:
    """把 WorkflowSpec 渲染成符合 DSL 文档的 YAML。

    `dump_workflow` 输出的是字段名（api_version）且会带上大量空值字段；
    这里改回官方写法 `apiVersion` 并去掉空噪音，便于人读、diff 与直接 `va run`。
    """
    text = dump_workflow(spec)
    lines: list[str] = []
    for line in text.splitlines():
        if line.lstrip().startswith("api_version:"):
            lines.append(line.replace("api_version:", "apiVersion:", 1))
            continue
        match = _EMPTY_VALUE_RE.match(line)
        if match and match.group(2) in _DROP_EMPTY_KEYS:
            continue
        lines.append(line)
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# 模板降级
# --------------------------------------------------------------------------- #
# 关键词 → 候选 skill（按规范顺序拼成线性工作流）
_KEYWORD_SKILLS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("yolo", "预标注", "自动标注", "打标"), ("autolabel.yolo",)),
    (("vlm", "大模型", "多模态", "伪标签"), ("autolabel.vlm",)),
    (("体检", "校验", "检查", "审核", "报告"), ("label.validate", "viz.report")),
    (("训练", "train"), ("train.yolo",)),
    (("导出", "onnx", "部署"), ("export.onnx",)),
)

# 线性工作流的规范顺序（与 ARCHITECTURE 的能力链路一致）
_CANON_ORDER = (
    "dataset.scan",
    "dataset.ingest",
    "dataset.split",
    "autolabel.yolo",
    "autolabel.vlm",
    "label.validate",
    "viz.report",
    "train.yolo",
    "export.onnx",
    "eval.detect",
)

# 这些类型的"数据源"一旦确定就保持首个（后续步骤产出的是叠加图，不宜顶替原图）
_STICKY_TYPES = {"image", "image_dir", "dataset"}
# 允许按类型兜底绑定的端口类型（语义明确、不歧义）；json 等泛型端口只按名字匹配
_TYPE_FALLBACK = {"image_dir", "image_set", "label_set", "model"}

_DEFAULT_INPUTS: dict[str, PortSpec] = {
    "images": PortSpec(type="image_dir", required=True, description="原始图片目录"),
    "labels": PortSpec(type="label_set", required=False, description="已有标签目录（可选）"),
    "model": PortSpec(type="model", required=False, default="yolo11n.pt", description="模型权重"),
}


def _step_id(skill_id: str, used: set[str]) -> str:
    base = re.sub(r"[^a-z0-9_]", "_", skill_id.split(".", 1)[-1].lower()) or "step"
    if not base[0].isalpha():
        base = "s_" + base
    candidate, n = base, 2
    while candidate in used:
        candidate = f"{base}_{n}"
        n += 1
    used.add(candidate)
    return candidate


def template_plan(text: str, registry: SkillRegistry) -> WorkflowSpec | None:
    """无 LLM 时的关键词模板规划：只挑**已注册**的 skill 拼线性工作流。

    找不到任何可用组合时返回 None（由调用方决定报错还是提示用户先注册 skill）。
    """
    request = (text or "").lower()
    if not request or registry is None:
        return None

    chosen: list[str] = []
    for keywords, skill_ids in _KEYWORD_SKILLS:
        if any(kw.lower() in request for kw in keywords):
            chosen.extend(skill_ids)
    if not chosen:
        return None
    chosen = [sid for sid in _CANON_ORDER if sid in set(chosen)]
    chosen = [sid for sid in chosen if sid in registry]
    if not chosen:
        return None

    # 图片类流程优先加一步扫描（若已注册），拿到去重后的图片列表
    needs_images = False
    for skill_id in chosen:
        try:
            manifest = registry.get(skill_id).manifest()
        except VisionAgentError:  # pragma: no cover - 已过滤
            continue
        needs_images = needs_images or any(
            port.required and port.type in ("image_dir", "image_set")
            for port in manifest.inputs.values()
        )
    if needs_images and "dataset.scan" in registry and "dataset.scan" not in chosen:
        chosen.insert(0, "dataset.scan")

    # 训练需要 dataset：没有现成数据集时，先由图片+标签构建版本并划分 train/val
    if "train.yolo" in chosen:
        preps = [p for p in ("dataset.ingest", "dataset.split")
                 if p in registry and p not in chosen]
        idx = chosen.index("train.yolo")
        for prep in preps:
            chosen.insert(idx, prep)
            idx += 1

    available: dict[str, str] = {
        "image_dir": "${inputs.images}",
        "image": "${inputs.images}",
        "label_set": "${inputs.labels}",
        "model": "${inputs.model}",
    }
    # 按端口名索引的可用数据源：名字对齐比类型对齐更可靠（class_names 不会拿到 summary）
    by_name: dict[str, tuple[str, str]] = {
        "images": ("${inputs.images}", "image_dir"),
        "image": ("${inputs.images}", "image"),
        "labels": ("${inputs.labels}", "label_set"),
        "model": ("${inputs.model}", "model"),
    }
    steps: list[StepSpec] = []
    used_ids: set[str] = set()
    for skill_id in chosen:
        try:
            manifest = registry.get(skill_id).manifest()
        except VisionAgentError:
            continue
        bound: dict[str, Any] = {}
        feasible = True
        for name, port in manifest.inputs.items():
            expr: str | None = None
            named = by_name.get(name)
            if named is not None and _type_compatible(named[1], port.type):
                expr = named[0]
            if expr is None and port.type in _TYPE_FALLBACK:
                expr = available.get(port.type)
            if expr is None:
                if port.required and port.default is None:
                    feasible = False
                    break
                continue
            bound[name] = expr
        if not feasible:
            continue  # 该 skill 的必需输入在当前链路上拿不到 → 不进模板
        step_id = _step_id(skill_id, used_ids)
        # 训练/导出类步骤暴露 backend 参数，方便在无 GPU/无权重时用 mock 跑通模板
        step_params: dict[str, Any] = {}
        if skill_id in ("train.yolo", "export.onnx", "convert.model", "autolabel.yolo"):
            step_params["backend"] = "${params.backend}"
        steps.append(StepSpec(id=step_id, skill=skill_id, with_=bound, params=step_params))
        for port_name, port in manifest.outputs.items():
            expr = f"${{steps.{step_id}.outputs.{port_name}}}"
            by_name[port_name] = (expr, port.type)
            if port.type in _STICKY_TYPES and available.get(port.type):
                continue
            available[port.type] = expr

    if not steps:
        return None

    # 仅保留真正被引用的输入（避免模板强迫用户填无关输入）
    referenced = " ".join(str(v) for step in steps for v in step.with_.values())
    inputs = {
        name: port for name, port in _DEFAULT_INPUTS.items() if f"${{inputs.{name}}}" in referenced
    }

    # 输出 = 最后一步的产物（+ 任意步骤产出的 labels，便于下游复用）
    outputs: dict[str, Any] = {}
    try:
        last_manifest = registry.get(steps[-1].skill).manifest()
    except VisionAgentError:  # pragma: no cover - 前面已过滤
        last_manifest = None
    if last_manifest is not None:
        for port_name in last_manifest.outputs:
            outputs[port_name] = f"${{steps.{steps[-1].id}.outputs.{port_name}}}"
    for step in steps:
        try:
            manifest = registry.get(step.skill).manifest()
        except VisionAgentError:  # pragma: no cover
            continue
        if "labels" in manifest.outputs and "labels" not in outputs:
            outputs["labels"] = f"${{steps.{step.id}.outputs.labels}}"

    return WorkflowSpec(
        name="template-plan",
        title="模板规划（无 LLM 降级）",
        description=f"按关键词模板生成的线性工作流：{' → '.join(s.skill for s in steps)}",
        version="0.1.0",
        tags=["agent", "template"],
        inputs=inputs,
        params={"backend": "auto"},
        steps=steps,
        outputs=outputs,
    )


def default_registry() -> tuple[SkillRegistry, str]:
    """取全局注册表；某个 skill 包导入失败时退化为 core+agent 最小集合。

    `pkgutil.walk_packages` 在遍历时会 import 子包，任一子包语法错误都会让整次发现失败；
    Agent 入口不应该因为一个无关 skill 包坏了就完全不可用，因此这里兜底降级，
    并把退化原因交给调用方写进 issues / warnings（不静默）。
    """
    try:
        return get_registry(), ""
    except Exception as exc:  # 包导入错误 / 语法错误等
        note = (
            f"skill 注册表加载失败（{type(exc).__name__}: {exc}），"
            "已退化为 core+agent 最小集合"
        )
        try:
            return SkillRegistry(packages=["visionagent.skills.core", "visionagent.skills.agent"]), note
        except Exception as exc2:  # pragma: no cover - 最小集合也坏掉
            return SkillRegistry(autoload=False), note + f"；最小集合也不可用：{exc2}"


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #
def plan_workflow(
    text: str,
    *,
    registry: SkillRegistry | None = None,
    config: PlatformConfig | None = None,
    client: Any | None = None,
    provider_name: str | None = None,
    max_attempts: int = 3,
    validate: bool = True,
) -> PlanResult:
    """自然语言 → WorkflowSpec（带校验-回灌-重试与模板降级）。

    参数：
        client：任意有 `chat(prompt, system=...)` 的对象（真实 LLMClient / fake client）。
        validate：False 时只做 YAML→WorkflowSpec 解析，不跑编译器。
    返回：
        永远返回 PlanResult；无可用 LLM 且模板也不成立时 `spec=None`，issues 说明原因。
    """
    request = (text or "").strip()
    if not request:
        raise InvalidInputError("规划需求不能为空：请提供一句自然语言描述")

    reg_note = ""
    if registry is not None:
        reg = registry
    else:
        reg, reg_note = default_registry()
    max_attempts = max(1, int(max_attempts or 1))

    cfg = config
    if cfg is None:
        try:
            cfg = load_config()
        except Exception:  # 配置文件损坏也不该让规划崩掉
            cfg = None

    if client is None:
        client = _try_build_client(cfg, provider_name)
    provider = _provider_label(client)

    if not _client_usable(client):
        issues = [reg_note] if reg_note else []
        issues.append("没有可用的 LLM provider（离线 / 未配置密钥 / mock 未提供 mock_text），"
                      "改用模板规划降级")
        return _fallback(request, reg, attempts=0, provider=provider, raw=[], issues=issues,
                         validate=validate, max_attempts=max_attempts)

    catalog = catalog_for_prompt(reg)
    dsl = workflow_schema_text()
    issues: list[str] = [reg_note] if reg_note else []
    raw: list[str] = []
    feedback: list[str] | None = None
    last_yaml: str | None = None

    for attempt in range(1, max_attempts + 1):
        prompt = prompts.planner_prompt(request, catalog, dsl, feedback=feedback, previous_yaml=last_yaml)
        try:
            response_text = _chat_text(client, prompt, prompts.PLANNER_SYSTEM)
        except VisionAgentError as exc:
            issues.append(f"第 {attempt} 轮 LLM 调用失败：{exc}")
            break
        except Exception as exc:  # fake client / 网络库的任意异常
            issues.append(f"第 {attempt} 轮 LLM 调用异常：{type(exc).__name__}: {exc}")
            break

        raw.append(_truncate(response_text))
        yaml_text = _extract_yaml(response_text)
        round_issues: list[str] = []
        spec: WorkflowSpec | None = None

        if not yaml_text:
            round_issues.append("模型没有返回任何 YAML 内容")
        else:
            try:
                data = yaml.safe_load(yaml_text)
            except yaml.YAMLError as exc:
                data = None
                round_issues.append(f"YAML 解析失败：{' '.join(str(exc).split())[:300]}")
            if data is not None:
                if not isinstance(data, dict):
                    round_issues.append("YAML 顶层必须是 mapping（apiVersion/name/steps…）")
                else:
                    try:
                        spec = parse_workflow(data)
                    except WorkflowValidationError as exc:
                        spec = None
                        round_issues.extend(_issue_lines(exc, "定义"))
                    except Exception as exc:
                        spec = None
                        round_issues.append(f"工作流定义异常：{type(exc).__name__}: {exc}")
                    if spec is not None:
                        compile_issues = _validate_spec(spec, reg, validate)
                        if compile_issues:
                            spec = None
                            round_issues.extend(compile_issues)

        if spec is not None and not round_issues:
            result = PlanResult(
                spec=spec,
                yaml_text=render_spec_yaml(spec),
                issues=[reg_note] if reg_note else [],
                attempts=attempt,
                provider=provider,
                raw=raw,
                used_fallback=False,
            )
            spec.meta["planner"] = _planner_meta(result, max_attempts)
            return result

        if not round_issues:
            round_issues.append("模型输出未通过校验")
        issues.extend(f"第 {attempt} 轮：{item}" for item in round_issues)
        feedback = round_issues  # 错误回灌，下一轮定向修复
        last_yaml = yaml_text or response_text[:2000]

    return _fallback(request, reg, attempts=len(raw), provider=provider, raw=raw, issues=issues,
                     validate=validate, max_attempts=max_attempts)


def _fallback(
    request: str,
    registry: SkillRegistry,
    *,
    attempts: int,
    provider: str,
    raw: list[str],
    issues: list[str],
    validate: bool,
    max_attempts: int,
) -> PlanResult:
    """LLM 路径失败后的统一降级出口。"""
    spec: WorkflowSpec | None = None
    try:
        spec = template_plan(request, registry)
    except Exception as exc:  # 模板本身也不该把调用方拖崩
        issues.append(f"模板规划异常：{type(exc).__name__}: {exc}")
        spec = None

    if spec is not None:
        compile_issues = _validate_spec(spec, registry, validate)
        if compile_issues:
            issues.extend(compile_issues)
            spec = None

    if spec is None:
        issues.append(
            "模板规划也没有匹配到可用的 skill 组合：请先注册所需 skill"
            "（如 autolabel.yolo / train.yolo），或配置一个真实 LLM provider 后重试"
        )
        return PlanResult(spec=None, yaml_text="", issues=issues, attempts=attempts,
                          provider=provider or "template", raw=raw, used_fallback=True)

    result = PlanResult(
        spec=spec,
        yaml_text=render_spec_yaml(spec),
        issues=issues + ["已降级为模板规划：流程较简单，建议人工确认端口绑定与参数"],
        attempts=attempts,
        provider=provider or "template",
        raw=raw,
        used_fallback=True,
    )
    spec.meta["planner"] = _planner_meta(result, max_attempts)
    return result


def save_plan(result: PlanResult, path: str | Path) -> Path:
    """把规划结果写成 YAML 文件，注释头写明生成来源与降级情况。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    header = [
        f"# {PRODUCT_NAME} 工作流草案（由 agent.planner 生成，执行前请人工确认）",
        f"# provider: {result.provider or 'unknown'} · attempts: {result.attempts} "
        f"· used_fallback: {str(result.used_fallback).lower()}",
    ]
    if result.issues:
        header.append(f"# issues: 共 {len(result.issues)} 条，首条：{_truncate(result.issues[0], 160)}")
    body = result.yaml_text or (render_spec_yaml(result.spec) if result.spec is not None else "")
    if not body:
        body = "# （规划失败：没有生成任何工作流；详见 issues）\n"
    target.write_text("\n".join(header) + "\n" + body.rstrip() + "\n", encoding="utf-8")
    return target
