"""运行失败解释：读 run.json / events.jsonl / steps/*/state.json，给出人话诊断。

无 LLM 时按 `error_kind` 规则映射（离线可用、确定性）；有 LLM 时让它把同样的事实
总结得更通顺，但**事实来源不变**，且 LLM 失败自动退回规则结论（绝不因诊断而崩）。

输出结构（dict）：
    {summary, root_cause, evidence[], suggestions[3], failed_steps[], provider_used}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import prompts
from .llm import extract_json

_MAX_EVIDENCE = 10
_MAX_ERROR_CHARS = 400

# error_kind → (中文标签, 根因说明, 3 条修复建议)
_RULES: dict[str, dict[str, Any]] = {
    "invalid_input": {
        "label": "输入不合法",
        "cause": "输入路径/文件名/格式或参数不符合 Skill 契约（缺少文件、扩展名不对、参数类型错）",
        "suggestions": [
            "按报错里给出的路径逐个确认真实存在，并注意相对路径是相对运行目录还是工作区根目录。",
            "检查输入类型：image_dir 要目录、label_set 要 YOLO/COCO 标签目录、model 要权重文件。",
            "用 `va skills show <skill>` 核对必填输入与参数 schema，必要时先跑一个最小样例验证。",
        ],
    },
    "missing_dependency": {
        "label": "缺少依赖",
        "cause": "当前 Python 环境缺少该 Skill 需要的可选依赖（ultralytics / onnxruntime / torch 等）",
        "suggestions": [
            "在同一个 venv 里安装缺失依赖：`pip install visionagent[<extra>]`（或直接 pip install <package>）。",
            "确认运行时使用的是项目配置的虚拟环境（.venv）中的 Python，而不是系统 Python。",
            "装完后跑 `va doctor` 复查依赖快照，再 resume 该运行。",
        ],
    },
    "external_service": {
        "label": "外部服务失败",
        "cause": "LLM/HTTP 服务不可用：密钥缺失或过期、网络不通、限流（429）、服务端 5xx",
        "suggestions": [
            "检查 provider 的 api_key_env 对应环境变量是否已设置、是否还有额度。",
            "确认 base_url 可达（代理/内网网关），失败时先手动 curl 一次 /models 验证。",
            "遇到 429/5xx 时降低并发、加大 retry.delay_s 与 max_attempts 后重试。",
        ],
    },
    "timeout": {
        "label": "执行超时",
        "cause": "单步执行时间超过 timeout_s（批量太大、模型太大、磁盘/网络慢）",
        "suggestions": [
            "增大该步骤的 timeout_s（或 Skill 默认超时），训练类步骤建议 ≥3600s。",
            "减小批量/并发：拆成多个 foreach 子任务，或把 batch/concurrency 调低。",
            "先用小样本（--limit / 子目录）跑通，再放大到全量。",
        ],
    },
    "bad_class": {
        "label": "类别表不一致",
        "cause": "标签里的 class_id 与类别表（classes.txt / data.yaml）不匹配，或类别顺序被改动",
        "suggestions": [
            "对齐类别表：确认 classes.txt / data.yaml 的 names 顺序与标签 id 一一对应。",
            "检查多源合并时是否按类别名（而不是 id）合并，避免 id 错位。",
            "用 label.statistics / label.validate 输出类别分布，找出越界的 class_id 后修正。",
        ],
    },
    "expression": {
        "label": "表达式求值失败",
        "cause": "工作流 ${} 表达式里的字段名写错，或引用了尚未产出输出的步骤",
        "suggestions": [
            "核对表达式路径：只能用 inputs.* / params.* / steps.<id>.outputs.<port> / run.* / env.*。",
            "确认被引用的步骤 id 拼写与 outputs 端口名和 Skill manifest 完全一致。",
            "检查上游步骤是否被 when 跳过或失败（跳过后其 outputs 不存在）。",
        ],
    },
    "workflow_invalid": {
        "label": "工作流校验失败",
        "cause": "DAG 静态校验未通过：未知 skill、端口未绑定、类型不兼容或存在环",
        "suggestions": [
            "跑 `va workflows validate <file>` 看完整问题清单，逐条修 skill id / 端口名。",
            "确认必需输入在 with 中显式绑定（foreach 步骤也要绑定）。",
            "检查是否存在循环引用（步骤互相引用对方 outputs）。",
        ],
    },
    "artifact": {
        "label": "产物登记失败",
        "cause": "Skill 把产物写到了运行目录之外，或产物文件不存在",
        "suggestions": [
            "把产物写到 ctx.out_dir() / ctx.step_dir() 下，再由 ctx.save_artifact 登记。",
            "检查磁盘空间与目录权限，确认文件确实已落盘再登记。",
            "避免使用绝对路径或 `..` 穿越到工作区之外。",
        ],
    },
    "cancelled": {
        "label": "运行被取消",
        "cause": "用户取消 / 进程中断 / 上游取消传播",
        "suggestions": [
            "若为误操作，用 `va run <flow> --resume <run_id>` 从断点继续。",
            "长时间任务建议放到后台执行，避免终端中断导致取消。",
            "检查是否触发了 timeout 或系统资源限制导致的被动取消。",
        ],
    },
    "internal": {
        "label": "内部错误",
        "cause": "Skill 或引擎内部异常（代码缺陷、未捕获异常）",
        "suggestions": [
            "查看该步骤的 state.json 与 run.log，定位异常栈的第一现场。",
            "用相同输入单独执行该 Skill（直接调用）复现并最小化。",
            "把复现步骤与完整报错反馈给平台维护者。",
        ],
    },
}


def _short(text: Any, limit: int) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _load_events(path: Path, max_events: int = 200) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    events.append(item)
    except OSError:
        return []
    return events[-max_events:]


def _load_steps(run_dir: Path) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    steps_dir = run_dir / "steps"
    if not steps_dir.is_dir():
        return steps
    for child in sorted(steps_dir.iterdir()):
        if not child.is_dir():
            continue
        state = _load_json(child / "state.json")
        if state:
            steps.append(state)
    return steps


def _guess_kind(step: dict[str, Any]) -> str:
    """state.json 没写 error_kind 时，从报错文本里猜一个（尽量保守）。"""
    kind = str(step.get("error_kind") or "")
    if kind:
        return kind
    text = str(step.get("error") or "").lower()
    table = [
        ("missing_dependency", ("缺少依赖", "modulenotfound", "no module named", "请安装")),
        ("timeout", ("timeout", "超时", "timed out")),
        ("external_service", ("401", "403", "429", "500", "502", "503", "connection", "network",
                              "api_key", "apikey", "限流", "连接")),
        ("expression", ("expression", "表达式", "${")),
        ("bad_class", ("class_id", "类别表", "class map")),
        ("artifact", ("artifact", "产物")),
        ("workflow_invalid", ("未注册", "workflow", "校验", "unknown skill")),
        ("invalid_input", ("不存在", "not found", "invalid", "缺少必需输入", "路径")),
    ]
    for name, keywords in table:
        if any(kw in text for kw in keywords):
            return name
    return "internal"


def _rule_for(kind: str) -> dict[str, Any]:
    return _RULES.get(kind) or _RULES["internal"]


def _failed_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for step in steps:
        status = str(step.get("status") or "")
        if status not in ("failed", "blocked", "cancelled"):
            continue
        out.append({
            "id": step.get("id") or "?",
            "skill": step.get("skill") or "",
            "status": status,
            "error_kind": _guess_kind(step),
            "error": _short(step.get("error"), _MAX_ERROR_CHARS),
            "attempts": int(step.get("attempts") or 0),
            "duration_s": step.get("duration_s"),
            "message": _short(step.get("message"), 200),
        })
    out.sort(key=lambda s: (s["status"] != "failed", s["id"]))
    return out


def _evidence(
    run_dir: Path,
    record: dict[str, Any],
    failed: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> list[dict[str, str]]:
    evidence: list[dict[str, str]] = []
    if record:
        evidence.append({
            "source": "run.json",
            "text": f"status={record.get('status')} workflow={record.get('workflow')} "
                    f"duration_s={record.get('duration_s')}"
                    + (f" error={_short(record.get('error'), 200)}" if record.get("error") else ""),
        })
    for step in failed[:_MAX_EVIDENCE]:
        evidence.append({
            "source": f"steps/{step['id']}/state.json",
            "text": f"[{step['status']}/{step['error_kind']}] {step['error'] or step['message'] or '（无错误文本）'}",
        })
    for event in events:
        etype = str(event.get("type") or "")
        error = event.get("error")
        is_bad = event.get("status") == "failed" or bool(error) or event.get("level") == "error"
        if not is_bad:
            continue
        snippet = error or event.get("message") or event.get("reason") or ""
        if not snippet:
            continue
        evidence.append({
            "source": f"events.jsonl:{etype}",
            "text": _short(snippet, 240),
        })
        if len(evidence) >= _MAX_EVIDENCE + 4:
            break
    return evidence[:_MAX_EVIDENCE + 4]


def _llm_enhance(
    client: Any,
    facts: dict[str, Any],
    *,
    fallback_cause: str,
    fallback_suggestions: list[str],
) -> tuple[dict[str, Any] | None, str]:
    """让 LLM 把事实总结得更自然；任何失败都返回 (None, 原因)。"""
    if client is None or not bool(getattr(client, "available", True)):
        return None, ""
    fn = getattr(client, "chat", None)
    if fn is None:
        return None, "client 不支持 chat()"
    try:
        import inspect

        sig = inspect.signature(fn)
        accepts_system = "system" in sig.parameters or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        resp = fn(prompts.explain_prompt(facts), system=prompts.EXPLAIN_SYSTEM) if accepts_system \
            else fn(prompts.explain_prompt(facts))
        text = resp if isinstance(resp, str) else str(getattr(resp, "text", "") or "")
        data = extract_json(text)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {_short(exc, 160)}"
    if not isinstance(data, dict):
        return None, "模型返回不是 JSON 对象"
    summary = str(data.get("summary") or "").strip()
    root_cause = str(data.get("root_cause") or "").strip()
    raw_suggestions = data.get("suggestions") or []
    suggestions = [str(s).strip() for s in raw_suggestions if str(s).strip()][:6]
    if not summary and not root_cause:
        return None, "模型返回缺少 summary/root_cause"
    return {
        "summary": summary or "运行失败",
        "root_cause": root_cause or fallback_cause,
        "suggestions": suggestions or fallback_suggestions,
    }, ""


def explain_run(
    run_dir: str | Path,
    *,
    client: Any = None,
    max_events: int = 200,
) -> dict[str, Any]:
    """解释一次运行为什么失败（离线规则优先，LLM 可选增强）。"""
    root = Path(run_dir)
    record = _load_json(root / "run.json")
    events = _load_events(root / "events.jsonl", max_events=max(1, int(max_events or 200)))
    steps = _load_steps(root)
    if not steps and isinstance(record.get("steps"), list):
        steps = [s for s in record["steps"] if isinstance(s, dict)]

    failed = _failed_steps(steps)
    evidence = _evidence(root, record, failed, events)
    provider_used = ""

    # 目录都读不到：给出可执行的提示，而不是抛异常
    if not record and not steps and not events:
        return {
            "summary": f"没有找到可诊断的运行记录：{root}",
            "root_cause": "运行目录不存在或缺少 run.json/events.jsonl/steps/*/state.json",
            "evidence": [{"source": str(root), "text": "目录为空或不是一次运行的产物目录"}],
            "suggestions": [
                "确认传入的是 runs/<run_id> 目录（不是 runs 根目录或工作流文件路径）。",
                "若运行刚启动，等 run.json 落盘后再诊断（或查看 run.log）。",
                "跨机器拷贝运行时，确保 steps/ 与 events.jsonl 一并拷走。",
            ],
            "failed_steps": [],
            "provider_used": "",
        }

    if not failed:
        status = record.get("status") or "unknown"
        return {
            "summary": f"本次运行没有失败步骤（状态 {status}）",
            "root_cause": "无失败：所有执行的步骤状态均为 succeeded/cached/skipped",
            "evidence": evidence,
            "suggestions": [
                "如需检查数据质量，改用 agent.review 审阅标签结果。",
                "关注 warnings（端口类型不兼容、缺少声明的输出等）以提前发现隐患。",
                "要对比多轮运行，可对 outputs.json 的产物 sha256 做 diff。",
            ],
            "failed_steps": [],
            "provider_used": "",
        }

    primary = failed[0]
    kind = primary["error_kind"]
    rule = _rule_for(kind)
    root_cause = f"{rule['label']}（{kind}）：{rule['cause']}"
    if primary.get("error"):
        root_cause += f"；关键报错：{_short(primary['error'], 160)}"
    summary = (
        f"步骤 `{primary['id']}`（{primary['skill'] or '未知 skill'}）{primary['status']}，"
        f"判定为{rule['label']}"
        + (f"，共 {len(failed)} 个失败/阻塞步骤" if len(failed) > 1 else "")
    )
    suggestions = list(rule["suggestions"])
    facts = {
        "run": {k: record.get(k) for k in ("run_id", "workflow", "status", "duration_s", "error")},
        "failed_steps": failed[:5],
        "evidence": evidence[:_MAX_EVIDENCE],
    }

    if client is not None:
        enhanced, reason = _llm_enhance(client, facts, fallback_cause=root_cause,
                                       fallback_suggestions=suggestions)
        if enhanced:
            summary = enhanced["summary"] or summary
            root_cause = enhanced["root_cause"] or root_cause
            suggestions = enhanced["suggestions"]
            cfg = getattr(client, "cfg", None)
            provider_used = str(getattr(cfg, "name", "") or getattr(cfg, "kind", "") or "llm")
        elif reason:
            evidence.append({"source": "agent.explain", "text": f"LLM 解释失败，已回退规则结论：{reason}"})

    while len(suggestions) < 3:
        suggestions.append("收集该步骤的 state.json 与 run.log，按报错首行定位最小复现路径。")
    return {
        "summary": summary,
        "root_cause": root_cause,
        "evidence": evidence,
        "suggestions": suggestions[:5],
        "failed_steps": failed,
        "provider_used": provider_used,
    }


def render_report(run_dir: str | Path, explanation: dict[str, Any]) -> str:
    """把诊断结果渲染成 Markdown 报告（供 agent.explain 落盘）。"""
    root = Path(run_dir)
    lines = [
        f"# 运行诊断报告：{root.name}",
        "",
        f"- 运行目录：`{root}`",
        f"- 结论：{explanation.get('summary', '')}",
        f"- 根因：{explanation.get('root_cause', '')}",
    ]
    provider = explanation.get("provider_used") or ""
    lines.append(f"- 诊断来源：{'LLM 增强' if provider else '规则引擎（离线）'}"
                 + (f"（{provider}）" if provider else ""))
    lines += ["", "## 失败步骤", ""]
    failed = explanation.get("failed_steps") or []
    if failed:
        lines.append("| 步骤 | skill | 状态 | error_kind | 错误摘要 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for step in failed:
            err = str(step.get("error") or step.get("message") or "").replace("|", "/")
            lines.append(
                f"| {step.get('id')} | {step.get('skill') or '-'} | {step.get('status')} | "
                f"{step.get('error_kind')} | {err[:160]} |"
            )
    else:
        lines.append("（无失败步骤）")

    lines += ["", "## 证据", ""]
    for item in explanation.get("evidence") or []:
        lines.append(f"- `{item.get('source')}`：{item.get('text')}")

    lines += ["", "## 建议", ""]
    for idx, item in enumerate(explanation.get("suggestions") or [], start=1):
        lines.append(f"{idx}. {item}")
    lines.append("")
    return "\n".join(lines)
