"""log.report —— 运行日志总结（markdown / html），数据缺失时降级为最小报告。

只读 run 目录（run.json / events.jsonl / steps/*/state.json / artifacts.jsonl），
不修改运行状态；报告写入 ``ctx.out_dir()`` 并登记为 file 产物。
"""

from __future__ import annotations

from ...brand import PRODUCT_NAME

import json
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ...kernel.artifacts import human_size
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill

KEY_EVENT_TYPES = {
    "run.started",
    "run.finished",
    "run.failed",
    "step.started",
    "step.finished",
    "step.failed",
    "step.cached",
    "step.retry",
    "step.blocked",
}

_STATUS = {
    "succeeded": ("✅", "成功"),
    "failed": ("❌", "失败"),
    "cancelled": ("⛔", "已取消"),
    "partial": ("⚠️", "部分成功"),
    "running": ("⏳", "进行中"),
    "pending": ("⏳", "等待中"),
    "cached": ("↺", "复用缓存"),
    "skipped": ("·", "跳过"),
    "blocked": ("⊘", "阻塞"),
    "unknown": ("❔", "未知"),
}

_CSS = """
:root{--bg:#f4f5f7;--card:#fff;--ink:#16181d;--muted:#6b7280;--line:#e4e6eb;--accent:#2563eb}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);line-height:1.62;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei","PingFang SC",sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:0 24px}
header.hero{background:linear-gradient(135deg,#0f172a,#1e3a8a);color:#fff;padding:32px 0 26px;margin-bottom:24px}
header.hero h1{margin:0 0 6px;font-size:26px}
header.hero p{margin:0;opacity:.88;font-size:13.5px}
section{margin-bottom:24px}
h2{font-size:18px;margin:0 0 10px;padding-bottom:8px;border-bottom:1px solid var(--line)}
h2 .count{font-size:12.5px;color:var(--muted);font-weight:400;margin-left:8px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th,td{text-align:left;padding:9px 13px;border-bottom:1px solid var(--line);vertical-align:top}
th{background:#fafbfc;font-weight:600;font-size:12.5px;color:#374151}
tr:last-child td{border-bottom:none}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
code{background:#f1f3f6;padding:1px 5px;border-radius:4px;font-size:12.5px}
.notice{background:#fffbeb;border:1px solid #fde68a;color:#92400e;border-radius:8px;
  padding:10px 14px;font-size:13px;margin-bottom:20px}
ul.plain{margin:0;padding-left:22px;font-size:13.5px}
ul.plain li{margin:3px 0;word-break:break-all}
footer{color:var(--muted);font-size:12px;text-align:center;padding:18px 0 36px}
"""


# --------------------------------------------------------------------------- #
# 读取
# --------------------------------------------------------------------------- #
def _read_json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def _read_events(path: Path, max_lines: int = 50000) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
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
    return events


def _locate_run_dir(ctx, run_id: str) -> Path:
    """定位 run 目录；拒绝路径穿越，找不到时交给上层降级。"""
    if not run_id or run_id == ctx.run_id:
        return Path(ctx.run_dir)
    raw = str(run_id).strip()
    if ".." in raw.replace("\\", "/").split("/") or raw.startswith(("/", "\\")) or ":" in raw:
        raise InvalidInputError(f"非法 run_id：{run_id!r}")
    base = Path(ctx.config.runs_dir or Path(ctx.run_dir).parent)
    return base / raw


def _status(status: str) -> tuple[str, str]:
    return _STATUS.get(status or "unknown", _STATUS["unknown"])


def _fmt_ts(value: Any) -> str:
    if not value:
        return "—"
    text = str(value)
    return text.replace("T", " ").replace("+00:00", " UTC")[:23] if "T" in text else text[:23]


def _fmt_duration(value: Any) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "—"


def _event_note(event: dict[str, Any], step_times: dict[str, float] | None = None) -> str:
    kind = str(event.get("type") or "")
    if kind == "run.finished":
        note = f"状态 {event.get('status', '?')} · {_fmt_duration(event.get('duration_s'))}s"
        if event.get("error"):
            note += f" · {event['error']}"
        return note
    if kind == "step.finished":
        # 引擎在 step.finished 事件里写入的是执行前的 duration_s（0），
        # 以 state.json 里的最终耗时为优先，避免报告显示 0.00s。
        duration = None
        if step_times:
            duration = step_times.get(str(event.get("step_id")))
        if duration is None:
            duration = event.get("duration_s")
        note = f"{event.get('status', '?')} · {_fmt_duration(duration)}s"
        if event.get("error"):
            note += f" · {event['error']}"
        elif event.get("message"):
            note += f" · {event['message']}"
        return note
    if kind == "step.failed":
        return str(event.get("error") or "失败")
    if kind == "step.retry":
        return f"第 {event.get('attempt', '?')}/{event.get('max_attempts', '?')} 次重试"
    if kind == "step.blocked":
        return str(event.get("reason") or "")
    if kind == "step.cached":
        return f"input_hash={event.get('input_hash', '')}"
    if kind == "run.started":
        return str(event.get("workflow") or "")
    return ""


def _collect(run_dir: Path, *, include_events: bool, max_events: int) -> dict[str, Any]:
    missing: list[str] = []
    run: dict[str, Any] = {}
    run_file = run_dir / "run.json"
    if run_file.is_file():
        data = _read_json_file(run_file)
        if isinstance(data, dict):
            run = data
        else:
            missing.append("run.json（解析失败）")
    else:
        missing.append("run.json")

    steps: list[dict[str, Any]] = []
    raw_steps = run.get("steps")
    if isinstance(raw_steps, list):
        steps = [s for s in raw_steps if isinstance(s, dict)]
    seen = {str(s.get("id")) for s in steps}
    steps_dir = run_dir / "steps"
    if steps_dir.is_dir():
        for entry in sorted(steps_dir.iterdir()):
            state = entry / "state.json"
            if not state.is_file():
                continue
            data = _read_json_file(state)
            if isinstance(data, dict) and str(data.get("id")) not in seen:
                steps.append(data)
                seen.add(str(data.get("id")))
    if not steps:
        missing.append("steps/*/state.json")

    events: list[dict[str, Any]] = []
    if include_events:
        events_file = run_dir / "events.jsonl"
        if events_file.is_file():
            events = _read_events(events_file)
        else:
            missing.append("events.jsonl")

    artifacts: list[dict[str, Any]] = []
    seen_art: set[tuple[str, str]] = set()
    for s in steps:
        for a in s.get("artifacts") or []:
            if not isinstance(a, dict):
                continue
            key = (str(a.get("kind") or ""), str(a.get("path") or ""))
            if key in seen_art:
                continue
            seen_art.add(key)
            artifacts.append({
                "kind": str(a.get("kind") or ""),
                "path": str(a.get("path") or ""),
                "size": int(a.get("size") or 0),
                "step": str(s.get("id") or ""),
            })
    if not artifacts:
        index_file = run_dir / "artifacts.jsonl"
        if index_file.is_file():
            for line in _read_events(index_file):
                key = (str(line.get("kind") or ""), str(line.get("path") or ""))
                if key in seen_art:
                    continue
                seen_art.add(key)
                artifacts.append({
                    "kind": key[0],
                    "path": key[1],
                    "size": int(line.get("size") or 0),
                    "step": str(line.get("step_id") or ""),
                })

    key_events = [e for e in events if str(e.get("type") or "") in KEY_EVENT_TYPES]
    shown = key_events[-max_events:] if max_events else key_events

    warnings: list[str] = []
    for w in run.get("warnings") or []:
        warnings.append(str(w))
    for s in steps:
        for w in s.get("warnings") or []:
            warnings.append(f"{s.get('id')}: {w}")
    for e in events:
        if str(e.get("type")) == "log" and str(e.get("level")).lower() in ("warning", "error"):
            warnings.append(f"[{e.get('step_id') or '-'}] {e.get('message')}")
    deduped: list[str] = []
    for w in warnings:
        if w and w not in deduped:
            deduped.append(w)

    status = str(run.get("status") or "")
    if not status:
        statuses = [str(s.get("status") or "") for s in steps]
        if any(x in ("failed", "blocked") for x in statuses):
            status = "failed"
        elif statuses and all(x in ("succeeded", "cached") for x in statuses):
            status = "succeeded"
        else:
            status = "unknown"

    duration = run.get("duration_s")
    if duration is None:
        try:
            duration = sum(float(s.get("duration_s") or 0) for s in steps)
        except (TypeError, ValueError):
            duration = None

    env = run.get("env") if isinstance(run.get("env"), dict) else {}
    step_times: dict[str, float] = {}
    for step in steps:
        try:
            step_times[str(step.get("id"))] = float(step.get("duration_s") or 0.0)
        except (TypeError, ValueError):
            continue

    return {
        "target_id": str(run.get("run_id") or ""),
        "run_dir": str(run_dir),
        "workflow": str(run.get("workflow") or "—"),
        "workflow_version": str(run.get("workflow_version") or ""),
        "status": status,
        "started_at": run.get("started_at"),
        "finished_at": run.get("finished_at"),
        "duration_s": duration,
        "error": run.get("error"),
        "steps": steps,
        "events": shown,
        "events_total": len(key_events),
        "events_skipped": max(0, len(key_events) - len(shown)),
        "include_events": include_events,
        "artifacts": artifacts,
        "warnings": deduped[:200],
        "warnings_total": len(deduped),
        "env": env,
        "step_durations": step_times,
        "missing": missing,
        "generated_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
    }


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #
def _md_cell(value: Any, limit: int = 180) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()
    return text[:limit] + ("…" if len(text) > limit else "")


def _render_markdown(model: dict[str, Any]) -> str:
    icon, status_text = _status(model["status"])
    lines = [
        f"# 运行报告：{model['target_id'] or '（未知运行）'}",
        "",
        f"- 工作流：`{model['workflow']}`"
        + (f" v{model['workflow_version']}" if model["workflow_version"] else ""),
        f"- 状态：{icon} {status_text}",
        f"- 开始：{_fmt_ts(model['started_at'])}  ·  结束：{_fmt_ts(model['finished_at'])}",
        f"- 耗时：{_fmt_duration(model['duration_s'])}s",
        f"- 步骤：{len(model['steps'])}  ·  产物：{len(model['artifacts'])}  ·  "
        f"警告：{model['warnings_total']}",
        f"- 生成时间：{model['generated_at']}",
        f"- 运行目录：`{model['run_dir']}`",
        "",
    ]
    if model["missing"]:
        lines += [
            f"> ⚠️ 数据缺失：{', '.join(model['missing'])}；本报告已降级为最小版本。",
            "",
        ]
    if model["error"]:
        lines += [f"> ❌ 运行错误：{_md_cell(model['error'], 400)}", ""]

    lines += [
        "## 1. 概览",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 运行 ID | {_md_cell(model['target_id'])} |",
        f"| 工作流 | {_md_cell(model['workflow'])} |",
        f"| 状态 | {icon} {status_text} |",
        f"| 耗时(s) | {_fmt_duration(model['duration_s'])} |",
        f"| 步骤数 | {len(model['steps'])} |",
        f"| 产物数 | {len(model['artifacts'])} |",
        f"| 警告/错误 | {model['warnings_total']} |",
        "",
        "## 2. 步骤",
        "",
    ]
    if model["steps"]:
        lines += [
            "| # | 步骤 | Skill | 状态 | 耗时(s) | 尝试 | 说明 |",
            "|---|---|---|---|---|---|---|",
        ]
        for i, step in enumerate(model["steps"], 1):
            s_icon, s_text = _status(str(step.get("status") or "unknown"))
            note = step.get("error") or step.get("message") or step.get("skip_reason") or ""
            lines.append(
                f"| {i} | {_md_cell(step.get('id'), 40)} | {_md_cell(step.get('skill'), 40)} | "
                f"{s_icon} {s_text} | {_fmt_duration(step.get('duration_s'))} | "
                f"{step.get('attempts', '—')} | {_md_cell(note, 160)} |"
            )
        failed = [s for s in model["steps"] if str(s.get("status")) == "failed"]
        if failed:
            lines += ["", "### 失败详情", ""]
            for s in failed:
                lines += [f"- **{_md_cell(s.get('id'), 60)}**：{_md_cell(s.get('error'), 400)}"]
    else:
        lines.append("（没有步骤记录）")
    lines += ["", f"## 3. 关键事件（最近 {len(model['events'])} 条）", ""]
    if not model["include_events"]:
        lines.append("（已关闭事件读取：include_events=false）")
    elif model["events"]:
        lines += ["| 时间 | 事件 | 步骤 | 摘要 |", "|---|---|---|---|"]
        for e in model["events"]:
            lines.append(
                f"| {_fmt_ts(e.get('ts'))} | {_md_cell(e.get('type'), 40)} | "
                f"{_md_cell(e.get('step_id'), 40)} | {_md_cell(_event_note(e, model['step_durations']), 200)} |"
            )
        if model["events_skipped"]:
            lines += ["", f"（另有 {model['events_skipped']} 条较早事件未显示）"]
    else:
        lines.append("（没有事件记录）")

    lines += ["", "## 4. 产物", ""]
    if model["artifacts"]:
        lines += ["| Kind | Path | 大小 | 步骤 |", "|---|---|---|---|"]
        for a in model["artifacts"]:
            lines.append(
                f"| {_md_cell(a['kind'], 30)} | `{_md_cell(a['path'], 200)}` | "
                f"{human_size(a['size'])} | {_md_cell(a['step'], 40)} |"
            )
    else:
        lines.append("（没有登记产物）")

    lines += ["", "## 5. 警告与错误", ""]
    if model["warnings"]:
        lines += [f"- {_md_cell(w, 300)}" for w in model["warnings"]]
    else:
        lines.append("（没有警告）")

    lines += ["", "## 6. 环境", ""]
    if model["env"]:
        for key in ("python", "platform", "machine", "cuda", "git_commit", "torch", "ultralytics"):
            if key in model["env"]:
                lines.append(f"- {key}: {_md_cell(model['env'][key])}")
    else:
        lines.append("（没有环境快照）")
    lines += ["", "---", "", f"本报告由{PRODUCT_NAME} `log.report` 自动生成。", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def _e(value: Any) -> str:
    return escape("" if value is None else str(value), quote=True)


def _render_html(model: dict[str, Any]) -> str:
    icon, status_text = _status(model["status"])
    step_rows = []
    for i, step in enumerate(model["steps"], 1):
        s_icon, s_text = _status(str(step.get("status") or "unknown"))
        note = step.get("error") or step.get("message") or step.get("skip_reason") or ""
        step_rows.append(
            "<tr>"
            f'<td class="num">{i}</td>'
            f"<td><code>{_e(step.get('id'))}</code></td>"
            f"<td>{_e(step.get('skill'))}</td>"
            f"<td>{s_icon} {_e(s_text)}</td>"
            f'<td class="num">{_fmt_duration(step.get("duration_s"))}</td>'
            f'<td class="num">{_e(step.get("attempts", "—"))}</td>'
            f"<td>{_e(note)[:400]}</td>"
            "</tr>"
        )
    failure_items = [
        f"<li><strong>{_e(s.get('id'))}</strong>：{_e(s.get('error'))}</li>"
        for s in model["steps"] if str(s.get("status")) == "failed"
    ]
    failure_html = (
        f'<section><h2>失败详情</h2><div class="panel" style="padding:10px 14px">'
        f'<ul class="plain">{"".join(failure_items)}</ul></div></section>'
        if failure_items else ""
    )

    event_rows = []
    for e in model["events"]:
        event_rows.append(
            "<tr>"
            f'<td class="num">{_e(_fmt_ts(e.get("ts")))}</td>'
            f"<td><code>{_e(e.get('type'))}</code></td>"
            f"<td>{_e(e.get('step_id'))}</td>"
            f"<td>{_e(_event_note(e, model['step_durations']))[:300]}</td>"
            "</tr>"
        )
    if not model["include_events"]:
        events_body = '<p style="padding:10px 14px;color:#6b7280">已关闭事件读取（include_events=false）</p>'
    elif not event_rows:
        events_body = '<p style="padding:10px 14px;color:#6b7280">没有事件记录</p>'
    else:
        events_body = (
            '<div class="panel"><table><thead><tr>'
            "<th>时间</th><th>事件</th><th>步骤</th><th>摘要</th>"
            "</tr></thead><tbody>" + "".join(event_rows) + "</tbody></table></div>"
        )
    if model["events_skipped"]:
        events_body += (
            f'<p style="color:#6b7280;font-size:13px">另有 {model["events_skipped"]} 条较早事件未显示</p>'
        )

    artifact_rows = []
    for a in model["artifacts"]:
        artifact_rows.append(
            "<tr>"
            f"<td>{_e(a['kind'])}</td>"
            f"<td><code>{_e(a['path'])}</code></td>"
            f'<td class="num">{_e(human_size(a["size"]))}</td>'
            f"<td>{_e(a['step'])}</td>"
            "</tr>"
        )
    artifacts_body = (
        '<div class="panel"><table><thead><tr>'
        "<th>Kind</th><th>Path</th><th>大小</th><th>步骤</th>"
        "</tr></thead><tbody>" + "".join(artifact_rows) + "</tbody></table></div>"
        if artifact_rows else '<div class="panel"><p style="padding:10px 14px;color:#6b7280">没有登记产物</p></div>'
    )

    warning_items = "".join(f"<li>{_e(w)}</li>" for w in model["warnings"])
    warnings_body = (
        f'<div class="panel" style="padding:10px 14px"><ul class="plain">{warning_items}</ul></div>'
        if warning_items else '<div class="panel"><p style="padding:10px 14px;color:#6b7280">没有警告</p></div>'
    )

    env_rows = []
    for key in ("python", "platform", "machine", "cuda", "git_commit", "torch", "ultralytics"):
        if key in model["env"]:
            env_rows.append(f"<tr><td>{_e(key)}</td><td>{_e(model['env'][key])}</td></tr>")
    env_body = (
        '<div class="panel"><table><tbody>' + "".join(env_rows) + "</tbody></table></div>"
        if env_rows else '<div class="panel"><p style="padding:10px 14px;color:#6b7280">没有环境快照</p></div>'
    )

    notice = ""
    if model["missing"]:
        notice = (
            f'<div class="notice">⚠️ 数据缺失：{_e(", ".join(model["missing"]))}；'
            "本报告已降级为最小版本。</div>"
        )
    error_notice = (
        f'<div class="notice">❌ 运行错误：{_e(model["error"])}</div>' if model["error"] else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>运行报告 · {_e(model['target_id'] or '未知运行')}</title>
<style>{_CSS}</style>
</head>
<body>
<header class="hero"><div class="wrap">
<h1>运行报告 · {_e(model['target_id'] or '未知运行')}</h1>
<p>工作流 <strong>{_e(model['workflow'])}</strong> · {icon} {_e(status_text)} ·
耗时 {_e(_fmt_duration(model['duration_s']))}s · 生成于 {_e(model['generated_at'])}</p>
</div></header>
<main class="wrap">
{notice}{error_notice}
<section><h2>概览</h2><div class="panel"><table><tbody>
<tr><td>运行 ID</td><td><code>{_e(model['target_id'])}</code></td></tr>
<tr><td>工作流</td><td>{_e(model['workflow'])} {_e(model['workflow_version'])}</td></tr>
<tr><td>状态</td><td>{icon} {_e(status_text)}</td></tr>
<tr><td>开始 / 结束</td><td>{_e(_fmt_ts(model['started_at']))} → {_e(_fmt_ts(model['finished_at']))}</td></tr>
<tr><td>耗时</td><td>{_e(_fmt_duration(model['duration_s']))}s</td></tr>
<tr><td>步骤 / 产物 / 警告</td><td>{len(model['steps'])} / {len(model['artifacts'])} / {model['warnings_total']}</td></tr>
<tr><td>运行目录</td><td><code>{_e(model['run_dir'])}</code></td></tr>
</tbody></table></div></section>
<section><h2>步骤<span class="count">共 {len(model['steps'])} 步</span></h2>
<div class="panel"><table><thead><tr>
<th>#</th><th>步骤</th><th>Skill</th><th>状态</th><th>耗时(s)</th><th>尝试</th><th>说明</th>
</tr></thead><tbody>{''.join(step_rows) if step_rows else '<tr><td colspan="7">没有步骤记录</td></tr>'}</tbody></table></div>
</section>
{failure_html}
<section><h2>关键事件<span class="count">最近 {len(model['events'])} 条</span></h2>{events_body}</section>
<section><h2>产物<span class="count">共 {len(model['artifacts'])} 个</span></h2>{artifacts_body}</section>
<section><h2>警告与错误<span class="count">共 {model['warnings_total']} 条</span></h2>{warnings_body}</section>
<section><h2>环境</h2>{env_body}</section>
</main>
<footer>本报告由{PRODUCT_NAME} <code>log.report</code> 自动生成 · 单文件自包含</footer>
</body></html>"""
    return html


# --------------------------------------------------------------------------- #
# Skill
# --------------------------------------------------------------------------- #
class LogReportParams(BaseModel):
    run_id: str = Field("", description="目标运行 ID（空 = 当前运行）")
    include_events: bool = Field(True, description="是否读取 events.jsonl 关键事件")
    max_events: int = Field(200, ge=1, le=5000, description="最多展示多少条关键事件")
    format: Literal["markdown", "html"] = Field("markdown", description="报告格式：markdown|html")


class LogReport(Skill):
    """把 run.json / events.jsonl / steps/*/state.json 汇成一份人读的运行总结。"""

    id = "log.report"
    name = "运行日志总结"
    category = "log"
    summary = "汇总运行状态、步骤耗时、关键事件、产物清单与警告，输出 markdown/html"
    Inputs = {}
    Outputs = {
        "report": PortSpec(type="file", description="报告文件（.md / .html）"),
        "summary": PortSpec(type="json", description="报告摘要与统计"),
    }
    Params = LogReportParams
    Tags = ["log", "report", "audit"]
    TimeoutS = 300

    def run(self, ctx, inputs: dict[str, Any], params: LogReportParams) -> SkillResult:
        target_id = (params.run_id or ctx.run_id).strip()
        run_dir = _locate_run_dir(ctx, target_id)
        ctx.check_cancel()

        model = _collect(run_dir, include_events=params.include_events, max_events=params.max_events)
        if not model["target_id"]:
            model["target_id"] = target_id
        if not run_dir.exists():
            model["missing"].append(f"运行目录不存在：{run_dir}")
            ctx.warn(f"运行目录不存在，生成最小报告：{run_dir}")
        model["format"] = params.format

        text = _render_html(model) if params.format == "html" else _render_markdown(model)
        ext = "html" if params.format == "html" else "md"
        report_path = ctx.out_dir() / f"run-report.{ext}"
        report_path.write_text(text, encoding="utf-8")
        art = ctx.save_artifact(
            report_path,
            kind="file",
            meta={
                "format": params.format,
                "run_id": target_id,
                "bytes": len(text.encode("utf-8")),
            },
        )

        icon, status_text = _status(model["status"])
        failed_steps = sum(1 for s in model["steps"] if str(s.get("status")) == "failed")
        summary = {
            "run_id": target_id,
            "run_dir": str(run_dir),
            "status": model["status"],
            "status_text": status_text,
            "workflow": model["workflow"],
            "duration_s": model["duration_s"],
            "steps": len(model["steps"]),
            "failed_steps": failed_steps,
            "artifacts": len(model["artifacts"]),
            "warnings": model["warnings_total"],
            "events": len(model["events"]),
            "format": params.format,
            "file": report_path.name,
            "bytes": len(text.encode("utf-8")),
            "data_missing": bool(model["missing"]),
            "missing": model["missing"],
            "generated_at": model["generated_at"],
        }
        ctx.emit(
            "log.report",
            run_id=target_id,
            format=params.format,
            status=model["status"],
            steps=len(model["steps"]),
            artifacts=len(model["artifacts"]),
        )
        ctx.info(f"运行报告已生成：{report_path.name}（{icon} {status_text}）")
        return SkillResult(
            outputs={"report": art, "summary": summary},
            metrics={
                "steps": float(len(model["steps"])),
                "failed_steps": float(failed_steps),
                "artifacts": float(len(model["artifacts"])),
                "warnings": float(model["warnings_total"]),
            },
            message=f"运行报告：{status_text} · {len(model['steps'])} 步 · {len(model['artifacts'])} 产物",
        )


SKILLS = [LogReport]
