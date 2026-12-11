"""viz.report —— 单文件自包含 HTML 报告（离线可打开，无外部资源）。

所有用户数据一律经 ``html.escape`` 转义；图片以 base64 data URI 内嵌，
单张 ≤300KB、单份报告总量 ≤8MB，超限的图片退化为"只显示文件名"。
"""

from __future__ import annotations

from ...brand import PRODUCT_AUTHOR, PRODUCT_NAME

import base64
import io
import json
import platform
import sys
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path, human_size
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.skill import Skill
from ...shared.images import list_images, open_rgb, thumbnail
from ...shared.labels import LabelStore, validate_store
from .overlay import load_label_store, resolve_image_list

MAX_IMAGE_BYTES = 300 * 1024
MAX_TOTAL_BYTES = 8 * 1024 * 1024
MAX_ISSUE_ROWS = 300

_CSS = """
:root{
  --bg:#f4f5f7;--card:#ffffff;--ink:#16181d;--muted:#6b7280;--line:#e4e6eb;
  --accent:#2563eb;--ok:#047857;--warn:#b45309;--bad:#b91c1c;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{background:var(--bg);color:var(--ink);line-height:1.62;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei","PingFang SC",sans-serif}
.wrap{max-width:1150px;margin:0 auto;padding:0 24px}
.hero{background:linear-gradient(135deg,#1e3a8a 0%,#2563eb 60%,#3b82f6 100%);
  color:#fff;padding:38px 0 32px;margin-bottom:26px}
.hero h1{margin:0 0 6px;font-size:30px;letter-spacing:.5px}
.hero .sub{margin:0;opacity:.9;font-size:14px}
.hero .meta{margin-top:14px;font-size:12.5px;opacity:.85}
main{padding-bottom:44px}
section{margin:0 0 26px}
h2{font-size:19px;margin:0 0 12px;padding-bottom:8px;border-bottom:1px solid var(--line)}
h2 .count{font-size:13px;color:var(--muted);font-weight:400;margin-left:8px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;
  box-shadow:0 1px 2px rgba(16,24,40,.04)}
.kpi-v{font-size:26px;font-weight:650;line-height:1.2;color:var(--ink)}
.kpi-l{font-size:13px;color:var(--muted);margin-top:2px}
.kpi-h{font-size:11.5px;color:var(--muted);margin-top:6px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:6px 0;
  box-shadow:0 1px 2px rgba(16,24,40,.04);overflow:hidden}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th,td{text-align:left;padding:9px 14px;border-bottom:1px solid var(--line);vertical-align:top}
th{background:#fafbfc;font-weight:600;color:#374151;font-size:12.5px;letter-spacing:.3px}
tr:last-child td{border-bottom:none}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.bar{position:relative;height:8px;background:#eef0f3;border-radius:4px;min-width:90px;overflow:hidden}
.bar>i{display:block;height:100%;background:linear-gradient(90deg,#3b82f6,#2563eb);border-radius:4px}
.badge{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11.5px;
  border:1px solid transparent;white-space:nowrap}
.lv-error,.lv-bad{background:#fef2f2;color:var(--bad);border-color:#fecaca}
.lv-warn,.lv-warning{background:#fffbeb;color:var(--warn);border-color:#fde68a}
.lv-info{background:#eff6ff;color:#1d4ed8;border-color:#bfdbfe}
.empty{color:var(--muted);font-size:13.5px;margin:10px 14px}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px}
figure.shot{margin:0;background:var(--card);border:1px solid var(--line);border-radius:10px;
  overflow:hidden;box-shadow:0 1px 2px rgba(16,24,40,.04)}
.shot-box{background:#111318;aspect-ratio:4/3;display:flex;align-items:center;justify-content:center;
  color:#9aa0aa;font-size:12px;padding:8px;text-align:center;word-break:break-all}
.shot-box img{width:100%;height:100%;object-fit:contain;display:block}
figcaption{font-size:12px;color:var(--muted);padding:7px 10px;word-break:break-all}
dl.info{display:grid;grid-template-columns:170px 1fr;gap:6px 16px;margin:0;font-size:13.5px}
dl.info dt{color:var(--muted)}
dl.info dd{margin:0;word-break:break-all}
footer{border-top:1px solid var(--line);color:var(--muted);font-size:12px;padding:16px 0 40px;text-align:center}
@media print{
  body{background:#fff}
  .hero{background:#1e3a8a !important;-webkit-print-color-adjust:exact;print-color-adjust:exact}
  .card,.panel,figure.shot{box-shadow:none}
}
"""


# --------------------------------------------------------------------------- #
# 数据整理
# --------------------------------------------------------------------------- #
def _e(value: Any) -> str:
    return escape("" if value is None else str(value), quote=True)


def _as_json(value: Any) -> Any:
    """dict/list 直接用；路径/Artifact 尝试按 JSON 读取。"""
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return value
    try:
        path = as_path(value)
    except Exception:  # noqa: BLE001
        return None
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None
    if path.is_dir():
        for cand in ("stats.json", "summary.json", "statistics.json"):
            f = path / cand
            if f.is_file():
                try:
                    return json.loads(f.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    continue
    return None


def _describe_source(value: Any) -> str:
    """把输入源压成一句人读描述（避免把整个图片记录列表塞进报告）。"""
    if value is None:
        return "（未提供）"
    if isinstance(value, (list, tuple, set)):
        return f"图片列表（{len(value)} 项）"
    if isinstance(value, dict):
        if isinstance(value.get("images"), (list, tuple)):
            return f"图片清单（{len(value['images'])} 项）"
        return "图片清单"
    return str(value)


def _image_dir(value: Any) -> Path | None:
    if value is None:
        return None
    try:
        p = as_path(value)
    except Exception:  # noqa: BLE001
        return None
    return p if p.is_dir() else p.parent


def _normalize_issues(value: Any) -> list[dict[str, str]]:
    data = _as_json(value)
    if isinstance(data, dict):
        data = data.get("issues") or data.get("items") or []
    if not isinstance(data, list):
        return []
    out: list[dict[str, str]] = []
    for item in data:
        if isinstance(item, dict):
            out.append({
                "level": str(item.get("level") or item.get("severity") or "info"),
                "image": str(item.get("image") or item.get("name") or item.get("file") or ""),
                "code": str(item.get("code") or item.get("kind") or ""),
                "message": str(item.get("message") or item.get("msg") or ""),
            })
        else:
            out.append({"level": "info", "image": "", "code": "", "message": str(item)})
    return out


def _auto_issues(store: LabelStore) -> tuple[list[dict[str, str]], str]:
    """labels 有值但没传 issues 时做一次体检（规模过大则跳过，避免报告很慢）。"""
    if len(store) > 300 or store.total_boxes() > 5000:
        return [], "标签规模较大，已跳过自动体检（可用 label.validate 单独执行）"
    try:
        raw = validate_store(store)
    except Exception as exc:  # noqa: BLE001
        return [], f"自动体检出错：{exc}"
    return _normalize_issues(raw), ""


def _data_uri(path: Path, max_bytes: int) -> tuple[str | None, int]:
    """把图片编码成 data URI；超过 max_bytes 时尝试压一次再编码。"""
    try:
        raw = path.read_bytes()
    except OSError:
        return None, 0
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    if len(raw) <= max_bytes:
        return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}", len(raw)
    try:
        img = thumbnail(open_rgb(path), 720)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=78, optimize=True)
        packed = buf.getvalue()
        if len(packed) <= max_bytes:
            return f"data:image/jpeg;base64,{base64.b64encode(packed).decode('ascii')}", len(packed)
    except Exception:  # noqa: BLE001
        pass
    return None, 0


def _level_badge(level: str) -> str:
    key = (level or "info").strip().lower()
    css = "lv-error" if key in ("error", "bad", "critical", "fatal") else (
        "lv-warning" if key in ("warn", "warning") else "lv-info"
    )
    label = {"error": "错误", "warn": "警告", "warning": "警告"}.get(key, key or "info")
    return f'<span class="badge {css}">{_e(label)}</span>'


# --------------------------------------------------------------------------- #
# HTML 片段
# --------------------------------------------------------------------------- #
def _kpi(label: str, value: Any, hint: str = "") -> str:
    hint_html = f'<div class="kpi-h">{_e(hint)}</div>' if hint else ""
    return (
        f'<div class="card"><div class="kpi-v">{_e(value)}</div>'
        f'<div class="kpi-l">{_e(label)}</div>{hint_html}</div>'
    )


def _class_table(
    class_counts: dict[str, int],
    total_boxes: int,
    per_class_images: dict[str, int],
) -> str:
    if not class_counts:
        return '<div class="panel"><p class="empty">未提供标签或标签为空，暂无类别分布。</p></div>'
    max_count = max(class_counts.values()) or 1
    rows = []
    for name, count in sorted(class_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        pct = (count / total_boxes * 100) if total_boxes else 0.0
        img_n = per_class_images.get(name)
        img_cell = f"{img_n}" if img_n is not None else "—"
        rows.append(
            "<tr>"
            f"<td>{_e(name)}</td>"
            f'<td class="num">{_e(count)}</td>'
            f'<td class="num">{pct:.1f}%</td>'
            f'<td><span class="bar"><i style="width:{max(2.0, count / max_count * 100):.1f}%"></i></span></td>'
            f'<td class="num">{_e(img_cell)}</td>'
            "</tr>"
        )
    return (
        '<div class="panel"><table><thead><tr>'
        "<th>类别</th><th>框数</th><th>占比</th><th>分布</th><th>图片数</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _issue_table(issues: list[dict[str, str]], auto_note: str) -> str:
    if not issues:
        note = f"<p class=\"empty\">{_e(auto_note)}</p>" if auto_note else ""
        return f'<div class="panel"><p class="empty">未发现问题。</p></div>{note}'
    rows = []
    for item in issues[:MAX_ISSUE_ROWS]:
        rows.append(
            "<tr>"
            f"<td>{_level_badge(item['level'])}</td>"
            f"<td>{_e(item['image'])}</td>"
            f"<td>{_e(item['code'])}</td>"
            f"<td>{_e(item['message'])}</td>"
            "</tr>"
        )
    more = ""
    if len(issues) > MAX_ISSUE_ROWS:
        more = f'<p class="empty">仅显示前 {MAX_ISSUE_ROWS} 条，共 {len(issues)} 条。</p>'
    note = f'<p class="empty">{_e(auto_note)}</p>' if auto_note else ""
    return (
        '<div class="panel"><table><thead><tr>'
        "<th>级别</th><th>图片</th><th>代码</th><th>说明</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
        + more
        + note
    )


def _gallery_html(shots: list[dict[str, Any]]) -> str:
    if not shots:
        return '<div class="panel"><p class="empty">未提供图片（或图片目录为空）。</p></div>'
    figs = []
    for shot in shots:
        if shot.get("uri"):
            box = f'<div class="shot-box"><img src="{shot["uri"]}" alt="{_e(shot["name"])}"></div>'
        else:
            box = f'<div class="shot-box">{_e(shot["name"])}</div>'
        figs.append(f'<figure class="shot">{box}<figcaption>{_e(shot["name"])}</figcaption></figure>')
    return f'<div class="gallery">{"".join(figs)}</div>'


def _extra_stats_table(stats: dict[str, Any], skip: set[str]) -> str:
    rows = []
    for key, value in stats.items():
        if key in skip:
            continue
        if isinstance(value, (dict, list)):
            continue
        rows.append(f"<tr><td>{_e(key)}</td><td>{_e(value)}</td></tr>")
    if not rows:
        return '<div class="panel"><p class="empty">未提供额外统计。</p></div>'
    return (
        '<div class="panel"><table><thead><tr><th>指标</th><th>值</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table></div>"
    )


# --------------------------------------------------------------------------- #
# Skill
# --------------------------------------------------------------------------- #
class ReportParams(BaseModel):
    title: str = Field("数据集/标注报告", description="报告标题")
    max_gallery: int = Field(24, ge=0, le=200, description="画廊最多显示多少张图片")
    embed_images: bool = Field(True, description="是否把图片 base64 内嵌（离线自包含）")
    include_stats: bool = Field(True, description="是否展示统计区块")
    author: str = Field(PRODUCT_AUTHOR, description="报告作者/生成者署名")


class VizReport(Skill):
    """生成可离线打开的单文件 HTML 报告：指标卡片、类别分布、问题清单、图片画廊。"""

    id = "viz.report"
    name = "HTML 标注报告"
    category = "viz"
    summary = "把图片、标签统计与问题清单汇总成单文件自包含 HTML 报告（可离线打开）"
    Inputs = {
        "images": PortSpec(type="image_set", required=False, default=None,
                           description="原图（目录 / 图片路径列表 / dataset.scan 输出）"),
        "labels": PortSpec(type="label_set", required=False, default=None, description="标签集合"),
        "preview": PortSpec(type="image_dir", required=False, default=None,
                            description="预览图目录（如 viz.overlay 的输出，优先用于画廊）"),
        "stats": PortSpec(type="json", required=False, default=None, description="外部统计结果"),
        "issues": PortSpec(type="json", required=False, default=None, description="问题清单"),
    }
    Outputs = {
        "html": PortSpec(type="report", description="单文件 HTML 报告"),
        "summary": PortSpec(type="json", description="报告摘要"),
    }
    Params = ReportParams
    Tags = ["viz", "report", "html"]
    TimeoutS = 900

    def run(self, ctx, inputs: dict[str, Any], params: ReportParams) -> SkillResult:
        labels_store: LabelStore | None = None
        if inputs.get("labels") is not None:
            labels_store = load_label_store(inputs.get("labels"), required=False, ctx=ctx)

        image_files: list[Path] = []
        if inputs.get("images") is not None:
            try:
                image_files = resolve_image_list(inputs["images"])
            except Exception as exc:  # noqa: BLE001 - 报告是汇总产物，不应因图片源异常而失败
                ctx.warn(f"图片输入无法解析，报告将不含原图画廊：{exc}")

        preview_root = _image_dir(inputs.get("preview"))
        preview_files: list[Path] = []
        if preview_root is not None and preview_root.exists():
            try:
                preview_files = list_images(preview_root, recursive=False)
            except Exception as exc:  # noqa: BLE001
                ctx.warn(f"预览目录读取失败：{exc}")

        provided_stats = _as_json(inputs.get("stats"))
        if not isinstance(provided_stats, dict):
            provided_stats = {}
        derived = labels_store.statistics() if labels_store is not None else {}

        class_counts: dict[str, int] = {}
        raw_counts = provided_stats.get("class_counts")
        if isinstance(raw_counts, dict) and raw_counts:
            class_counts = {str(k): int(v) for k, v in raw_counts.items()}
        elif derived:
            class_counts = dict(derived.get("class_counts") or {})

        boxes = provided_stats.get("boxes")
        if not isinstance(boxes, int):
            boxes = derived.get("boxes") if derived else None
        if not isinstance(boxes, int):
            boxes = sum(class_counts.values())

        images_count = provided_stats.get("images")
        if not isinstance(images_count, int):
            images_count = derived.get("images") if derived else None
        if not isinstance(images_count, int):
            images_count = len(image_files)

        issues = _normalize_issues(inputs.get("issues"))
        auto_note = ""
        if not issues and labels_store is not None:
            issues, auto_note = _auto_issues(labels_store)

        # 逐类图片数（labels 可用时）
        per_class_images: dict[str, int] = {}
        if labels_store is not None:
            for item in labels_store.images.values():
                seen: set[str] = set()
                for det in item.detections:
                    name = det.class_name or labels_store.class_map.name_of(det.class_id)
                    if name in seen:
                        continue
                    seen.add(name)
                    per_class_images[name] = per_class_images.get(name, 0) + 1

        # 画廊：预览图优先（体积小、已叠框），否则原图
        gallery_source = preview_files if preview_files else image_files
        gallery_label = "预览图" if preview_files else "原图"
        shots: list[dict[str, Any]] = []
        embedded_bytes = 0
        embedded = 0
        over_budget = 0
        for path in gallery_source[: params.max_gallery]:
            uri = None
            if params.embed_images:
                budget = MAX_TOTAL_BYTES - embedded_bytes
                limit = min(MAX_IMAGE_BYTES, budget) if budget > 0 else 0
                if limit > 0:
                    uri, size = _data_uri(path, limit)
                    if uri:
                        embedded += 1
                        embedded_bytes += size
                    else:
                        over_budget += 1
                else:
                    over_budget += 1
            shots.append({"name": path.name, "uri": uri})

        ctx.check_cancel()
        generated_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        error_n = sum(1 for i in issues if i["level"].lower() in ("error", "bad", "critical", "fatal"))
        warn_n = sum(1 for i in issues if i["level"].lower() in ("warn", "warning"))
        classes_n = len(class_counts)
        avg_boxes = (boxes / images_count) if images_count else 0.0

        cards = [
            _kpi(
                "图片数",
                images_count,
                "标签集合" if labels_store is not None else (gallery_label if gallery_source else ""),
            ),
            _kpi("标注框数", boxes, f"平均 {avg_boxes:.2f} 框/图"),
            _kpi("类别数", classes_n),
            _kpi("问题数", len(issues), f"错误 {error_n} · 警告 {warn_n}"),
            _kpi("画廊", f"{len(shots)}/{params.max_gallery}", f"内嵌 {embedded} 张" if params.embed_images else "未内嵌"),
        ]

        stat_rows: list[str] = []
        if isinstance(derived, dict) and derived:
            for key, label in (
                ("images", "图片数"),
                ("empty_images", "无框图片"),
                ("boxes_per_image_avg", "平均框/图"),
                ("boxes_per_image_max", "单图最多框"),
                ("num_classes_present", "出现类别数"),
                ("score_mean", "平均置信度"),
            ):
                if key in derived:
                    stat_rows.append(f"<tr><td>{_e(label)}</td><td>{_e(derived[key])}</td></tr>")
        stat_block = ""
        if stat_rows:
            stat_block = (
                '<div class="panel"><table><thead><tr><th>指标</th><th>值</th></tr></thead><tbody>'
                + "".join(stat_rows)
                + "</tbody></table></div>"
            )

        gallery_note = ""
        if params.embed_images and over_budget:
            gallery_note = (
                f'<p class="empty">{over_budget} 张图片超过单张上限或超出 8MB 总量预算，'
                "仅显示文件名。</p>"
            )
        if params.max_gallery == 0:
            gallery_note = '<p class="empty">max_gallery=0，已关闭画廊。</p>'

        known_skip = {"class_counts", "images", "boxes", "issues"}
        extra_stats = {k: v for k, v in provided_stats.items() if k not in known_skip}
        stats_section = ""
        if params.include_stats:
            if stat_rows or extra_stats:
                stats_section = (
                    "<section><h2>统计概览</h2>"
                    + stat_block
                    + _extra_stats_table(provided_stats, known_skip)
                    + "</section>"
                )
            else:
                stats_section = (
                    '<section><h2>统计概览</h2>'
                    '<div class="panel"><p class="empty">未提供 stats，也没有可用的标签统计。</p></div>'
                    "</section>"
                )

        run_info = [
            ("run_id", ctx.run_id),
            ("step_id", ctx.step_id),
            ("平台目录", str(ctx.config.home)),
            ("生成时间", generated_at),
            ("生成者", params.author),
            ("skill 版本", f"viz.report v{VizReport.version}"),
            ("运行环境", f"Python {sys.version.split()[0]} · {platform.system()} {platform.machine()}"),
            ("图片源", _describe_source(inputs.get("images"))),
            ("标签源", _describe_source(inputs.get("labels"))),
        ]
        info_html = "".join(f"<dt>{_e(k)}</dt><dd>{_e(v)}</dd>" for k, v in run_info)

        title = params.title or "数据集/标注报告"
        parts = [
            "<!DOCTYPE html>",
            '<html lang="zh-CN">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f"<title>{_e(title)}</title>",
            f"<style>{_CSS}</style>",
            "</head>",
            "<body>",
            '<header class="hero"><div class="wrap">',
            f"<h1>{_e(title)}</h1>",
            f'<p class="sub">{PRODUCT_NAME} · 数据集与标注体检报告（单文件自包含，可离线打开）</p>',
            f'<div class="meta">生成时间 {_e(generated_at)} · 运行 {_e(ctx.run_id)} · 作者 {_e(params.author)}</div>',
            "</div></header>",
            '<main class="wrap">',
            f'<section><div class="cards">{"".join(cards)}</div></section>',
            (
                "<section><h2>类别分布"
                f'<span class="count">共 {classes_n} 类 / {boxes} 框</span></h2>'
                + _class_table(class_counts, int(boxes or 0), per_class_images)
                + "</section>"
            ),
            (
                f'<section><h2>问题清单<span class="count">共 {len(issues)} 条</span></h2>'
                + _issue_table(issues, auto_note)
                + "</section>"
            ),
            (
                f'<section><h2>图片画廊<span class="count">{_e(gallery_label)} · 最多 {params.max_gallery} 张</span></h2>'
                + _gallery_html(shots)
                + gallery_note
                + "</section>"
            ),
            stats_section,
            (
                '<section><h2>运行信息</h2><div class="panel" style="padding:14px 16px">'
                f'<dl class="info">{info_html}</dl></div></section>'
            ),
            "</main>",
            f'<footer><div class="wrap">本报告由{PRODUCT_NAME}自动生成 · 不含任何外部资源引用</div></footer>',
            "</body></html>",
        ]
        html = "\n".join(p for p in parts if p)
        report_path = ctx.out_dir() / "report.html"
        report_path.write_text(html, encoding="utf-8")
        report_art = ctx.save_artifact(
            report_path,
            kind="report",
            meta={"embedded_images": embedded, "gallery": len(shots), "issues": len(issues)},
        )

        summary = {
            "html": "report.html",
            "title": title,
            "images": int(images_count),
            "boxes": int(boxes or 0),
            "classes": classes_n,
            "issues": len(issues),
            "errors": error_n,
            "warnings": warn_n,
            "gallery": len(shots),
            "embedded": embedded,
            "embedded_bytes": embedded_bytes,
            "size": len(html.encode("utf-8")),
            "size_human": human_size(len(html.encode("utf-8"))),
            "run_id": ctx.run_id,
        }
        ctx.info(f"HTML 报告已生成：{summary['size_human']}，内嵌 {embedded} 张图片")
        return SkillResult(
            outputs={"html": report_art, "summary": summary},
            metrics={
                "images": float(images_count),
                "boxes": float(boxes or 0),
                "issues": float(len(issues)),
                "embedded": float(embedded),
            },
            message=f"报告已生成（{summary['size_human']}，{len(issues)} 条问题）",
        )


SKILLS = [VizReport]
