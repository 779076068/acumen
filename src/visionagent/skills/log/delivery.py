"""log.delivery_package —— 把一次运行打成「客户可验收」的交付包。

为什么需要它：
    视觉项目交付时，客户/审厂要看的不是"你跑通了"，而是：
    用了哪批数据、类别怎么定义、指标多少、参数是什么、出了问题怎么复现。
    这些信息在 run.json / events / artifacts 里都有，但散落各处；
    这个 skill 把它们汇总成**单文件 HTML**（图片内嵌，离线可打开），
    并附带产物清单与 sha256，可直接作为交付文档/审厂证据。

安全边界：
    只读运行产物；输出里不出现任何密钥（env 快照走 log.snapshot 的脱敏逻辑）。
"""

from __future__ import annotations

from ...brand import PRODUCT_AUTHOR, PRODUCT_NAME

import base64
import hashlib
import html
import io
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.skill import Skill

MAX_IMAGES = 18
MAX_IMAGE_BYTES = 160 * 1024
IMAGE_WIDTH = 900

_IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_SECRET_KV = re.compile(
    r"(?i)\b(api[_-]?key|apikey|token|secret|password|passwd)\b\s*[:=]\s*[\"']?([A-Za-z0-9_\-]{8,})"
)


class DeliveryParams(BaseModel):
    title: str = Field("", description="标题；留空则用「工作流 + run_id」")
    client: str = Field("", description="客户名称（封面显示）")
    project: str = Field("", description="项目名称（封面显示）")
    author: str = Field(PRODUCT_AUTHOR, description="交付方 / 署名")
    include_images: bool = Field(True, description="是否内嵌样例图（离线可看）")
    max_images: int = Field(12, ge=0, le=MAX_IMAGES, description="最多内嵌多少张样例图")
    include_env: bool = Field(False, description="是否附环境快照（脱敏后）")
    note: str = Field("", description="交付说明 / 结论（写在首页）")


def _esc(text: Any) -> str:
    return html.escape("" if text is None else str(text), quote=True)


def _redact(text: str) -> str:
    return _SECRET_KV.sub(lambda m: f"{m.group(1)}=***", text)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt_bytes(n: int | None) -> str:
    if not n:
        return "-"
    units = ("B", "KB", "MB", "GB")
    val = float(n)
    for unit in units:
        if val < 1024 or unit == units[-1]:
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024
    return f"{n} B"


def _data_uri(path: Path, budget: int) -> tuple[str | None, int]:
    """把图片压成 base64 data URI；超出预算返回 (None, 0)。"""
    try:
        from PIL import Image
    except Exception:  # noqa: BLE001 - 没装 Pillow 时退化为原文件
        raw = path.read_bytes()
        if len(raw) > budget:
            return None, 0
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}", len(raw)
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            if img.width > IMAGE_WIDTH:
                height = max(1, round(img.height * IMAGE_WIDTH / img.width))
                img = img.resize((IMAGE_WIDTH, height), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=82, optimize=True)
        raw = buf.getvalue()
        if len(raw) > budget:
            return None, 0
        return f"data:image/jpeg;base64,{base64.b64encode(raw).decode('ascii')}", len(raw)
    except Exception:  # noqa: BLE001
        return None, 0


def _collect_steps(run_dir: Path, run: dict[str, Any]) -> list[dict[str, Any]]:
    """合并 run.json 的 steps 与各步骤 state.json。"""
    states: dict[str, dict[str, Any]] = {}
    steps_dir = run_dir / "steps"
    if steps_dir.is_dir():
        for state_file in sorted(steps_dir.glob("*/state.json")):
            data = _read_json(state_file)
            sid = str(data.get("id") or state_file.parent.name)
            states[sid] = data
    rows: list[dict[str, Any]] = []
    for item in run.get("steps") or []:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("id") or "")
        merged = {**item, **(states.get(sid) or {})}
        rows.append({
            "id": sid,
            "skill": merged.get("skill") or "",
            "status": merged.get("status") or "",
            "duration_s": merged.get("duration_s"),
            "message": _redact(str(merged.get("message") or "")),
            "error": _redact(str(merged.get("error") or "")) if merged.get("error") else "",
            "metrics": merged.get("metrics") or {},
        })
    return rows


def _collect_metrics(run_dir: Path) -> dict[str, Any]:
    """合并步骤里所有 metrics.json / summary.json（浅合并，后者覆盖前者）。"""
    merged: dict[str, Any] = {}
    for pattern in ("steps/*/out/metrics.json", "steps/*/out/summary.json"):
        for path in sorted(run_dir.glob(pattern)):
            merged.update(_read_json(path))
    return merged


def _collect_classes(run_dir: Path, metrics: dict[str, Any], outputs: dict[str, Any]) -> list[str]:
    for path in sorted(run_dir.glob("steps/*/out/labels/classes.txt")):
        names = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if names:
            return names
    for key in ("classes", "class_names", "names"):
        val = metrics.get(key)
        if isinstance(val, list) and val:
            return [str(x) for x in val]
        if isinstance(val, dict) and val:
            return [str(v) for _, v in sorted(val.items())]
    counts = metrics.get("class_counts")
    if isinstance(counts, dict) and counts:
        return [str(k) for k in counts]
    return []


def _collect_artifacts(run_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    art_file = run_dir / "artifacts.jsonl"
    if art_file.is_file():
        for line in art_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                rows.append(item)
    if rows:
        return rows
    data = _read_json(run_dir / "outputs.json")
    for value in data.values():
        if isinstance(value, dict) and value.get("path"):
            rows.append(value)
    return rows


def _collect_images(run_dir: Path, limit: int) -> list[tuple[Path, str]]:
    """按优先级挑样例图：overlay > preview > sheet > 其它 out 目录。"""
    priority = ("overlay", "preview", "pseudo", "vlm", "detect", "sheet", "report")
    buckets: dict[int, list[Path]] = {}
    for path in run_dir.glob("steps/*/out/**/*"):
        if not path.is_file() or path.suffix.lower() not in _IMG_EXT:
            continue
        step = path.relative_to(run_dir).parts[1] if len(path.relative_to(run_dir).parts) > 1 else ""
        rank = next((i for i, key in enumerate(priority) if key in step.lower()), len(priority))
        buckets.setdefault(rank, []).append(path)
    picked: list[tuple[Path, str]] = []
    for rank in sorted(buckets):
        for path in sorted(buckets[rank]):
            if len(picked) >= limit:
                return picked
            picked.append((path, path.name))
    return picked


def _fmt_time(value: Any) -> str:
    """把 ISO 时间转成本地可读格式；解析不了就原样返回。"""
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        from datetime import datetime as _dt

        norm = text.replace("Z", "+00:00")
        dt = _dt.fromisoformat(norm)
        if dt.tzinfo is not None:
            dt = dt.astimezone()
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return text


def _count_boxes(run_dir: Path) -> dict[str, int]:
    """从 labels 目录统计每个类别的框数（class_counts 缺失时兜底）。"""
    counts: dict[str, int] = {}
    for classes_file in sorted(run_dir.glob("steps/*/out/labels/classes.txt")):
        names = [ln.strip() for ln in classes_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not names:
            continue
        for label_file in classes_file.parent.glob("*.txt"):
            if label_file.name == "classes.txt":
                continue
            try:
                for line in label_file.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if not parts:
                        continue
                    idx = int(float(parts[0]))
                    if 0 <= idx < len(names):
                        counts[names[idx]] = counts.get(names[idx], 0) + 1
            except (OSError, ValueError):
                continue
        if counts:
            return counts
    return counts


def _repro_command(run: dict[str, Any]) -> str:
    workflow = run.get("workflow") or "<workflow>"
    parts = [f"va run {workflow}"]
    for key, value in (run.get("inputs") or {}).items():
        if isinstance(value, (dict, list)):
            parts.append(f'-i "{key}={json.dumps(value, ensure_ascii=False)}"')
        else:
            parts.append(f'-i "{key}={value}"')
    for key, value in (run.get("params") or {}).items():
        if isinstance(value, (dict, list)):
            parts.append(f'-p "{key}={json.dumps(value, ensure_ascii=False)}"')
        else:
            parts.append(f'-p "{key}={value}"')
    # 一行一条参数，客户复制到终端里不会看花眼
    return " \\\n    ".join(parts)


def _key_params(run: dict[str, Any], metrics: dict[str, Any]) -> list[tuple[str, str]]:
    """挑出交付文档该展示的配方字段。"""
    wanted = [
        ("base_model", ("base_model", "model", "backbone")),
        ("epochs", ("epochs", "epochs_done")),
        ("imgsz", ("imgsz",)),
        ("batch", ("batch",)),
        ("device", ("device",)),
        ("seed", ("seed",)),
        ("backend", ("backend",)),
        ("mAP50", ("mAP50",)),
        ("mAP50-95", ("mAP50_95", "mAP50-95")),
        ("precision", ("precision",)),
        ("recall", ("recall",)),
    ]
    out: list[tuple[str, str]] = []
    merged = {**(run.get("params") or {}), **metrics}
    for label, keys in wanted:
        for key in keys:
            if key in merged and merged[key] not in (None, "", []):
                value = merged[key]
                if isinstance(value, float):
                    value = f"{value:.4f}" if value <= 1 else f"{value:.2f}"
                out.append((label, str(value)))
                break
    return out


def _css() -> str:
    return """
:root{--ink:#1a1d26;--muted:#5b6376;--line:#e3e6ee;--bg:#fff;--soft:#f6f7fb;--accent:#5b5bd6;--ok:#0f9d58;--warn:#c77700;--err:#c62828}
*{box-sizing:border-box}
body{margin:0;background:var(--soft);color:var(--ink);font:14px/1.65 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
.page{max-width:960px;margin:0 auto;background:var(--bg);padding:48px 56px;box-shadow:0 1px 3px rgba(0,0,0,.06)}
h1{font-size:26px;margin:0 0 6px;letter-spacing:-.02em}
h2{font-size:17px;margin:34px 0 12px;padding-bottom:6px;border-bottom:1px solid var(--line)}
h3{font-size:14px;margin:18px 0 8px}
.sub{color:var(--muted);font-size:13px}
.cover{border-left:4px solid var(--accent);padding-left:18px;margin-bottom:26px}
.cover .meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:8px 18px;margin-top:14px}
.kv{display:flex;gap:8px;font-size:13px}
.kv b{color:var(--muted);font-weight:500;min-width:76px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(132px,1fr));gap:10px;margin:14px 0}
.card{border:1px solid var(--line);border-radius:8px;padding:10px 12px;background:var(--soft)}
.card .k{font-size:11.5px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.card .v{font-size:19px;font-weight:650;margin-top:2px}
table{width:100%;border-collapse:collapse;font-size:13px;margin:8px 0}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:500;background:var(--soft)}
code{font-family:"Cascadia Mono",Consolas,monospace;font-size:12px;background:var(--soft);padding:1px 5px;border-radius:4px}
pre{background:#1d2129;color:#e6e8ee;padding:12px 14px;border-radius:8px;overflow-x:auto;font-size:12px;line-height:1.7;white-space:pre-wrap;word-break:break-all}
pre code{background:none;color:inherit;padding:0}
.ts{font-variant-numeric:tabular-nums}
.pill{display:inline-block;padding:1px 8px;border-radius:99px;font-size:11.5px;border:1px solid var(--line)}
.pill.ok{color:var(--ok);border-color:var(--ok)}
.pill.err{color:var(--err);border-color:var(--err)}
.pill.warn{color:var(--warn);border-color:var(--warn)}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:10px}
.shot{border:1px solid var(--line);border-radius:8px;overflow:hidden;background:var(--soft)}
.shot img{width:100%;display:block}
.shot span{display:block;padding:4px 8px;font-size:11.5px;color:var(--muted);word-break:break-all}
.note{background:#fff9e8;border:1px solid #f0e0b0;border-radius:8px;padding:10px 14px;font-size:13px}
.foot{margin-top:34px;padding-top:12px;border-top:1px solid var(--line);color:var(--muted);font-size:12px}
@media print{body{background:#fff}.page{box-shadow:none;padding:0}h2{page-break-after:avoid}table,.shot{page-break-inside:avoid}}
"""


class DeliveryPackage(Skill):
    """把一次运行的证据链汇总成客户可验收的单文件 HTML。"""

    id = "log.delivery_package"
    name = "交付包（HTML）"
    category = "log"
    summary = "汇总数据/类别/指标/配方/产物哈希/复现命令，生成离线可打开的单文件交付文档"
    description = (
        "读取一次运行的 run.json、步骤状态、指标与产物清单，生成单文件 HTML 交付包："
        "封面信息、关键指标、类别定义、训练配方、数据质量、产物 sha256、样例图、复现命令与审计信息。"
        "适合项目验收、客户汇报与审厂留档。"
    )
    Inputs = {
        "run": PortSpec(
            type="text", required=True,
            description="run_id 或 run 目录绝对路径（运行监控里任意一次运行）",
        ),
        "dataset": PortSpec(
            type="text", required=False, default=None,
            description="可选：数据集目录（补类别表与图片统计）",
        ),
    }
    Outputs = {
        "html": PortSpec(type="report", description="单文件交付包（图片内嵌，可离线打开）"),
        "summary": PortSpec(type="json", description="交付包摘要：指标、类别、产物数与哈希"),
    }
    Params = DeliveryParams
    Tags = ["log", "delivery", "report", "acceptance", "audit"]
    Deterministic = True
    TimeoutS = 600

    # -- 内部 ---------------------------------------------------------
    def _resolve_run_dir(self, ctx, ref: Any) -> Path:
        text = str(ref or "").strip()
        if not text:
            raise ValueError("需要 run：run_id 或 run 目录路径")
        candidate = Path(text)
        if candidate.is_dir():
            return candidate.resolve()
        runs_dir = Path(ctx.config.runs_dir)
        path = runs_dir / text
        if path.is_dir():
            return path.resolve()
        raise FileNotFoundError(f"找不到运行：{text}（既不是目录，也不在 {runs_dir} 下）")

    def run(self, ctx, inputs: dict[str, Any], params: DeliveryParams) -> SkillResult:
        run_dir = self._resolve_run_dir(ctx, inputs.get("run"))
        run = _read_json(run_dir / "run.json")
        if not run:
            raise ValueError(f"{run_dir} 下没有可读的 run.json，无法生成交付包")

        steps = _collect_steps(run_dir, run)
        metrics = _collect_metrics(run_dir)
        outputs = run.get("outputs") or {}
        classes = _collect_classes(run_dir, metrics, outputs)
        artifacts = _collect_artifacts(run_dir)
        counts = metrics.get("class_counts") if isinstance(metrics.get("class_counts"), dict) else {}
        if not counts:
            counts = _count_boxes(run_dir)   # 从 labels 目录兜底统计

        # 数据集补充（可选）
        dataset_info: dict[str, Any] = {}
        ds_ref = inputs.get("dataset")
        if ds_ref:
            ds_path = Path(str(ds_ref))
            if ds_path.is_dir():
                images = [p for p in (ds_path / "images").glob("*") if p.suffix.lower() in _IMG_EXT] \
                    if (ds_path / "images").is_dir() else \
                    [p for p in ds_path.rglob("*") if p.is_file() and p.suffix.lower() in _IMG_EXT]
                labeled = sum(
                    1 for p in images
                    if (ds_path / "labels" / f"{p.stem}.txt").is_file()
                )
                dataset_info = {"path": str(ds_path), "images": len(images), "labeled": labeled}

        # 样例图
        shots: list[dict[str, Any]] = []
        embedded_bytes = 0
        if params.include_images and params.max_images > 0:
            for path, name in _collect_images(run_dir, params.max_images):
                budget = MAX_IMAGE_BYTES - embedded_bytes
                if budget <= 0:
                    break
                uri, size = _data_uri(path, budget)
                if uri:
                    shots.append({"name": name, "uri": uri})
                    embedded_bytes += size

        run_id = str(run.get("run_id") or run_dir.name)
        title = params.title.strip() or f"{run.get('workflow') or '运行'} 交付包"
        started = _fmt_time(run.get("started_at"))
        finished = _fmt_time(run.get("finished_at"))
        status = str(run.get("status") or "")
        status_cls = "ok" if status in ("succeeded", "cached") else ("err" if status in ("failed", "cancelled") else "warn")

        # ---- 组装 HTML ----
        parts: list[str] = []
        parts.append('<div class="page">')
        parts.append('<div class="cover">')
        parts.append(f"<h1>{_esc(title)}</h1>")
        sub = " · ".join(x for x in [params.client, params.project, run.get("workflow")] if x)
        parts.append(f'<div class="sub">{_esc(sub or run.get("workflow") or "")}</div>')
        parts.append('<div class="meta">')
        for label, value in [
            ("交付方", params.author),
            ("运行 ID", run_id),
            ("状态", status),
            ("开始", started),
            ("结束", finished),
            ("耗时", f"{run.get('duration_s'):.1f}s" if isinstance(run.get("duration_s"), (int, float)) else "-"),
        ]:
            if value:
                parts.append(f'<div class="kv"><b>{_esc(label)}</b><span>{_esc(value)}</span></div>')
        parts.append("</div></div>")
        if params.note.strip():
            parts.append(f'<div class="note">{_esc(params.note.strip())}</div>')

        # 关键指标
        cards: list[tuple[str, str]] = []
        for label, key in (("mAP50", "mAP50"), ("mAP50-95", "mAP50_95"), ("precision", "precision"), ("recall", "recall")):
            val = metrics.get(key)
            if isinstance(val, (int, float)):
                cards.append((label, f"{val:.4f}" if val <= 1 else f"{val:.2f}"))
        for label, key in (("图片数", "images"), ("框数", "boxes"), ("类别数", "num_classes")):
            val = metrics.get(key)
            if isinstance(val, (int, float)):
                cards.append((label, str(int(val))))
        if dataset_info.get("images"):
            cards.append(("数据集图片", str(dataset_info["images"])))
            cards.append(("已标注", str(dataset_info.get("labeled", 0))))
        if classes:
            cards.append(("类别", str(len(classes))))
        cards.append(("产物", str(len(artifacts))))
        if cards:
            parts.append("<h2>关键结果</h2><div class=\"cards\">")
            for label, value in cards:
                parts.append(f'<div class="card"><div class="k">{_esc(label)}</div><div class="v">{_esc(value)}</div></div>')
            parts.append("</div>")

        # 类别定义
        if classes:
            parts.append("<h2>类别定义</h2>")
            parts.append("<table><thead><tr><th>序号</th><th>类别</th><th>标注框数</th></tr></thead><tbody>")
            for idx, name in enumerate(classes):
                n = counts.get(name) if isinstance(counts, dict) else None
                parts.append(
                    f"<tr><td>{idx}</td><td>{_esc(name)}</td>"
                    f"<td>{_esc(n) if isinstance(n, (int, float)) else '-'}</td></tr>"
                )
            parts.append("</tbody></table>")

        # 训练配方
        recipe = _key_params(run, metrics)
        if recipe:
            parts.append("<h2>训练配方</h2><table><tbody>")
            for label, value in recipe:
                parts.append(f"<tr><th style='width:180px'>{_esc(label)}</th><td>{_esc(value)}</td></tr>")
            parts.append("</tbody></table>")

        # 执行步骤
        if steps:
            parts.append("<h2>执行步骤</h2><table><thead><tr><th>步骤</th><th>能力</th><th>状态</th><th>耗时</th><th>说明</th></tr></thead><tbody>")
            for step in steps:
                dur = step.get("duration_s")
                dur_text = f"{dur:.2f}s" if isinstance(dur, (int, float)) else "-"
                cls = "ok" if step["status"] in ("succeeded", "cached") else (
                    "err" if step["status"] in ("failed", "blocked") else "warn")
                detail = step.get("error") or step.get("message") or ""
                parts.append(
                    f"<tr><td><b>{_esc(step['id'])}</b></td><td><code>{_esc(step['skill'])}</code></td>"
                    f'<td><span class="pill {cls}">{_esc(step["status"])}</span></td>'
                    f"<td>{_esc(dur_text)}</td><td>{_esc(detail[:160])}</td></tr>"
                )
            parts.append("</tbody></table>")

        # 样例图
        if shots:
            parts.append("<h2>标注样例</h2><div class=\"gallery\">")
            for shot in shots:
                parts.append(
                    f'<div class="shot"><img src="{shot["uri"]}" alt="{_esc(shot["name"])}">'
                    f'<span>{_esc(shot["name"])}</span></div>'
                )
            parts.append("</div>")

        # 产物清单（审计）
        if artifacts:
            parts.append("<h2>产物清单（审计）</h2>")
            parts.append("<table><thead><tr><th>文件</th><th>类型</th><th>大小</th><th>sha256</th></tr></thead><tbody>")
            for art in artifacts[:60]:
                path = str(art.get("path") or "")
                sha = str(art.get("sha256") or "")
                parts.append(
                    f"<tr><td><code>{_esc(path)}</code></td><td>{_esc(art.get('kind') or '')}</td>"
                    f"<td>{_esc(_fmt_bytes(art.get('size')))}</td>"
                    f"<td><code style='font-size:11px'>{_esc(sha[:32])}…</code></td></tr>"
                )
            if len(artifacts) > 60:
                parts.append(f"<tr><td colspan='4'>… 另有 {len(artifacts) - 60} 个产物</td></tr>")
            parts.append("</tbody></table>")

        # 复现命令
        parts.append("<h2>复现方式</h2>")
        parts.append("<p class='sub'>同一份输入 + 同一组参数，可复现本次结果：</p>")
        parts.append(f"<pre><code>{_esc(_repro_command(run))}</code></pre>")

        # 环境快照
        if params.include_env:
            try:
                from .snapshot import safe_env_vars  # 复用脱敏逻辑

                env = safe_env_vars()
            except Exception:  # noqa: BLE001
                env = {}
            if env:
                parts.append("<h2>环境快照（脱敏）</h2><table><tbody>")
                for key in sorted(env)[:60]:
                    parts.append(f"<tr><th style='width:220px'>{_esc(key)}</th><td><code>{_esc(env[key])}</code></td></tr>")
                parts.append("</tbody></table>")

        # 告警与错误
        warnings = [str(w) for w in (run.get("warnings") or []) if str(w).strip()]
        if warnings or run.get("error"):
            parts.append("<h2>需要关注</h2><ul>")
            if run.get("error"):
                parts.append(f"<li><b>错误：</b>{_esc(_redact(str(run['error'])))}</li>")
            for warn in warnings[:20]:
                parts.append(f"<li>{_esc(_redact(warn))}</li>")
            parts.append("</ul>")

        generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        parts.append(
            f'<div class="foot">由{PRODUCT_NAME}生成 · {_esc(generated)} · run_id '
            f'<code>{_esc(run_id)}</code> · 本文件自包含，可离线打开与打印存档</div>'
        )
        parts.append("</div>")

        doc = (
            "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
            f"<title>{_esc(title)}</title><style>{_css()}</style></head><body>"
            + "".join(parts)
            + "</body></html>"
        )
        out_path = ctx.out_dir() / "delivery.html"
        out_path.write_text(doc, encoding="utf-8")
        artifact = ctx.save_artifact(
            out_path,
            kind="report",
            meta={
                "run_id": run_id,
                "workflow": run.get("workflow"),
                "images_embedded": len(shots),
                "artifacts": len(artifacts),
                "sha256": _sha256(out_path),
            },
        )

        summary = {
            "run_id": run_id,
            "workflow": run.get("workflow"),
            "status": status,
            "client": params.client,
            "project": params.project,
            "classes": classes,
            "metrics": {k: metrics.get(k) for k in ("mAP50", "mAP50_95", "precision", "recall")
                        if isinstance(metrics.get(k), (int, float))},
            "steps": len(steps),
            "artifacts": len(artifacts),
            "images_embedded": len(shots),
            "html_bytes": out_path.stat().st_size,
            "html_sha256": _sha256(out_path),
        }
        ctx.info(
            f"交付包已生成：{out_path.name}（{_fmt_bytes(out_path.stat().st_size)}，"
            f"{len(shots)} 张样例图，{len(artifacts)} 个产物）"
        )
        return SkillResult(
            outputs={"html": artifact, "summary": summary},
            metrics={
                "html_bytes": summary["html_bytes"],
                "images_embedded": len(shots),
                "artifacts": len(artifacts),
            },
            message=(
                f"交付包：{run.get('workflow')} · {run_id} · "
                f"{_fmt_bytes(out_path.stat().st_size)}，样例图 {len(shots)} 张，产物 {len(artifacts)} 个"
            ),
        )


SKILLS = [DeliveryPackage]
