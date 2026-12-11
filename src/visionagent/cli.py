"""命令行入口：va <command>。"""

from __future__ import annotations

from .brand import PRODUCT_AUTHOR, PRODUCT_NAME

import argparse
import builtins
import json
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .kernel.config import load_config
from .kernel.contracts import Artifact
from .kernel.registry import SkillRegistry
from .workflow.executor import WorkflowRunner
from .workflow.spec import load_workflow


# --------------------------------------------------------------------------- #
# 辅助
# --------------------------------------------------------------------------- #
_CONSOLE_FALLBACK = {
    "✓": "[ok]", "✅": "[ok]", "✗": "[x]", "❌": "[x]",
    "⚠️": "[!]", "⚠": "[!]", "↺": "[cached]", "⊘": "[blocked]",
    "⛔": "[cancelled]", "→": "->",
}


def _print(*values: object, file=None, **kwargs: Any) -> None:
    stream = sys.stdout if file is None else file
    encoding = getattr(stream, "encoding", None)
    if encoding:
        adapted = []
        for value in values:
            text = str(value)
            try:
                text.encode(encoding)
            except UnicodeEncodeError:
                for glyph, fallback in _CONSOLE_FALLBACK.items():
                    try:
                        glyph.encode(encoding)
                    except UnicodeEncodeError:
                        text = text.replace(glyph, fallback)
                text = text.encode(encoding, errors="backslashreplace").decode(encoding)
            adapted.append(text)
        values = tuple(adapted)
    builtins.print(*values, file=stream, **kwargs)


def _output_json(value: Any, **kwargs: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, **kwargs)
    encoding = getattr(sys.stdout, "encoding", None)
    if encoding:
        try:
            text.encode(encoding)
        except UnicodeEncodeError:
            return json.dumps(value, ensure_ascii=True, **kwargs)
    return text


def _parse_kv(items: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"参数格式应为 key=value：{item!r}")
        k, v = item.split("=", 1)
        try:
            out[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            low = v.strip().lower()
            if low in ("true", "false"):
                out[k.strip()] = low == "true"
            elif low in ("null", "none"):
                out[k.strip()] = None
            else:
                try:
                    out[k.strip()] = int(v)
                except ValueError:
                    try:
                        out[k.strip()] = float(v)
                    except ValueError:
                        out[k.strip()] = v
    return out


def _resolve_workflow(target: str, cfg) -> Path:
    p = Path(target)
    if p.exists():
        return p
    for cand in (cfg.workflows_dir / target, cfg.workflows_dir / f"{target}.yaml",
                 cfg.workflows_dir / f"{target}.yml"):
        if cand.exists():
            return cand
    available = sorted(x.stem for x in Path(cfg.workflows_dir).glob("*.y*ml")) if Path(cfg.workflows_dir).exists() else []
    raise SystemExit(f"找不到工作流 {target!r}；可用：{', '.join(available) or '（无）'}")


def _fmt_size(n: Any) -> str:
    try:
        n = float(n)
    except (TypeError, ValueError):
        return "-"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


# --------------------------------------------------------------------------- #
# skills
# --------------------------------------------------------------------------- #
def cmd_skills(args, cfg) -> int:
    reg = SkillRegistry()
    if args.action == "list":
        cat = args.category
        rows = []
        for s in reg.all():
            m = s.manifest()
            if cat and m.category != cat:
                continue
            rows.append((m.category, m.id, m.name, "✓" if s.available() else "⚠", m.summary[:48]))
        _print(f"{'CATEGORY':<10} {'ID':<26} {'NAME':<22} {'OK':<3} SUMMARY")
        for r in rows:
            _print(f"{r[0]:<10} {r[1]:<26} {r[2]:<22} {r[3]:<3} {r[4]}")
        _print(f"\n共 {len(rows)} 个 skill。⚠ 表示缺少可选依赖，运行时会提示安装。")
        if reg.load_errors:
            _print("\n加载错误：")
            for e in reg.load_errors:
                _print(f"  - {e['package']}: {e['error']}")
        return 0
    if args.action == "show":
        skill_id = args.id or getattr(args, "id_pos", None)
        if skill_id:
            _print(reg.describe(skill_id))
            manifest = reg.get(skill_id).manifest()
            _print("\nJSON Schema：")
            _print(json.dumps(manifest.params_schema, ensure_ascii=False, indent=2))
        else:
            _print("需要 --id 或位置参数（va skills show autolabel.yolo）")
            return 2
        return 0
    if args.action == "validate":
        problems = reg.validate()
        if problems:
            _print("发现问题：")
            for p in problems:
                _print(f"  - {p}")
            return 1
        _print(f"OK：{len(reg)} 个 skill 全部合法")
        return 0
    if args.action == "json":
        _print(_output_json(reg.catalog(), indent=2))
        return 0
    return 2


# --------------------------------------------------------------------------- #
# workflows
# --------------------------------------------------------------------------- #
def cmd_workflows(args, cfg) -> int:
    wdir = Path(cfg.workflows_dir)
    if args.action in ("list", "validate"):
        files = sorted(list(wdir.glob("*.yaml")) + list(wdir.glob("*.yml"))) if wdir.exists() else []
        if args.action == "validate":
            files = [Path(args.path)] if args.path else files
            bad = 0
            for f in files:
                try:
                    spec = load_workflow(f)
                    reg = SkillRegistry()
                    runner = WorkflowRunner(reg, cfg)
                    compiled = runner.prepare(spec)[1]
                    _print(f"OK   {f.name}: {spec.name} · {len(spec.steps)} 步 · 顺序 {compiled.order}")
                    for w in compiled.warnings:
                        _print(f"     ⚠ {w}")
                except SystemExit:
                    raise
                except Exception as exc:
                    bad += 1
                    _print(f"FAIL {f.name}: {exc}")
            return 1 if bad else 0
        if not files:
            _print("（还没有工作流）")
            return 0
        _print(f"{'FILE':<34} {'NAME':<24} STEPS  TITLE")
        for f in files:
            try:
                spec = load_workflow(f)
                _print(f"{f.name:<34} {spec.name:<24} {len(spec.steps):<5}  {spec.title or spec.description[:40]}")
            except Exception as exc:
                _print(f"{f.name:<34} <非法> {exc}")
        return 0
    if args.action == "show":
        spec = load_workflow(_resolve_workflow(args.path, cfg))
        _print(f"# {spec.title or spec.name} ({spec.name} v{spec.version})")
        if spec.description:
            _print(spec.description)
        _print("\n输入：")
        for k, v in spec.inputs.items():
            _print(f"  - {k}（{v.type}{'，必需' if v.required else ''}）{v.description}")
        _print("\n步骤：")
        for s in spec.steps:
            extra = []
            if s.when:
                extra.append(f"when={s.when}")
            if s.foreach:
                extra.append(f"foreach={s.foreach.items}")
            if s.retry:
                extra.append(f"retry={s.retry.max_attempts}")
            _print(f"  {s.id:<18} {s.skill:<24} {' '.join(extra)}")
        return 0
    return 2


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def cmd_run(args, cfg) -> int:
    path = _resolve_workflow(args.workflow, cfg)
    spec = load_workflow(path)
    reg = SkillRegistry()
    runner = WorkflowRunner(reg, cfg)
    inputs = _parse_kv(args.input)
    params = _parse_kv(args.param)
    result = runner.run(
        spec, inputs=inputs, params=params,
        run_id=args.run_id, resume=args.resume,
        echo=not args.quiet,
        observer=None,
    )
    status_icon = {"succeeded": "✅", "failed": "❌", "cancelled": "⛔", "partial": "⚠️"}.get(result.status, "?")
    _print(f"\n{status_icon} {result.status}  run_id={result.run_id}  {result.duration_s:.1f}s")
    _print(f"   目录：{result.run_dir}")
    for step in result.steps:
        icon = {"succeeded": "✓", "cached": "↺", "skipped": "·", "failed": "✗",
                "blocked": "⊘", "cancelled": "⛔"}.get(step.status, "?")
        line = f"   {icon} {step.id:<20} {step.status:<10} {step.duration_s:>7.2f}s"
        if step.message:
            line += f"  {step.message[:50]}"
        _print(line)
        if step.error:
            _print(f"      ! {step.error.splitlines()[0][:160]}")
    if result.outputs:
        _print("\n输出：")
        for k, v in result.outputs.items():
            if isinstance(v, Artifact):
                _print(f"   {k}: {v.kind} {v.path} ({_fmt_size(v.size)})")
            elif isinstance(v, list):
                _print(f"   {k}: list[{len(v)}]")
            elif isinstance(v, dict):
                _print(f"   {k}: {json.dumps(v, ensure_ascii=False)[:120]}")
            else:
                _print(f"   {k}: {v}")
    for w in result.warnings:
        _print(f"   ⚠ {w}")
    if args.json:
        _print(_output_json(result.model_dump(), indent=2, default=str))
    return 0 if result.status in ("succeeded", "partial") else 1


# --------------------------------------------------------------------------- #
# deliver（交付包）
# --------------------------------------------------------------------------- #
def cmd_deliver(args, cfg) -> int:
    """把一次运行打成客户可验收的单文件 HTML 交付包。"""
    from .kernel.runner import run_skill_direct

    workdir = Path(args.out) if args.out else Path(cfg.runs_dir) / "_deliver"
    res = run_skill_direct(
        "log.delivery_package",
        inputs={"run": args.run_id, **({"dataset": args.dataset} if args.dataset else {})},
        params={
            "title": args.title or "",
            "client": args.client or "",
            "project": args.project or "",
            "author": args.author or PRODUCT_AUTHOR,
            "include_images": not args.no_images,
            "max_images": args.max_images,
            "note": args.note or "",
        },
        workdir=Path(workdir),
        config=cfg,
    )
    html_art = res.outputs["html"]
    target = Path(args.save) if args.save else html_art.abs_path()
    if args.save:
        import shutil

        shutil.copyfile(html_art.abs_path(), target)
    _print(f"✅ 交付包：{res.message}")
    _print(f"   文件：{target}")
    if args.json:
        _print(_output_json(res.outputs["summary"], indent=2))
    return 0


# --------------------------------------------------------------------------- #
# runs
# --------------------------------------------------------------------------- #
def cmd_runs(args, cfg) -> int:
    runs_dir = Path(cfg.runs_dir)
    if args.action == "list":
        recs = []
        if runs_dir.exists():
            for d in runs_dir.iterdir():
                f = d / "run.json"
                if f.is_file():
                    try:
                        recs.append(json.loads(f.read_text(encoding="utf-8")))
                    except Exception:
                        continue
        recs.sort(key=lambda r: r.get("started_at", ""), reverse=True)
        recs = recs[: args.limit]
        if not recs:
            _print("（还没有运行记录）")
            return 0
        _print(f"{'RUN_ID':<40} {'STATUS':<10} {'WORKFLOW':<22} STARTED")
        for r in recs:
            _print(f"{r.get('run_id', ''):<40} {r.get('status', ''):<10} "
                  f"{r.get('workflow', ''):<22} {r.get('started_at', '')[:19]}")
        return 0
    if args.action == "show":
        d = runs_dir / args.run_id
        f = d / "run.json"
        if not f.is_file():
            _print(f"找不到运行 {args.run_id}")
            return 1
        rec = json.loads(f.read_text(encoding="utf-8"))
        _print(_output_json(rec, indent=2)[:6000])
        return 0
    return 2


# --------------------------------------------------------------------------- #
# doctor
# --------------------------------------------------------------------------- #
def cmd_doctor(args, cfg) -> int:
    from .kernel.context import env_snapshot

    _print(f"{PRODUCT_NAME} v{__version__}")
    _print(f"home     : {cfg.home}")
    _print(f"runs_dir : {cfg.runs_dir}")
    _print(f"workflows: {cfg.workflows_dir}")
    _print(f"providers: {', '.join(cfg.providers) or '（未配置，使用 mock）'}")
    _print("\n环境：")
    for k, v in env_snapshot().items():
        _print(f"  {k:<14} {v}")
    reg = SkillRegistry()
    _print(f"\nskills：{len(reg)} 个")
    for e in reg.load_errors:
        _print(f"  ⚠ {e['package']}: {e['error']}")
    problems = reg.validate()
    if problems:
        _print("校验问题：")
        for p in problems:
            _print(f"  - {p}")
    return 1 if problems else 0


# --------------------------------------------------------------------------- #
# serve
# --------------------------------------------------------------------------- #
def cmd_serve(args, cfg) -> int:
    try:
        import uvicorn
    except ImportError:
        _print("需要安装 uvicorn：pip install uvicorn")
        return 1
    from .server.app import create_app

    app = create_app(cfg)
    _print(f"{PRODUCT_NAME} Console → http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


# --------------------------------------------------------------------------- #
# plan（Agent 入口）
# --------------------------------------------------------------------------- #
def cmd_plan(args, cfg) -> int:
    try:
        from .agent.planner import plan_workflow, save_plan
    except ImportError as exc:  # pragma: no cover
        _print(f"Agent 规划器不可用：{exc}")
        return 1
    result = plan_workflow(args.text, config=cfg, provider_name=args.provider,
                           max_attempts=args.attempts)
    if result.spec is None:
        _print("未能生成可校验的工作流：")
        for issue in result.issues:
            _print(f"  - {issue}")
        return 1
    _print(f"# provider={result.provider}  尝试 {result.attempts} 轮  "
          f"{'（模板降级）' if result.used_fallback else ''}")
    _print(result.yaml_text)
    if result.issues:
        _print("# 提示：")
        for issue in result.issues:
            _print(f"#   - {issue}")
    if args.save:
        save_plan(result, args.save)
        _print(f"\n已保存 → {args.save}")
        if args.run:
            spec = load_workflow(args.save)
            runner = WorkflowRunner(SkillRegistry(), cfg)
            run = runner.run(spec, inputs=_parse_kv(args.input), params=_parse_kv(args.param))
            _print(f"\n运行结果：{run.status}  run_id={run.run_id}")
            return 0 if run.status in ("succeeded", "partial") else 1
    return 0


# --------------------------------------------------------------------------- #
# providers（模型配置）
# --------------------------------------------------------------------------- #
def cmd_providers(args, cfg) -> int:
    from .kernel.config import save_provider, set_default_provider

    action = args.action
    if action == "list":
        names = list(cfg.providers)
        if cfg.default_provider not in names:
            names.append(cfg.default_provider)
        _print(f"{'NAME':<14} {'KIND':<10} {'MODEL':<22} {'KEY':<10} {'SOURCE':<8} DEFAULT")
        for name in sorted(names):
            try:
                p = cfg.provider(name)
            except Exception:
                _print(f"{name:<14} {'<invalid>':<10}")
                continue
            key = cfg.resolve_api_key(p)
            _print(f"{p.name:<14} {p.kind:<10} {(p.model or '—'):<22} "
                  f"{(cfg.mask_secret(key) or '—'):<10} {(cfg.key_source(p) or '—'):<8} "
                  f"{'✓' if p.name == cfg.default_provider else ''}")
        return 0

    if action == "test":
        from .agent.llm import build_client

        name = args.name or cfg.default_provider
        p = cfg.provider(name)
        if p.kind == "mock":
            _print(f"{p.name}: mock provider（无需密钥，不联网）")
            return 0
        if not cfg.resolve_api_key(p):
            _print(f"{p.name}: 未配置密钥（{p.api_key_env} 或控制台「模型」页填写）")
            return 1
        t0 = time.time()
        try:
            client = build_client(p, cfg.resolve_api_key(p))
            resp = client.chat("ping", max_tokens=16, temperature=0)
            _print(f"✓ {p.name} 连接正常 · {(time.time() - t0) * 1000:.0f}ms · model={resp.model} · reply={resp.text[:40]!r}")
            return 0
        except Exception as exc:  # noqa: BLE001
            _print(f"✗ {p.name} 连接失败：{type(exc).__name__}: {exc}")
            return 1

    if action == "models":
        import httpx

        name = args.name or cfg.default_provider
        p = cfg.provider(name)
        key = cfg.resolve_api_key(p)
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            with httpx.Client(timeout=15) as client:
                if p.kind == "ollama":
                    r = client.get(f"{p.base_url.rstrip('/')}/api/tags", headers=headers)
                    r.raise_for_status()
                    models = [m.get("name") for m in (r.json().get("models") or [])]
                else:
                    r = client.get(f"{p.base_url.rstrip('/')}/models", headers=headers)
                    r.raise_for_status()
                    data = r.json()
                    models = [m.get("id") for m in (data.get("data") or data.get("models") or [])]
        except Exception as exc:  # noqa: BLE001
            _print(f"拉取失败：{type(exc).__name__}: {exc}")
            return 1
        for m in sorted({m for m in models if m}):
            _print(m)
        return 0

    if action == "set-default":
        if not args.name:
            _print("需要指定 provider 名")
            return 2
        if args.name not in cfg.providers and args.name != "mock":
            _print(f"未知 provider：{args.name}")
            return 1
        set_default_provider(cfg.home, args.name)
        _print(f"默认 provider 已切换到 {args.name}")
        return 0

    if action == "set-key":
        if not args.name:
            _print("需要指定 provider 名")
            return 2
        p = cfg.provider(args.name)
        key = args.key
        if not key:
            import getpass

            key = getpass.getpass(f"输入 {args.name} 的 API Key（不回显）：").strip()
        if not key:
            _print("未提供密钥")
            return 2
        save_provider(cfg.home, p, key, set_default=False)
        _print(f"已保存 {args.name} 的密钥（config/local.yaml，已 gitignore）")
        return 0

    return 2


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="va", description=f"{PRODUCT_NAME}：工作流优先的视觉数据平台")
    p.add_argument("--home", help="平台根目录（默认当前目录或 VISIONAGENT_HOME）")
    p.add_argument("--version", action="version", version=f"visionagent {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sk = sub.add_parser("skills", help="skill 目录/详情/校验")
    sk.add_argument("action", choices=["list", "show", "validate", "json"])
    sk.add_argument("id", nargs="?", help="skill id（show 时可用位置参数或 --id）")
    sk.add_argument("--category")
    sk.set_defaults(func=cmd_skills)

    wf = sub.add_parser("workflows", help="工作流列表/详情/校验")
    wf.add_argument("action", choices=["list", "show", "validate"])
    wf.add_argument("path", nargs="?")
    wf.set_defaults(func=cmd_workflows)

    run = sub.add_parser("run", help="运行工作流")
    run.add_argument("workflow", help="工作流名（config/workflows 下）或 YAML 路径")
    run.add_argument("-i", "--input", action="append", help="输入 k=v（可多次）")
    run.add_argument("-p", "--param", action="append", help="参数 k=v（可多次）")
    run.add_argument("--run-id")
    run.add_argument("--resume", action="store_true", help="断点续跑（需配合 --run-id）")
    run.add_argument("--json", action="store_true")
    run.add_argument("-q", "--quiet", action="store_true")
    run.set_defaults(func=cmd_run)

    rs = sub.add_parser("runs", help="运行记录")
    rs.add_argument("action", choices=["list", "show"])
    rs.add_argument("run_id", nargs="?")
    rs.add_argument("--limit", type=int, default=20)
    rs.set_defaults(func=cmd_runs)

    dl = sub.add_parser("deliver", help="生成客户可验收的交付包（单文件 HTML）")
    dl.add_argument("run_id", help="run_id（runs 目录下的名字）或 run 目录绝对路径")
    dl.add_argument("--title", help="标题（默认「工作流 + run_id」）")
    dl.add_argument("--client", help="客户名称")
    dl.add_argument("--project", help="项目名称")
    dl.add_argument("--author", default="VisionAgent", help="交付方署名")
    dl.add_argument("--note", help="交付说明 / 结论，写在首页")
    dl.add_argument("--dataset", help="可选：数据集目录（补类别表与图片统计）")
    dl.add_argument("--max-images", type=int, default=12, help="最多内嵌多少张样例图")
    dl.add_argument("--no-images", action="store_true", help="不内嵌图片（体积更小）")
    dl.add_argument("--save", help="另存到指定路径（默认在运行目录里）")
    dl.add_argument("--out", help="工作目录（默认 runs/_deliver）")
    dl.add_argument("--json", action="store_true", help="额外打印摘要 JSON")
    dl.set_defaults(func=cmd_deliver)

    sv = sub.add_parser("serve", help="启动 Web 控制台")
    sv.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    sv.add_argument("--port", type=int, default=8770)
    sv.set_defaults(func=cmd_serve)

    dr = sub.add_parser("doctor", help="环境自检")
    dr.set_defaults(func=cmd_doctor)

    pv = sub.add_parser("providers", help="模型配置：查看/测试/设默认/写密钥")
    pv.add_argument("action", choices=["list", "test", "models", "set-default", "set-key"])
    pv.add_argument("name", nargs="?", help="provider 名（如 example / deepseek / mock）")
    pv.add_argument("--key", help="API Key（不传会交互式输入，避免留在命令历史里）")
    pv.set_defaults(func=cmd_providers)

    pl = sub.add_parser("plan", help="自然语言 → 工作流草案（Agent）")
    pl.add_argument("text", help="需求描述，例如：用已有 YOLO 模型给图片打预标注并出报告")
    pl.add_argument("--provider", help="LLM provider 名（默认用平台的 default_provider）")
    pl.add_argument("--attempts", type=int, default=3, help="生成失败后的修复轮数")
    pl.add_argument("--save", help="把生成的 YAML 保存到该路径")
    pl.add_argument("--run", action="store_true", help="保存后立即运行（需同时 --save）")
    pl.add_argument("-i", "--input", action="append", help="运行时的输入 k=v")
    pl.add_argument("-p", "--param", action="append", help="运行时的参数 k=v")
    pl.set_defaults(func=cmd_plan)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(home=args.home)
    cfg.ensure_dirs()
    try:
        return int(args.func(args, cfg) or 0)
    except KeyboardInterrupt:
        _print("\n已中断")
        return 130


if __name__ == "__main__":
    sys.exit(main())
