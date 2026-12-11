"""通用 API：健康检查、Skill 目录、工作流目录、Provider、Agent 规划。"""

from __future__ import annotations

import inspect
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Query, UploadFile
from pydantic import BaseModel, Field

from ... import __version__
from ...kernel.errors import InvalidInputError
from ..static_version import assets_stamp
from ..state import ApiError, NotFound, ServerState, jsonable
from . import get_state

LOGGER = logging.getLogger(__name__)

router = APIRouter(tags=["platform"])

MODEL_EXTS = {".pt", ".onnx", ".engine"}
MAX_MODEL_BYTES = 2 * 1024 * 1024 * 1024  # 单模型 2GB


def _model_repo_dir(state: ServerState) -> Path:
    """固定的模型库目录：<data_dir>/models（不跟项目目录混在一起）。"""
    return Path(state.config.data_dir) / "models"


# --------------------------------------------------------------------------- #
# 请求体
# --------------------------------------------------------------------------- #
class SkillRunBody(BaseModel):
    inputs: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    run_id: str | None = None
    project: str | None = None


class AgentPlanBody(BaseModel):
    text: str = ""
    provider: str | None = None


class WorkflowSaveBody(BaseModel):
    name: str = ""
    yaml: str = ""
    overwrite: bool = False


# --------------------------------------------------------------------------- #
# 示例参数：由 params_schema 推导一份可直接跑的默认值
# --------------------------------------------------------------------------- #
def _schema_sample(prop: dict[str, Any]) -> Any:
    if not isinstance(prop, dict):
        return None
    if "default" in prop:
        return prop["default"]
    if prop.get("enum"):
        return prop["enum"][0]
    if prop.get("anyOf"):
        for cand in prop["anyOf"]:
            if isinstance(cand, dict) and cand.get("type") not in (None, "null"):
                return _schema_sample(cand)
        return None
    ptype = prop.get("type")
    if isinstance(ptype, list):
        ptype = next((t for t in ptype if t != "null"), "string")
    if ptype == "boolean":
        return False
    if ptype == "integer":
        return 0
    if ptype == "number":
        return 0.0
    if ptype == "array":
        item = prop.get("items") if isinstance(prop.get("items"), dict) else {}
        sample = _schema_sample(item) if item else None
        return [sample] if sample is not None else []
    if ptype == "object":
        return {}
    return ""


def example_params(manifest: Any) -> dict[str, Any]:
    schema = getattr(manifest, "params_schema", None) or {}
    props = schema.get("properties") or {}
    defaults = getattr(manifest, "defaults", None) or {}
    out: dict[str, Any] = {}
    for name, prop in props.items():
        if name in defaults and defaults[name] is not None:
            out[name] = defaults[name]
        else:
            out[name] = _schema_sample(prop)
    return jsonable(out)


# --------------------------------------------------------------------------- #
# 健康检查
# --------------------------------------------------------------------------- #
@router.get("/health")
def health(state: ServerState = Depends(get_state)) -> dict[str, Any]:
    try:
        workflow_count = len(state.workflow_files())
    except OSError:
        workflow_count = 0
    return {
        "status": "ok",
        "version": __version__,
        # 前端用它判断自己加载的是不是最新脚本：和页面里的 ?v= 对不上就自动刷新
        "assets_v": assets_stamp(),
        "runs_dir": str(state.config.runs_dir),
        "skills": state.skill_count,
        "workflows": workflow_count,
        "load_errors": len(state.load_errors()),
        "uptime_s": round(max(0.0, time.time() - state.started_at), 1),
    }


# --------------------------------------------------------------------------- #
# Skill 目录
# --------------------------------------------------------------------------- #
@router.get("/skills")
def list_skills(
    reload: bool = Query(False, description="重新扫描 skills 目录"),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    if reload:
        state.reload_registry()
    registry = state.registry
    try:
        catalog = jsonable(list(registry.catalog()))
    except Exception as exc:  # noqa: BLE001 - 目录导出异常也不能 500
        LOGGER.exception("导出 skill 目录失败")
        catalog = []
        return {
            "skills": [],
            "count": 0,
            "categories": [],
            "load_errors": [{"package": "visionagent.skills", "error": f"目录导出失败：{exc}"}],
        }
    categories = sorted({str(s.get("category") or "misc") for s in catalog})
    return {
        "skills": catalog,
        "count": len(catalog),
        "categories": categories,
        "load_errors": state.load_errors(),
        "registry_error": state.registry_error,
    }


@router.get("/skills/{skill_id}")
def skill_detail(skill_id: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    try:
        skill = state.registry.get(skill_id)
    except InvalidInputError as exc:
        raise NotFound(str(exc)) from exc
    manifest = skill.manifest()
    data = jsonable(manifest.model_dump())
    try:
        available = bool(skill.available())
    except Exception:  # noqa: BLE001
        available = True
    data.update({
        "description": manifest.description,
        "summary": manifest.summary,
        "params_schema": manifest.params_schema,
        "example_params": example_params(manifest),
        "available": available,
        "missing": list(getattr(skill, "missing_dependencies", lambda: [])() or []),
        "inputs": {k: v.model_dump() for k, v in manifest.inputs.items()},
        "outputs": {k: v.model_dump() for k, v in manifest.outputs.items()},
        "can_run": True,
    })
    return data


@router.post("/skills/{skill_id}/run")
def run_skill(
    skill_id: str,
    body: SkillRunBody,
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    """单步执行：把一次 skill 调用包装成单步骤任务，复用运行管理。

    这是正式的「不走工作流、逐个技能推进」的入口，不是调试用的试跑：
    运行会记录 skill 字段，可在技能详情里查看历史执行并一键再执行。
    """
    try:
        skill = state.registry.get(skill_id)
    except InvalidInputError as exc:
        raise NotFound(str(exc)) from exc
    manifest = skill.manifest()
    try:
        missing = list(skill.missing_dependencies())
    except Exception:  # noqa: BLE001
        missing = []
    if missing:
        raise ApiError(
            f"skill `{skill_id}` 缺少依赖：{', '.join(missing)}，无法执行",
            400,
        )

    bound = {
        k: v for k, v in (body.inputs or {}).items()
        if v is not None and v != ""
    }
    unknown = sorted(set(bound) - set(manifest.inputs))
    if unknown:
        raise ApiError(
            f"未知输入：{', '.join(unknown)}（{skill_id} 只接受：{', '.join(manifest.inputs) or '无'}）",
            400,
        )
    missing_inputs = [k for k in manifest.required_inputs() if k not in bound]
    if missing_inputs:
        raise ApiError(
            f"缺少必需输入：{', '.join(missing_inputs)}",
            400,
            extra={"missing_inputs": missing_inputs},
        )
    try:
        skill.validate_params(body.params or {})
    except InvalidInputError as exc:
        raise ApiError(str(exc), 400) from exc

    from ..skill_run import build_single_skill_spec

    try:
        spec = build_single_skill_spec(skill, bound, body.params or {})
    except InvalidInputError as exc:
        raise ApiError(str(exc), 400) from exc
    state.compile_spec(spec)
    handle = state.start_run(spec, inputs=bound, params=body.params or {},
                             run_id=body.run_id,
                             project=(body.project or "").strip(),
                             skill=manifest.id)
    return {
        "ok": True,
        "kind": "skill",
        "skill": skill_id,
        "run_id": handle.run_id,
        "workflow": spec.name,
        "events_url": f"/api/runs/{handle.run_id}/events",
        "run_url": f"/api/runs/{handle.run_id}",
    }


# --------------------------------------------------------------------------- #
# 工作流目录
# --------------------------------------------------------------------------- #
@router.get("/workflows")
def list_workflows(state: ServerState = Depends(get_state)) -> dict[str, Any]:
    items = state.list_workflows()
    return {
        "workflows": items,
        "count": len(items),
        "valid_count": sum(1 for w in items if w.get("valid")),
    }


@router.get("/workflows/{name}")
def workflow_detail(name: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    return state.workflow_detail(name)


# --------------------------------------------------------------------------- #
# Agent 规划（agent 层未完成时降级 501）
# --------------------------------------------------------------------------- #
def _plan_result(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "model_dump"):
        try:
            return jsonable(value.model_dump())
        except Exception:  # noqa: BLE001
            return str(value)
    if isinstance(value, dict):
        return jsonable(value)
    if isinstance(value, (list, tuple)):
        return jsonable(value)
    return str(value)


@router.post("/workflows")
def save_workflow(body: WorkflowSaveBody, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    """保存工作流 YAML（助手生成的草案 / 手工粘贴）；会先做编译校验。"""
    import re

    from ...kernel.errors import VisionAgentError
    from ...workflow.install import install_workflow

    name = (body.name or "").strip()
    text = (body.yaml or "").strip()
    if not text:
        raise ApiError("yaml 不能为空", 400)
    if name and not re.match(r"^[a-z][a-z0-9_-]{1,40}$", name):
        raise ApiError("name 只能用小写字母/数字/_/-，且以字母开头（2~41 字符）", 400)

    try:
        out = install_workflow(
            text,
            state.workflows_dir,
            state.registry,
            name=name or None,
            on_conflict="overwrite" if body.overwrite else "error",
        )
    except VisionAgentError as exc:
        code = 409 if "已存在" in str(exc) else 400
        raise ApiError(str(exc), code) from exc
    except Exception as exc:  # noqa: BLE001
        raise ApiError(f"保存失败：{type(exc).__name__}: {exc}", 500) from exc

    LOGGER.info("保存工作流 %s -> %s", out["name"], out["path"])
    return {
        "ok": True,
        "name": out["name"],
        "path": out["path"],
        "message": f"已保存到 config/workflows/{out['name']}.yaml（{len(out['spec'].steps)} 步）",
    }


@router.delete("/workflows/{name}")
def delete_workflow(
    name: str,
    force: bool = Query(False, description="内置流程需要 force=true 才能删除"),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    """删除一个工作流文件（内置流程默认受保护）。"""
    return state.delete_workflow(name, force=force)


@router.post("/agent/plan")
async def agent_plan(body: AgentPlanBody, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    text = (body.text or "").strip()
    if not text:
        raise ApiError("text 不能为空（请描述你想要的视觉数据处理流程）", 400)
    provider = (body.provider or state.config.default_provider).strip()
    try:
        from ...agent import planner as planner_mod  # type: ignore[attr-defined]
    except ImportError as exc:
        raise ApiError(
            f"agent 层未安装：无法导入 visionagent.agent.planner（{exc}）",
            501,
            extra={
                "error": "agent_unavailable",
                "provider": provider,
                "hint": "agent 层（planner/reviewer）尚未完成；工作流仍可直接在「工作流」页运行。",
            },
        ) from exc
    except Exception as exc:  # noqa: BLE001 - agent 层导入期异常
        LOGGER.exception("导入 agent.planner 失败")
        raise ApiError(f"agent 层加载失败：{type(exc).__name__}: {exc}", 501) from exc

    fn = None
    for attr in ("plan", "plan_workflow", "plan_from_text", "generate"):
        fn = getattr(planner_mod, attr, None)
        if callable(fn):
            break
    if fn is None:
        raise ApiError(
            "agent 层未提供 planner.plan(text, provider=...)；当前模块无法生成工作流",
            501,
            extra={"error": "agent_unavailable", "provider": provider},
        )

    kwargs: dict[str, Any] = {}
    try:
        sig = inspect.signature(fn)
        if "provider_name" in sig.parameters:
            kwargs["provider_name"] = provider
        elif "provider" in sig.parameters:
            kwargs["provider"] = provider
        if "registry" in sig.parameters:
            kwargs["registry"] = state.registry
        if "config" in sig.parameters:
            kwargs["config"] = state.config
        from starlette.concurrency import run_in_threadpool

        result = await run_in_threadpool(fn, text, **kwargs)
    except TypeError:
        try:
            from starlette.concurrency import run_in_threadpool

            result = await run_in_threadpool(fn, text)
        except Exception as exc:  # noqa: BLE001
            raise ApiError(f"规划失败：{type(exc).__name__}: {exc}", 502) from exc
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("agent 规划失败")
        raise ApiError(f"规划失败：{type(exc).__name__}: {exc}", 502) from exc

    if inspect.isawaitable(result):
        try:
            result = await result
        except Exception as exc:  # noqa: BLE001
            raise ApiError(f"规划失败：{type(exc).__name__}: {exc}", 502) from exc

    return {
        "ok": True,
        "provider": provider,
        "plan": _plan_result(result),
    }


# --------------------------------------------------------------------------- #
# 模型库：固定目录上传与列表，避免在项目/运行目录里到处找权重
# --------------------------------------------------------------------------- #
def _safe_model_name(filename: str) -> str:
    raw = Path(str(filename or "")).name
    if not raw or raw.startswith("."):
        raise ApiError("模型文件名无效", 400)
    suffix = Path(raw).suffix.lower()
    if suffix not in MODEL_EXTS:
        raise ApiError("只支持 .pt / .onnx / .engine 模型文件", 400)
    stem = re.sub(r"[^\w.\-\u4e00-\u9fa5]", "-", Path(raw).stem).strip(".-")[:80]
    if not stem:
        raise ApiError("模型文件名无效", 400)
    return f"{stem}{suffix}"


def _unique_model_path(root: Path, filename: str) -> Path:
    target = root / filename
    if not target.exists():
        return target
    suffix = target.suffix
    stem = target.stem
    index = 2
    while (root / f"{stem}-{index}{suffix}").exists():
        index += 1
    return root / f"{stem}-{index}{suffix}"


def _disk_roots() -> list[dict[str, str]]:
    """整台电脑的起点：Windows 列盘符，其他系统是 /。"""
    roots: list[dict[str, str]] = []
    if os.name == "nt":
        drives = [f"{letter}:\\" for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ" if Path(f"{letter}:\\").exists()]
        for drive in drives:
            roots.append({"name": drive, "path": drive})
    roots.append({"name": "/", "path": "/"})
    return roots


def _safe_disk_path(raw: str) -> Path:
    """校验外部路径：绝对路径、无 ..、无 UNC、不跟随符号链接。"""
    text = (raw or "").strip().strip('"')
    if not text:
        raise ApiError("需要 path 参数", 400)
    if "\x00" in text:
        raise ApiError("路径包含非法字符", 400)
    normalized = text.replace("\\", "/")
    if normalized.startswith("//"):
        raise ApiError("拒绝访问 UNC 网络路径", 400)
    if ".." in Path(normalized).parts:
        raise ApiError("路径不能包含 ..", 400)
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise ApiError("请传绝对路径（例如 D:\\weights 或 C:\\models）", 400)
    if not path.exists():
        raise ApiError(f"路径不存在：{text}", 404)
    # 逐段拒绝符号链接，避免用链接跳出预期范围
    cursor = Path(path.anchor)
    for part in path.parts[1:]:
        cursor = cursor / part
        try:
            if cursor.is_symlink():
                raise ApiError(f"拒绝访问符号链接：{part}", 400)
        except OSError:
            continue
    return path


@router.get("/models/drives")
def list_drives() -> dict[str, Any]:
    """整盘浏览的入口：列出可用盘符。"""
    return {"roots": _disk_roots()}


@router.get("/models/browse")
def browse_disk(path: str = Query("", description="任意本机绝对路径；留空列盘符")) -> dict[str, Any]:
    """浏览整台电脑的目录（管理员），用于从任意位置导入模型。"""
    if not path.strip():
        return {"path": "", "parent": None, "dirs": _disk_roots(), "files": [], "mode": "drives"}
    target = _safe_disk_path(path)
    if not target.is_dir():
        raise ApiError(f"不是目录：{path}", 400)
    dirs: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    try:
        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except OSError as exc:
        raise ApiError(f"读取目录失败：{exc}", 403) from exc
    for entry in entries:
        try:
            if entry.is_symlink():
                continue
            if entry.is_dir():
                dirs.append({"name": entry.name, "path": str(entry)})
            elif entry.is_file() and entry.suffix.lower() in MODEL_EXTS:
                files.append({
                    "name": entry.name,
                    "path": str(entry),
                    "size": entry.stat().st_size,
                })
        except OSError:
            continue
    parent = str(target.parent) if target.parent != target else None
    return {
        "path": str(target),
        "parent": parent,
        "dirs": dirs,
        "files": files,
        "mode": "dir",
    }


@router.get("/models")
def list_models(
    project: str = Query("", description="带上这个项目的模型（项目模型也是可选权重）"),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    root = _model_repo_dir(state)
    models: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(path: Path, *, source: str, project_id: str = "", display: str = "") -> None:
        try:
            stat = path.stat()
        except OSError:
            return
        key = str(path.resolve()).lower()
        if key in seen:
            return
        seen.add(key)
        models.append({
            "name": path.name,
            "display": display or path.stem,
            "path": str(path.resolve()),
            "size": stat.st_size,
            "modified_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stat.st_mtime)),
            "source": source,
            "project": project_id,
        })

    if root.is_dir():
        for path in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not path.is_file() or path.suffix.lower() not in MODEL_EXTS:
                continue
            add(path, source="repo")

    # 项目模型：projects/<pid>/models/<资产名>/<权重文件>
    want = (project or "").strip()
    if want:
        # 资产接口会把「来自运行 X」回溯成工作流名，这里直接复用，避免两套逻辑
        try:
            known = {m["name"]: m for m in state.projects.assets(want).get("models", [])}
        except Exception:  # noqa: BLE001 - 项目刚建/读取失败时不影响模型列表
            known = {}
        try:
            proj_root = state.projects.project_dir(want) / "models"
        except Exception:  # noqa: BLE001 - 非法项目 id 不枚举
            proj_root = None
        if proj_root is not None and proj_root.is_dir():
            for asset in sorted(proj_root.iterdir(), key=lambda p: p.name):
                if not asset.is_dir():
                    continue
                # 资产卡片里记着产出它的工作流，选模型时能分清一堆 best.onnx
                workflow = str((known.get(asset.name) or {}).get("workflow") or "")
                for f in sorted(asset.rglob("*")):
                    if f.is_file() and f.suffix.lower() in MODEL_EXTS:
                        add(f, source="project", project_id=want,
                            display=asset.name if f.name == "best" + f.suffix else f"{asset.name}/{f.name}")
                        models[-1]["workflow"] = workflow

    return {"ok": True, "dir": str(root), "project": want,
            "models": models, "total": len(models)}


@router.post("/models/upload")
async def upload_model(
    file: UploadFile = File(..., description=".pt / .onnx / .engine 模型文件"),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    filename = _safe_model_name(file.filename or "")
    root = _model_repo_dir(state)
    root.mkdir(parents=True, exist_ok=True)
    target = _unique_model_path(root, filename)
    part = target.with_name(target.name + ".part")
    total = 0
    try:
        with open(part, "wb") as handle:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_MODEL_BYTES:
                    raise ApiError("模型文件超过 2GB 上限", 413)
                handle.write(chunk)
        if total == 0:
            raise ApiError("模型文件为空", 400)
        os.replace(part, target)
    finally:
        if part.exists():
            part.unlink(missing_ok=True)
    LOGGER.info("模型已上传：%s (%.1f MB)", target, total / 1024 / 1024)
    return {
        "ok": True,
        "model": {"name": target.name, "path": str(target.resolve()), "size": total},
        "message": f"已上传到模型库：{target.name}（{total / 1024 / 1024:.1f} MB）",
    }
