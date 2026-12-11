"""运行相关 API：提交、列表、详情、事件（长轮询）、取消、删除、产物。"""

from __future__ import annotations

from ...brand import PRODUCT_AUTHOR

import asyncio
import json
import logging
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ..state import ApiError, NotFound, ServerState
from . import get_state

LOGGER = logging.getLogger(__name__)

router = APIRouter(prefix="/runs", tags=["runs"])


class StartRunBody(BaseModel):
    workflow: str = Field(..., description="工作流名（config/workflows 下）或 YAML 文本")
    inputs: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    run_id: str | None = None
    project: str | None = Field(None, description="归属项目 id（可空 = 平台级）")


@router.post("")
def start_run(body: StartRunBody, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    """解析工作流 → 校验输入/参数/编译 → 后台线程执行，立即返回 run_id。"""
    spec = state.resolve_workflow(body.workflow)
    project = (body.project or "").strip()
    # 输入校验：缺必填 / 未知输入都会抛 InvalidInputError（→400，中文并含字段名）
    inputs = state.config.validate_inputs(spec.inputs, body.inputs or {})
    state.validate_params(spec, body.params or {})
    state.compile_spec(spec)
    handle = state.start_run(spec, inputs=inputs, params=body.params or {},
                              run_id=body.run_id, project=project)
    return {
        "ok": True,
        "run_id": handle.run_id,
        "workflow": spec.name,
        "title": spec.title or spec.name,
        "project": project,
        "status": "pending",
        "run_url": f"/api/runs/{handle.run_id}",
        "events_url": f"/api/runs/{handle.run_id}/events",
    }


_PATH_PORT_TYPES = frozenset({"image", "image_dir", "label_set", "dataset", "file", "dir"})


def _check_path_inputs(ports: dict[str, Any], inputs: dict[str, Any]) -> None:
    """只对路径型端口校验磁盘路径是否存在，避免误拦普通文本/模型名输入。"""
    for key, value in inputs.items():
        if not isinstance(value, str) or not value:
            continue
        port = ports.get(key)
        ptype = getattr(port, "type", "") if port is not None else ""
        if ptype in _PATH_PORT_TYPES:
            if not Path(value).exists():
                raise ApiError(f"输入 `{key}` 指向的路径已不存在：{value}", 400)
        elif ptype == "model":
            # 只有明确像本机路径（含路径分隔符或盘符）时才要求文件存在；hub 名/vlm-4b 放行
            if ("/" in value or "\\" in value or ":" in value) and not Path(value).exists():
                raise ApiError(f"输入 `{key}` 指向的路径已不存在：{value}", 400)


@router.post("/{run_id}/rerun")
def rerun_run(run_id: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    """按历史运行的工作流 + 输入 + 参数再跑一次（不覆盖原运行）。"""
    detail = state.run_detail(run_id)
    workflow = str(detail.get("workflow") or "").strip()
    skill_id = str(detail.get("skill") or "").strip()
    inputs = dict(detail.get("inputs") or {})
    project = str(detail.get("project") or "").strip()
    params = dict(detail.get("params") or {})

    if skill_id:
        # 单步执行的任务是临时构造的，不落 config/workflows，需要现场重建
        from ..skill_run import build_single_skill_spec

        try:
            skill = state.registry.get(skill_id)
        except Exception as exc:  # noqa: BLE001
            raise ApiError(f"找不到技能 {skill_id}，无法再执行：{exc}", 400) from exc
        _check_path_inputs(skill.manifest().inputs, inputs)
        try:
            spec = build_single_skill_spec(skill, inputs, params)
        except Exception as exc:  # noqa: BLE001
            raise ApiError(f"重建单步执行失败：{exc}", 400) from exc
        state.compile_spec(spec)
        handle = state.start_run(spec, inputs=inputs, params=params,
                                 project=project, skill=skill_id)
        return {
            "ok": True,
            "kind": "skill",
            "run_id": handle.run_id,
            "source_run_id": run_id,
            "skill": skill_id,
            "workflow": spec.name,
            "title": spec.title or spec.name,
            "project": project,
            "status": "pending",
            "run_url": f"/api/runs/{handle.run_id}",
            "events_url": f"/api/runs/{handle.run_id}/events",
        }

    if not workflow:
        raise ApiError(f"运行 {run_id} 没有记录工作流名，无法再运行", 400)
    try:
        spec = state.resolve_workflow(workflow)
    except NotFound as exc:
        raise ApiError(
            f"这次运行用的是助手临时编排的「{workflow}」，生成它时还没存进工作流库，所以没法直接重跑。"
            "现在助手编排的管线会自动存进工作流库；这一次可以用同样的话再让它跑一遍，"
            "或到「工作流」页选一个已有流程。",
            400,
        ) from exc
    _check_path_inputs(spec.inputs, inputs)
    resolved = state.config.validate_inputs(spec.inputs, inputs)
    state.validate_params(spec, params)
    state.compile_spec(spec)
    handle = state.start_run(spec, inputs=resolved, params=params, project=project)
    return {
        "ok": True,
        "run_id": handle.run_id,
        "source_run_id": run_id,
        "workflow": spec.name,
        "title": spec.title or spec.name,
        "project": project,
        "status": "pending",
        "run_url": f"/api/runs/{handle.run_id}",
        "events_url": f"/api/runs/{handle.run_id}/events",
    }


@router.get("")
def list_runs(
    limit: int = Query(50, ge=1, le=500),
    project: str = Query("", description="只看某个项目的运行；空 = 全部"),
    offset: int = Query(0, ge=0, description="从第几条运行开始读取"),
    delivery_only: bool = Query(False, description="只列出已生成交付包的运行"),
    skill: str = Query("", description="只看某个 skill 的单步执行"),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    runs = state.list_runs(limit, project=project or None, offset=offset,
                           delivery_only=delivery_only, skill=skill or None)
    return {"runs": runs, "count": len(runs), "limit": limit, "project": project, "skill": skill}


@router.get("/{run_id}")
def run_detail(run_id: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    return state.run_detail(run_id)


@router.get("/{run_id}/events")
async def run_events(
    run_id: str,
    since: int = Query(0, ge=0, description="只返回 seq > since 的事件"),
    timeout_s: float = Query(0.0, description="长轮询秒数，0 立即返回，最多 15"),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    timeout = max(0.0, min(float(timeout_s or 0.0), 15.0))
    # 文件读取 + Condition 等待放到线程池，避免阻塞事件循环
    return await run_in_threadpool(state.wait_events, run_id, since, timeout)


@router.get("/{run_id}/stream")
async def stream_run_events(
    run_id: str,
    since: int = Query(0, ge=0, description="只推送 seq > since 的事件"),
    state: ServerState = Depends(get_state),
) -> StreamingResponse:
    """SSE 实时事件流：前端 EventSource 订阅，自动发送增量事件直到运行结束。"""
    # 先校验运行存在，不存在时返回标准 404
    state.run_detail(run_id)

    async def _gen():
        cursor = int(since or 0)
        while True:
            try:
                batch = await run_in_threadpool(state.wait_events, run_id, cursor, 8.0)
            except asyncio.CancelledError:
                break
            except Exception as exc:  # noqa: BLE001
                err_payload = json.dumps({"error": str(exc)}, ensure_ascii=False)
                yield f"event: error\ndata: {err_payload}\n\n"
                break
            events = batch.get("events") or []
            for ev in events:
                seq = int(ev.get("seq") or 0)
                if seq > cursor:
                    cursor = seq
                payload = json.dumps(ev, ensure_ascii=False, default=str)
                yield f"id: {cursor}\nevent: message\ndata: {payload}\n\n"
            if not batch.get("live") or batch.get("run_status") in ("succeeded", "failed", "cancelled", "partial"):
                done_payload = json.dumps(
                    {"done": True, "status": batch.get("run_status"), "last_seq": cursor},
                    ensure_ascii=False,
                )
                yield f"event: done\ndata: {done_payload}\n\n"
                break
            if not events:
                yield ": keepalive\n\n"

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/{run_id}/cancel")
def cancel_run(run_id: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    return state.cancel_run(run_id)


@router.delete("")
def purge_runs(
    project: str = Query("", description="只删这个项目的；空 = 全部项目"),
    before: str = Query("", description="只删开始时间早于它的运行，如 2026-12-01"),
    status: str = Query("", description="只删这些状态，逗号分隔；空 = 所有已结束的"),
    dry_run: bool = Query(False, description="只统计不删除，用于先看会删多少"),
    confirm: str = Query("", description="真正删除时必须传 purge，防止误调用"),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    """批量清理已结束的运行（正在跑的永远保留）。"""
    if not dry_run and (confirm or "") != "purge":
        raise ApiError("批量删除需要二次确认：请传 confirm=purge", 400)
    statuses = [s.strip() for s in (status or "").split(",") if s.strip()]
    return state.purge_runs(project=project, before=before, statuses=statuses, dry_run=dry_run)


@router.delete("/{run_id}")
def delete_run(
    run_id: str,
    confirm: str = Query("", description="必须等于 run_id，防止误删"),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    return state.delete_run(run_id, confirm)


@router.get("/{run_id}/artifacts")
def list_artifacts(run_id: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    return state.artifacts(run_id)


# --------------------------------------------------------------------------- #
# 交付包（客户可验收的单文件 HTML）
# --------------------------------------------------------------------------- #
class DeliverableBody(BaseModel):
    title: str = ""
    client: str = ""
    project: str = ""
    note: str = ""
    author: str = PRODUCT_AUTHOR
    include_images: bool = True
    max_images: int = Field(12, ge=0, le=18)


@router.post("/{run_id}/deliverable")
def make_deliverable(
    run_id: str, body: DeliverableBody, state: ServerState = Depends(get_state)
) -> dict[str, Any]:
    """把一次运行汇总成交付包，返回可下载链接。"""
    from ...kernel.runner import run_skill_direct

    run_dir = state.run_dir_for(run_id)
    if not (run_dir / "run.json").is_file():
        raise NotFound(f"找不到运行 {run_id}")

    out_dir = run_dir / "deliverable"
    try:
        res = run_skill_direct(
            "log.delivery_package",
            inputs={"run": str(run_dir)},
            params={
                "title": body.title,
                "client": body.client,
                "project": body.project,
                "note": body.note,
                "author": body.author,
                "include_images": body.include_images,
                "max_images": body.max_images,
            },
            workdir=out_dir,
            config=state.config,
            registry=state.registry,
        )
    except Exception as exc:  # noqa: BLE001
        raise ApiError(f"生成交付包失败：{exc}", 500) from exc

    html_art = res.outputs["html"]
    target = out_dir / "delivery.html"
    temporary: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        html = html_art.abs_path().read_bytes()
        with tempfile.NamedTemporaryFile(dir=out_dir, prefix=".delivery-", suffix=".tmp", delete=False) as staged:
            temporary = Path(staged.name)
            staged.write(html)
        temporary.replace(target)
    except OSError as exc:
        raise ApiError(f"写入交付包失败：{exc}", 500) from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    summary = res.outputs.get("summary") or {}
    return {
        "ok": True,
        "run_id": run_id,
        "url": f"/api/runs/{run_id}/deliverable.html",
        "size": len(html),
        "summary": summary,
        "message": res.message,
    }


@router.get("/{run_id}/deliverable.html")
def get_deliverable(run_id: str, state: ServerState = Depends(get_state)) -> FileResponse:
    path = state.run_dir_for(run_id) / "deliverable" / "delivery.html"
    if not path.is_file():
        raise NotFound(f"{run_id} 还没有生成交付包（先调用 POST /api/runs/{run_id}/deliverable）")
    return FileResponse(
        str(path),
        media_type="text/html; charset=utf-8",
        filename=f"delivery-{run_id}.html",
        headers={"Cache-Control": "no-cache"},
    )
