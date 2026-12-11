"""项目 API：一个项目管多个数据集 / 多个模型，按项目隔离。

    GET    /api/projects                       列表（含数据集/模型/运行计数）
    POST   /api/projects                       新建 {name, description, color}
    GET    /api/projects/{pid}                 详情 + 资产
    PATCH  /api/projects/{pid}                 改名/描述/归档
    DELETE /api/projects/{pid}?confirm=<name>  删除（需输入项目名确认）
    GET    /api/projects/{pid}/assets          数据集与模型
    POST   /api/projects/{pid}/assets          从本地路径导入 {type, name, source_path, copy}
    DELETE /api/projects/{pid}/assets/{type}/{name}
    GET    /api/projects/{pid}/runs            该项目下的运行
"""

from __future__ import annotations

import logging
import re
import zipfile
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ...server.state import ApiError, NotFound, ServerState
from . import get_state

# 可下载的权重文件后缀
WEIGHT_SUFFIXES = (".pt", ".onnx", ".engine", ".pth")

LOGGER = logging.getLogger(__name__)

router = APIRouter(prefix="/projects", tags=["projects"])


class ProjectBody(BaseModel):
    name: str = ""
    description: str = ""
    color: str = "#6366f1"


class ProjectPatch(BaseModel):
    name: str | None = None
    description: str | None = None
    color: str | None = None
    archived: bool | None = None


class AssetBody(BaseModel):
    type: Literal["dataset", "model"]
    name: str | None = None
    source_path: str = Field(..., description="本机绝对路径（目录或权重文件）")
    copy_files: bool = True
    note: str = ""


def _wrap(exc: Exception, code: int = 400) -> ApiError:
    return ApiError(str(exc), code)


@router.get("")
def list_projects(
    include_archived: bool = Query(True),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    try:
        items = state.projects.list(include_archived=include_archived)
    except Exception as exc:  # noqa: BLE001
        raise _wrap(exc, 500) from exc
    return {"projects": items, "count": len(items)}


@router.post("")
def create_project(body: ProjectBody, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    try:
        meta = state.projects.create(body.name, body.description, body.color)
    except ValueError as exc:
        raise ApiError(str(exc), 400) from exc
    except Exception as exc:  # noqa: BLE001
        raise _wrap(exc, 500) from exc
    LOGGER.info("创建项目 %s（%s）", meta.id, meta.name)
    return {"ok": True, "project": meta.model_dump(), "message": f"已创建项目 `{meta.name}`"}


@router.get("/{pid}")
def get_project(pid: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    try:
        meta = state.projects.get(pid)
        assets = state.projects.assets(pid)
    except FileNotFoundError as exc:
        raise NotFound(str(exc)) from exc
    except ValueError as exc:
        raise ApiError(str(exc), 400) from exc
    runs = state.list_runs(limit=200, project=pid)
    return {
        "project": meta.model_dump(),
        "assets": assets,
        "runs": runs[:20],
        "run_count": len(runs),
        "path": str(state.projects.project_dir(pid)),
    }


@router.patch("/{pid}")
def update_project(pid: str, body: ProjectPatch, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    try:
        meta = state.projects.update(
            pid, name=body.name, description=body.description,
            color=body.color, archived=body.archived,
        )
    except FileNotFoundError as exc:
        raise NotFound(str(exc)) from exc
    except ValueError as exc:
        raise ApiError(str(exc), 400) from exc
    return {"ok": True, "project": meta.model_dump()}


@router.delete("/{pid}")
def delete_project(
    pid: str,
    confirm: str = Query("", description="必须等于项目名，防误删"),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    try:
        meta = state.projects.get(pid)
    except FileNotFoundError as exc:
        raise NotFound(str(exc)) from exc
    if (confirm or "").strip() != meta.name:
        raise ApiError(f"请输入完整项目名 `{meta.name}` 确认删除", 400)
    out = state.projects.delete(pid)
    LOGGER.info("删除项目 %s", pid)
    return {
        **out,
        "message": f"已删除项目 `{meta.name}`（数据集/模型目录一并删除；运行记录保留）",
    }


@router.get("/{pid}/assets")
def list_assets(pid: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    try:
        return {"project": pid, **state.projects.assets(pid)}
    except FileNotFoundError as exc:
        raise NotFound(str(exc)) from exc


@router.post("/{pid}/assets")
def import_asset(pid: str, body: AssetBody, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    try:
        info = state.projects.import_asset(
            pid, body.type, body.source_path,
            name=body.name, copy=body.copy_files, note=body.note,
        )
    except FileNotFoundError as exc:
        raise NotFound(str(exc)) from exc
    except ValueError as exc:
        raise ApiError(str(exc), 400) from exc
    except OSError as exc:
        raise ApiError(f"复制失败：{exc}", 500) from exc
    LOGGER.info("项目 %s 导入 %s：%s", pid, body.type, info.name)
    return {
        "ok": True,
        "asset": info.model_dump(),
        "message": f"已导入{'数据集' if body.type == 'dataset' else '模型'} `{info.name}`"
                   f"（{info.files} 个文件，{info.size // 1024} KB）",
    }


@router.delete("/{pid}/assets/{kind}/{name}")
def delete_asset(
    pid: str, kind: str, name: str,
    purge: bool = Query(False, description="true 才真删；默认移到回收站"),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    if kind not in ("dataset", "model"):
        raise ApiError("type 只能是 dataset 或 model", 400)
    try:
        out = state.projects.delete_asset(pid, kind, name, purge=purge)
    except FileNotFoundError as exc:
        raise NotFound(str(exc)) from exc
    except ValueError as exc:
        raise ApiError(str(exc), 400) from exc
    return out


@router.get("/{pid}/assets/{kind}/{name}/download")
def download_asset(
    pid: str, kind: str, name: str,
    state: ServerState = Depends(get_state),
) -> FileResponse:
    """下载项目资产：模型直接给权重文件，多文件/目录打成 zip。"""
    if kind not in ("dataset", "model"):
        raise ApiError("type 只能是 dataset 或 model", 400)
    try:
        target = state.projects.asset_dir(pid, kind, name)
    except FileNotFoundError as exc:
        raise NotFound(str(exc)) from exc
    except ValueError as exc:
        raise ApiError(str(exc), 400) from exc

    if target.is_file():
        return FileResponse(str(target), filename=target.name)

    weights = sorted(p for p in target.rglob("*")
                     if p.is_file() and p.suffix.lower() in WEIGHT_SUFFIXES)
    if kind == "model" and len(weights) == 1:
        # 单个权重就按资产名给，别让用户下到一堆 best (1).pt
        src = weights[0]
        safe_name = re.sub(r'[<>:"/\\|?*]+', "-", name).strip() or src.stem
        return FileResponse(
            str(src),
            media_type="application/octet-stream",
            filename=f"{safe_name}{src.suffix.lower()}",
        )

    # 其余情况打包，保持目录结构
    cache = Path(state.config.cache_dir) / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    zip_path = cache / f"{kind}-{re.sub(r'[^A-Za-z0-9._-]+', '-', name)}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in sorted(target.rglob("*")):
            if not item.is_file():
                continue
            zf.write(item, item.relative_to(target).as_posix())
    return FileResponse(
        str(zip_path),
        media_type="application/zip",
        filename=f"{name}.zip",
    )


# --------------------------------------------------------------------------- #
# 回收站
# --------------------------------------------------------------------------- #
@router.get("/{pid}/trash")
def list_trash(pid: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    try:
        items = state.projects.list_trash(pid)
    except FileNotFoundError as exc:
        raise NotFound(str(exc)) from exc
    total = sum(i.get("size") or 0 for i in items)
    return {"items": items, "count": len(items), "size": total}


@router.post("/{pid}/trash/{trash_name}/restore")
def restore_trash(pid: str, trash_name: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    try:
        return state.projects.restore_trash(pid, trash_name)
    except FileNotFoundError as exc:
        raise NotFound(str(exc)) from exc
    except ValueError as exc:
        raise ApiError(str(exc), 400) from exc


@router.delete("/{pid}/trash/{trash_name}")
def purge_trash(pid: str, trash_name: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    try:
        return state.projects.purge_trash(pid, trash_name)
    except FileNotFoundError as exc:
        raise NotFound(str(exc)) from exc


@router.get("/{pid}/runs")
def project_runs(
    pid: str,
    limit: int = Query(50, ge=1, le=500),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    try:
        state.projects.get(pid)
    except FileNotFoundError as exc:
        raise NotFound(str(exc)) from exc
    runs = state.list_runs(limit=limit, project=pid)
    return {"project": pid, "runs": runs, "count": len(runs)}
