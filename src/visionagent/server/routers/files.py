"""文件与目录浏览 API（含路径穿越防护）。"""

from __future__ import annotations

import logging
import mimetypes
from typing import Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from ..state import ApiError, ServerState
from . import get_state

LOGGER = logging.getLogger(__name__)

router = APIRouter(tags=["files"])


@router.get("/files")
def get_file(
    path: str = Query("", description="相对允许根的路径，或允许根内的绝对路径"),
    root: str | None = Query(None, description="根标签：runs/data/home/extra1…"),
    download: bool = Query(False, description="强制以附件下载"),
    state: ServerState = Depends(get_state),
) -> FileResponse:
    """安全地返回文件：图片 inline，其他 attachment。"""
    if not (path or "").strip():
        raise ApiError("需要 path 参数（文件相对于 runs/data/home 的路径）", 400)
    label, resolved = state.resolve_path(path, root_label=root, must_exist=True)
    if resolved.is_dir():
        raise ApiError("这是一个目录，请使用 /api/fs 浏览", 400)
    if not resolved.is_file():
        raise ApiError("不是普通文件，拒绝读取", 400)

    media_type = mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
    is_image = media_type.startswith("image/")
    inline = is_image and not download
    headers = {
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "private, max-age=60",
        # 明确声明来源根，便于排障（不暴露绝对路径）
        "X-VA-Root": label,
    }
    return FileResponse(
        path=str(resolved),
        media_type=media_type,
        filename=resolved.name,
        content_disposition_type="inline" if inline else "attachment",
        headers=headers,
    )


@router.get("/fs")
def browse_fs(
    path: str = Query("", description="相对路径；留空表示根目录"),
    root: str | None = Query(None, description="根标签：runs/data/home/extra1…"),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    """目录浏览：默认从 data_dir 开始，供 UI 选择图片目录 / 文件。"""
    try:
        return state.fs_listing(path, root)
    except ApiError:
        raise
    except OSError as exc:  # pragma: no cover - 权限/IO 异常
        raise ApiError(f"浏览目录失败：{exc}", 500) from exc
