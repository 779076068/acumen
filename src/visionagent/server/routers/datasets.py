"""数据集与标注 API（初版：YOLO 目标检测）。

目录约定（项目内隔离）：
    projects/<pid>/datasets/<ds>/
        images/           原图
        labels/           YOLO txt（class cx cy w h，归一化）
        classes.txt       类别名，一行一个
        asset.json        统计信息

接口：
    POST   /api/projects/{pid}/datasets                      新建空数据集
    GET    /api/projects/{pid}/datasets/{ds}                 概况（图片/标注/类别）
    DELETE /api/projects/{pid}/datasets/{ds}                 删除数据集
    POST   /api/projects/{pid}/datasets/{ds}/upload           上传图片或 zip
    GET    /api/projects/{pid}/datasets/{ds}/images           列表（分页 + 过滤）
    GET    /api/projects/{pid}/datasets/{ds}/images/{name}    原图
    GET    /api/projects/{pid}/datasets/{ds}/labels/{name}    读标注
    PUT    /api/projects/{pid}/datasets/{ds}/labels/{name}    存标注
    GET    /api/projects/{pid}/datasets/{ds}/classes          类别
    PUT    /api/projects/{pid}/datasets/{ds}/classes          保存类别
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ...server.state import ApiError, NotFound, ServerState
from ..dataset_files import iter_images, iter_rel_files, label_path_for, root_duplicates
from . import get_state

LOGGER = logging.getLogger(__name__)

router = APIRouter(tags=["datasets"])

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MAX_FILE_BYTES = 40 * 1024 * 1024          # 单文件 40MB
MAX_UPLOAD_BYTES = 600 * 1024 * 1024       # 单次 600MB
MAX_ZIP_EXTRACTED_BYTES = 2 * 1024 * 1024 * 1024  # Zip 解压总大小上限 2GB（防 Zip 炸弹）
MAX_IMAGES = 20000
NAME_RE = re.compile(r"^[A-Za-z0-9\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff._-]{0,63}$")


class DatasetBody(BaseModel):
    name: str = ""


class ClassesBody(BaseModel):
    classes: list[str] = Field(default_factory=list)


class BoxModel(BaseModel):
    cls: int = Field(0, ge=0, le=9999)
    cx: float = Field(..., ge=0, le=1)
    cy: float = Field(..., ge=0, le=1)
    w: float = Field(..., gt=0, le=1)
    h: float = Field(..., gt=0, le=1)


class LabelsBody(BaseModel):
    boxes: list[BoxModel] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# 路径与工具
# --------------------------------------------------------------------------- #
def _dataset_dir(state: ServerState, pid: str, ds: str) -> Path:
    if not NAME_RE.match(ds or ""):
        raise ApiError("数据集名只能用中英文、数字、点、下划线、短横线", 400)
    try:
        base = state.projects.project_dir(pid)
    except ValueError as exc:
        raise ApiError(str(exc), 400) from exc
    if not base.exists():
        raise NotFound(f"项目不存在：{pid}")
    path = base / "datasets" / ds
    if not path.exists():
        raise NotFound(f"数据集不存在：{ds}")
    return path


def _ensure_structure(path: Path) -> None:
    (path / "images").mkdir(parents=True, exist_ok=True)
    (path / "labels").mkdir(parents=True, exist_ok=True)
    classes = path / "classes.txt"
    if not classes.exists():
        classes.write_text("", encoding="utf-8")


def _read_classes(path: Path) -> list[str]:
    f = path / "classes.txt"
    if not f.is_file():
        return []
    return [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_json(path: Path, data: dict[str, Any]) -> None:
    (path / "asset.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _image_name(name: str) -> str:
    """校验并规范化「图片相对路径」。

    支持 `train/x.jpg` 这种子目录写法（划分后的数据集就是这个结构），
    但禁止 `..`、绝对路径和隐藏文件，避免越权读写。
    """
    raw = str(name or "").replace("\\", "/").strip()
    if not raw or raw.startswith("/") or ":" in raw:
        raise ApiError(f"不支持的图片路径：{name}", 400)
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ApiError(f"不支持的图片路径：{name}", 400)
    base = parts[-1]
    if base.startswith(".") or Path(base).suffix.lower() not in IMAGE_EXTS:
        raise ApiError(f"不支持的图片：{name}", 400)
    if len("/".join(parts)) > 300:
        raise ApiError("文件名过长", 400)
    return "/".join(parts)


def _label_rel(name: str) -> str:
    """图片相对路径 → 标签相对路径（同一层，扩展名换 .txt）。"""
    safe = _image_name(name)
    return str(Path(safe).with_suffix(".txt")).replace("\\", "/")


def _label_name(name: str) -> str:
    """校验「标签相对路径」（`train/x.txt` 或 `x.txt`），禁止越权。"""
    raw = str(name or "").replace("\\", "/").strip()
    if not raw or raw.startswith("/") or ":" in raw:
        raise ApiError(f"不支持的标签路径：{name}", 400)
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ApiError(f"不支持的标签路径：{name}", 400)
    if Path(parts[-1]).suffix.lower() != ".txt":
        raise ApiError(f"标签必须是 .txt：{name}", 400)
    return "/".join(parts)


def _label_path(ds_dir: Path, name: str) -> Path:
    """标签文件路径。

    `name` 既可能是 `train/x.txt`（直接给标签相对路径），
    也可能是 `train/x.jpg`（按图片找标签），两种都支持。
    """
    labels_dir = ds_dir / "labels"
    raw = str(name or "").replace("\\", "/").strip()
    if Path(raw).suffix.lower() == ".txt":
        return labels_dir / _label_name(raw)
    image_rel = _image_name(raw)
    nested = labels_dir / _label_rel(image_rel)
    if nested.is_file():
        return nested
    # 兼容历史扁平数据：labels/x.txt
    flat = labels_dir / f"{Path(image_rel).stem}.txt"
    return flat if flat.is_file() else nested


def _clamp_box(b: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """把框夹进 [0,1]（YOLO 训练不接受越界框）。返回 (box, 是否被修正)。"""
    eps = 1e-6
    w = min(1.0, max(eps, float(b["w"])))
    h = min(1.0, max(eps, float(b["h"])))
    cx = float(b["cx"])
    cy = float(b["cy"])
    ncx = min(1 - w / 2, max(w / 2, cx))
    ncy = min(1 - h / 2, max(h / 2, cy))
    out = {"cls": int(b["cls"]), "cx": ncx, "cy": ncy, "w": w, "h": h}
    changed = any(abs(x - y) > 1e-9 for x, y in ((ncx, cx), (ncy, cy), (w, b["w"]), (h, b["h"])))
    return out, changed


def _parse_yolo(text: str) -> list[dict[str, float]]:
    boxes: list[dict[str, float]] = []
    for line in (text or "").splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(x) for x in parts[1:5])
        except ValueError:
            continue
        if w <= 0 or h <= 0:
            continue
        box, _ = _clamp_box({"cls": cls, "cx": cx, "cy": cy, "w": w, "h": h})
        boxes.append(box)
    return boxes


def _dump_yolo(boxes: list[dict[str, Any]]) -> str:
    lines = []
    for b in boxes:
        lines.append(
            f"{int(b['cls'])} {float(b['cx']):.6f} {float(b['cy']):.6f} "
            f"{float(b['w']):.6f} {float(b['h']):.6f}"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def _stats(ds_dir: Path) -> dict[str, Any]:
    """统计数据集：图片/标注/框数。

    支持嵌套结构（划分后的 images/train 等），标签按相对路径配对，
    不会因为划分就把数量算成 0。
    """
    images_dir = ds_dir / "images"
    labels_dir = ds_dir / "labels"
    pairs = iter_images(images_dir)
    labeled = 0
    boxes_total = 0
    for rel, _abs in pairs:
        lp = label_path_for(images_dir, labels_dir, rel)
        if lp.is_file() and lp.stat().st_size > 0:
            labeled += 1
            boxes_total += len(_parse_yolo(lp.read_text(encoding="utf-8")))
    classes = _read_classes(ds_dir)
    dupes = root_duplicates(images_dir)
    return {
        "name": ds_dir.name,
        "path": str(ds_dir),
        "images": len(pairs),
        "labeled": labeled,
        "unlabeled": len(pairs) - labeled,
        "boxes": boxes_total,
        "classes": classes,
        # 划分后如果原图还留在 images/ 根下，这些是冗余副本（同一张图占两倍磁盘）
        "duplicates": len(dupes),
        "splits": sorted({rel.parts[0] for rel, _ in pairs if len(rel.parts) > 1}),
    }


# --------------------------------------------------------------------------- #
# 数据集：修改前快照 = 版本管理
# --------------------------------------------------------------------------- #
VERSION_RE = re.compile(r"^(?P<base>.+?)-(?:v)?(?P<num>\d+)$")


def _family(name: str) -> tuple[str, int]:
    """把 `foo-v3` / `foo-3` 解析成 (foo, 3)；没有版本号视为 (name, 1)。"""
    m = VERSION_RE.match(name)
    if m:
        return m.group("base"), int(m.group("num"))
    return name, 1


def _version_dirs(ds_dir: Path) -> list[Path]:
    """同族的全部版本目录（按版本号排序）。"""
    base, _ = _family(ds_dir.name)
    root = ds_dir.parent
    found: list[tuple[int, Path]] = []
    if not root.is_dir():
        return [ds_dir]
    for child in root.iterdir():
        if not child.is_dir():
            continue
        child_base, num = _family(child.name)
        if child_base == base:
            found.append((num, child))
    found.sort(key=lambda item: item[0])
    return [p for _, p in found] or [ds_dir]


def _link_or_copy(src: Path, dst: Path) -> None:
    """图片用硬链接（几乎不占空间），失败回退复制。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if dst.exists():
            dst.unlink()
        os.link(src, dst)
        return
    except OSError:
        pass
    shutil.copy2(src, dst)


def _copy_file(src: Path, dst: Path) -> None:
    """复制文件并自动建父目录（嵌套结构下 labels/train/ 可能还不存在）。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _snapshot(ds_dir: Path, reason: str) -> dict[str, Any]:
    """把当前数据集复制成一个新版本目录。

    图片用硬链接（不额外占用磁盘），标签/类别/meta 用真实复制，
    这样后续修改或删除图片不会影响历史版本。

    递归复制：跑过 `dataset.split` 的数据集有 images/train、images/val
    子目录，只取一层会做出一个空版本。
    """
    base, _ = _family(ds_dir.name)
    versions = _version_dirs(ds_dir)
    next_num = max((_family(p.name)[1] for p in versions), default=1) + 1
    root = ds_dir.parent
    target = root / f"{base}-v{next_num}"
    while target.exists():
        next_num += 1
        target = root / f"{base}-v{next_num}"
    _ensure_structure(target)
    for sub, linker in (("images", _link_or_copy), ("labels", _copy_file)):
        src_dir = ds_dir / sub
        if not src_dir.is_dir():
            continue
        for rel in iter_rel_files(src_dir):
            linker(src_dir / rel, target / sub / rel)
    for name in ("classes.txt", "data.yaml", "meta.json", "split.json"):
        src = ds_dir / name
        if src.is_file():
            shutil.copy2(src, target / name)
    info = _stats(target)
    info["created_at"] = _now()
    info["snapshot_of"] = ds_dir.name
    info["reason"] = reason
    _write_json(target, info)
    LOGGER.info("数据集快照 %s → %s（%s）", ds_dir.name, target.name, reason)
    return info


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SnapshotBody(BaseModel):
    reason: str = Field("手动快照", description="快照原因，会写进 meta.json")


class VersionBody(BaseModel):
    from_name: str | None = Field(None, description="以哪个版本为内容创建新版本；空 = 当前数据集")
    reason: str = Field("回滚到历史版本", description="创建原因")


class AppendBody(BaseModel):
    source: str = Field(..., description="图片目录或单张图片的绝对路径")
    labels: str | None = Field(None, description="可选：标签目录（按文件名主干匹配 .txt）")
    snapshot: bool = Field(True, description="修改前是否自动快照当前版本")
    link: bool = Field(True, description="尽量用硬链接，省磁盘")


class DeleteImagesBody(BaseModel):
    files: list[str] = Field(default_factory=list, description="要删除的图片文件名（images/ 下的名字）")
    snapshot: bool = Field(True, description="修改前是否自动快照当前版本")


@router.get("/projects/{pid}/datasets/{ds}/versions")
def list_versions(pid: str, ds: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    """同族版本列表：每次修改前都会自动留一份，可随时回滚。"""
    ds_dir = _dataset_dir(state, pid, ds)
    items: list[dict[str, Any]] = []
    for path in _version_dirs(ds_dir):
        try:
            info = _stats(path)
        except OSError:
            continue
        items.append({
            "name": path.name,
            "path": str(path),
            "version": _family(path.name)[1],
            "images": info["images"],
            "labeled": info["labeled"],
            "classes": len(info["classes"]),
            "current": path.resolve() == ds_dir.resolve(),
        })
    base, _ = _family(ds_dir.name)
    return {"base": base, "versions": items, "count": len(items)}


@router.post("/projects/{pid}/datasets/{ds}/snapshot")
def snapshot_dataset(pid: str, ds: str, body: SnapshotBody,
                     state: ServerState = Depends(get_state)) -> dict[str, Any]:
    ds_dir = _dataset_dir(state, pid, ds)
    info = _snapshot(ds_dir, body.reason or "手动快照")
    return {"ok": True, "version": info, "message": f"已创建版本 `{info['name']}`"}


@router.post("/projects/{pid}/datasets/{ds}/versions")
def create_version(pid: str, ds: str, body: VersionBody,
                   state: ServerState = Depends(get_state)) -> dict[str, Any]:
    """以某个历史版本为内容创建新版本（回滚不破坏现状）。"""
    ds_dir = _dataset_dir(state, pid, ds)
    source = _dataset_dir(state, pid, body.from_name) if body.from_name else ds_dir
    info = _snapshot(source, body.reason or "回滚到历史版本")
    return {
        "ok": True,
        "version": info,
        "message": f"已基于 `{source.name}` 创建版本 `{info['name']}`",
    }


@router.post("/projects/{pid}/datasets/{ds}/append")
def append_images(pid: str, ds: str, body: AppendBody,
                  state: ServerState = Depends(get_state)) -> dict[str, Any]:
    """往已有数据集追加图片（可选同时带标签）。"""
    ds_dir = _dataset_dir(state, pid, ds)
    source = Path(body.source.strip().strip('"'))
    if not source.is_absolute():
        raise ApiError("请传绝对路径（例如 D:\\\\data\\\\new-batch）", 400)
    if not source.exists():
        raise NotFound(f"源路径不存在：{source}")
    if source.is_dir():
        # 递归扫描：源目录可能也是划分过的（train/ val/ 子目录），
        # 只取一层会把大部分图片漏掉。
        entries = [(rel, source / rel) for rel in iter_rel_files(source)
                   if rel.suffix.lower() in IMAGE_EXTS]
        entries.sort(key=lambda item: item[0].as_posix().lower())
        has_subdirs = any(len(rel.parts) > 1 for rel, _ in entries)
    elif source.suffix.lower() in IMAGE_EXTS:
        entries = [(Path(source.name), source)]
        has_subdirs = False
    else:
        raise ApiError("源路径既不是图片目录也不是图片文件", 400)
    if not entries:
        raise ApiError(f"{source} 下没有可导入的图片", 400)
    labels_dir = None
    if body.labels:
        labels_dir = Path(body.labels.strip().strip('"'))
        if not labels_dir.is_absolute() or not labels_dir.is_dir():
            raise ApiError(f"标签目录不可用：{body.labels}", 400)

    snapshot = _snapshot(ds_dir, "追加图片前自动快照") if body.snapshot else None
    images_dir = ds_dir / "images"
    labels_out = ds_dir / "labels"
    _ensure_structure(ds_dir)
    added: list[str] = []
    duplicated: list[str] = []
    labels_added = 0
    labels_missing = 0
    for rel, path in entries:
        # 源目录带子目录时保留相对结构，否则两个 train/x.jpg、val/x.jpg 会撞名
        dest_rel = rel if has_subdirs else Path(path.name)
        target = images_dir / dest_rel
        if target.exists():
            duplicated.append(dest_rel.as_posix())
            continue
        if body.link:
            _link_or_copy(path, target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        added.append(dest_rel.as_posix())
        # 标签：先按相同相对路径找，再退回按文件名主干找
        label_src: Path | None = None
        if labels_dir is not None:
            for cand in (labels_dir / dest_rel.with_suffix(".txt"),
                         labels_dir / rel.with_suffix(".txt"),
                         labels_dir / f"{path.stem}.txt"):
                if cand.is_file():
                    label_src = cand
                    break
        if label_src is not None:
            label_dst = labels_out / dest_rel.with_suffix(".txt")
            label_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(label_src, label_dst)
            labels_added += 1
        elif labels_dir is not None:
            labels_missing += 1
    info = _stats(ds_dir)
    _write_json(ds_dir, info)
    return {
        "ok": True,
        "added": len(added),
        "duplicated": duplicated[:20],
        "labels": labels_added,
        "labels_missing": labels_missing,
        "kept_structure": bool(has_subdirs),
        "snapshot": snapshot["name"] if snapshot else None,
        "dataset": info,
        "message": f"已追加 {len(added)} 张图片"
                   + (f"（保留子目录结构）" if has_subdirs else "")
                   + (f"，{len(duplicated)} 张同名已跳过" if duplicated else "")
                   + (f"，同步标签 {labels_added} 个" if labels_added else "")
                   + (f"，{labels_missing} 张没找到标签" if labels_missing else ""),
    }


@router.delete("/projects/{pid}/datasets/{ds}/images")
def delete_images(pid: str, ds: str, body: DeleteImagesBody,
                  state: ServerState = Depends(get_state)) -> dict[str, Any]:
    """删除数据集里的图片：先快照，再把文件移进 .trash（可恢复，不是物理删除）。"""
    if not body.files:
        raise ApiError("请选择要删除的图片", 400)
    ds_dir = _dataset_dir(state, pid, ds)
    images_dir = ds_dir / "images"
    labels_dir = ds_dir / "labels"
    stamp = _now().replace(":", "").replace("-", "")[:15]
    trash = ds_dir / ".trash" / stamp
    snapshot = _snapshot(ds_dir, "删除图片前自动快照") if body.snapshot else None
    removed: list[str] = []
    for raw in body.files:
        name = _image_name(raw)
        target = images_dir / name
        if not target.is_file():
            continue
        # 回收站里保留子目录结构，恢复时能放回原位
        trash_img = trash / "images" / name
        trash_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(target), str(trash_img))
        label = _label_path(ds_dir, name)
        if label.is_file():
            trash_lab = trash / "labels" / label.relative_to(labels_dir)
            trash_lab.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(label), str(trash_lab))
        removed.append(name)
    info = _stats(ds_dir)
    _write_json(ds_dir, info)
    return {
        "ok": True,
        "removed": len(removed),
        "trash": str(trash.relative_to(ds_dir)) if removed else None,
        "snapshot": snapshot["name"] if snapshot else None,
        "dataset": info,
        "message": f"已移出 {len(removed)} 张图片到回收目录"
                   + (f"（版本 {snapshot['name']} 可完整回滚）" if snapshot else ""),
    }


# --------------------------------------------------------------------------- #
# 数据集
# --------------------------------------------------------------------------- #
@router.post("/projects/{pid}/datasets")
def create_dataset(pid: str, body: DatasetBody, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    name = (body.name or "").strip()
    if not NAME_RE.match(name):
        raise ApiError("数据集名只能用中英文、数字、点、下划线、短横线（≤64 字符）", 400)
    base = state.projects.project_dir(pid)  # 校验项目
    if not base.exists():
        raise NotFound(f"项目不存在：{pid}")
    target = base / "datasets" / name
    if target.exists():
        raise ApiError(f"数据集 `{name}` 已存在", 409)
    _ensure_structure(target)
    info = _stats(target)
    _write_json(target, {"created_at": info.get("created_at", ""), **info})
    LOGGER.info("创建数据集 %s/%s", pid, name)
    return {"ok": True, "dataset": info, "message": f"已创建数据集 `{name}`，可以上传图片了"}


@router.get("/projects/{pid}/datasets/{ds}")
def dataset_info(pid: str, ds: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    return _stats(_dataset_dir(state, pid, ds))


@router.delete("/projects/{pid}/datasets/{ds}")
def delete_dataset(
    pid: str,
    ds: str,
    purge: bool = Query(False, description="true 才真正从磁盘删除；默认移到回收站"),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    """删除数据集（默认软删除到项目回收站，可恢复）。"""
    _dataset_dir(state, pid, ds)          # 校验存在
    try:
        out = state.projects.delete_asset(pid, "dataset", ds, purge=purge)
    except FileNotFoundError as exc:
        raise NotFound(str(exc)) from exc
    return {
        "ok": True,
        "name": ds,
        "purged": out.get("purged", False),
        "trash_name": out.get("trash_name"),
        "message": out.get("message", f"已删除数据集 `{ds}`"),
    }


@router.post("/projects/{pid}/datasets/{ds}/upload")
async def upload(
    pid: str,
    ds: str,
    files: list[UploadFile] = File(..., description="图片或 zip（可多选）"),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    ds_dir = _dataset_dir(state, pid, ds)
    _ensure_structure(ds_dir)
    images_dir = ds_dir / "images"
    saved: list[str] = []
    skipped: list[str] = []
    total_bytes = 0
    total_extracted = 0
    existing_count = len(iter_images(images_dir))

    for up in files:
        name = Path((up.filename or "").replace("\\", "/")).name
        is_zip = name.lower().endswith(".zip")
        if not is_zip and Path(name).suffix.lower() not in IMAGE_EXTS:
            skipped.append(name or "(无扩展名)")
            await up.close()
            continue

        # 分块流式落盘到临时文件，避免把超大请求一次性读进内存导致 OOM
        file_bytes = 0
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=ds_dir, prefix=".upload-", suffix=".tmp", delete=False) as tf:
                tmp_path = Path(tf.name)
                while True:
                    chunk = await up.read(1024 * 1024)
                    if not chunk:
                        break
                    file_bytes += len(chunk)
                    total_bytes += len(chunk)
                    if total_bytes > MAX_UPLOAD_BYTES:
                        raise ApiError("单次上传超过 600MB，请分批上传", 413)
                    if not is_zip and file_bytes > MAX_FILE_BYTES:
                        raise ApiError(f"`{name}` 超过 40MB", 413)
                    tf.write(chunk)

            if is_zip:
                try:
                    with zipfile.ZipFile(tmp_path) as zf:
                        for info in zf.infolist():
                            if info.is_dir():
                                continue
                            norm_member = info.filename.replace("\\", "/")
                            member = Path(norm_member)
                            if member.suffix.lower() not in IMAGE_EXTS:
                                continue
                            # 防路径穿越：丢弃含 .. 或绝对路径/盘符的条目
                            if ".." in member.parts or member.is_absolute() or norm_member.startswith("/") or ":" in norm_member:
                                skipped.append(info.filename)
                                continue
                            target_name = member.name
                            if not target_name or target_name.startswith("."):
                                continue
                            if existing_count + len(saved) >= MAX_IMAGES:
                                raise ApiError(f"数据集图片超过上限 {MAX_IMAGES}", 413)
                            if info.file_size > MAX_FILE_BYTES:
                                skipped.append(target_name)
                                continue
                            # 分块解压校验实际字节数（防伪造 header 的 Zip 炸弹）
                            buf = bytearray()
                            with zf.open(info, "r") as zsrc:
                                while True:
                                    part = zsrc.read(256 * 1024)
                                    if not part:
                                        break
                                    buf.extend(part)
                                    if len(buf) > MAX_FILE_BYTES:
                                        break
                                    total_extracted += len(part)
                                    if total_extracted > MAX_ZIP_EXTRACTED_BYTES:
                                        raise ApiError("压缩包解压总大小超过 2GB 上限", 413)
                            if len(buf) > MAX_FILE_BYTES:
                                skipped.append(target_name)
                                continue
                            (images_dir / target_name).write_bytes(buf)
                            saved.append(target_name)
                except zipfile.BadZipFile as exc:
                    raise ApiError(f"压缩包损坏：{name}", 400) from exc
            else:
                if existing_count + len(saved) >= MAX_IMAGES:
                    raise ApiError(f"数据集图片超过上限 {MAX_IMAGES}", 413)
                if not name or name.startswith("."):
                    skipped.append(name or "(无效文件名)")
                else:
                    shutil.move(str(tmp_path), str(images_dir / name))
                    tmp_path = None
                    saved.append(name)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            await up.close()

    info = _stats(ds_dir)
    _write_json(ds_dir, info)
    LOGGER.info("上传 %s/%s：%d 张", pid, ds, len(saved))
    return {
        "ok": True,
        "saved": len(saved),
        "skipped": skipped[:20],
        "dataset": info,
        "message": f"已上传 {len(saved)} 张图片" + (f"，跳过 {len(skipped)} 个非图片文件" if skipped else ""),
    }


@router.get("/projects/{pid}/datasets/{ds}/images")
def list_images(
    pid: str,
    ds: str,
    filter: str = Query("all", pattern="^(all|unlabeled|labeled)$"),
    offset: int = Query(0, ge=0),
    limit: int = Query(60, ge=1, le=2000),
    with_stats: bool = Query(True, description="是否统计每张图的框数（关掉更快）"),
    state: ServerState = Depends(get_state),
) -> dict[str, Any]:
    """图片列表（真分页）。

    性能：with_stats=false 时不解析 txt，只按文件大小判断是否已标注，
    3000 张的目录从 ~500ms 降到几十毫秒；缩略图请用 ?thumb=1 单独取。
    """
    ds_dir = _dataset_dir(state, pid, ds)
    images_dir = ds_dir / "images"
    labels_dir = ds_dir / "labels"
    pairs = iter_images(images_dir)

    items: list[dict[str, Any]] = []
    for rel, p in pairs:
        lp = label_path_for(images_dir, labels_dir, rel)
        has_label = lp.is_file() and lp.stat().st_size > 0
        if filter == "labeled" and not has_label:
            continue
        if filter == "unlabeled" and has_label:
            continue
        box_count = -1
        if with_stats and has_label:
            box_count = len(_parse_yolo(lp.read_text(encoding="utf-8")))
        items.append({
            # name 用相对路径，划分后 train/x.jpg 与 val/x.jpg 才能区分开
            "name": rel.as_posix(),
            "labeled": bool(has_label),
            "boxes": box_count,
            "size": p.stat().st_size,
        })

    total = len(items)
    page = items[offset:offset + limit]
    # 只有带统计时 boxes 才是真实框数；省统计模式返回 -1 表示"未统计"
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "has_more": offset + len(page) < total,
        "filter": filter,
        "with_stats": with_stats,
        "images": page,
        "classes": _read_classes(ds_dir),
    }


def _thumb_path(ds_dir: Path, image: Path, width: int) -> Path:
    """缩略图缓存路径。

    键里带上相对路径的短哈希：划分后 train/x.jpg 与 val/x.jpg 主干相同，
    只用 stem 会互相覆盖，看到的图就串了。
    """
    import hashlib

    cache_dir = ds_dir / ".thumbs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        rel = image.relative_to(ds_dir / "images").as_posix()
    except ValueError:
        rel = image.name
    digest = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:10]
    return cache_dir / f"{image.stem}_{digest}_{width}.jpg"


def _make_thumb(image: Path, width: int, ds_root: Path | None = None) -> Path:
    """生成（或复用）缩略图；失败时抛异常由调用方回退原图。"""
    from PIL import Image as _Image

    root = ds_root if ds_root is not None else image.parent.parent
    target = _thumb_path(root, image, width)
    if target.is_file() and target.stat().st_mtime >= image.stat().st_mtime:
        return target
    with _Image.open(image) as im:
        im = im.convert("RGB")
        if im.width > width:
            height = max(1, round(im.height * width / im.width))
            im = im.resize((width, height), _Image.LANCZOS)
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=target.stem + ".", suffix=".tmp")
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            im.save(tmp, format="JPEG", quality=78, optimize=True)
            tmp.replace(target)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    return target


@router.get("/projects/{pid}/datasets/{ds}/images/{name:path}")
def get_image(
    pid: str,
    ds: str,
    name: str,
    thumb: int = Query(0, ge=0, le=1024, description=">0 时返回该宽度的缩略图（有磁盘缓存）"),
    state: ServerState = Depends(get_state),
) -> FileResponse:
    ds_dir = _dataset_dir(state, pid, ds)
    safe = _image_name(name)
    path = (ds_dir / "images" / safe).resolve()
    if not path.is_file() or ds_dir.resolve() not in path.parents:
        raise NotFound(f"图片不存在：{name}")
    if thumb:
        try:
            path = _make_thumb(path, thumb, ds_dir)
        except Exception as exc:  # noqa: BLE001 - 缩略失败就回退原图
            LOGGER.warning("缩略图生成失败，回退原图：%s (%s)", name, exc)
    return FileResponse(
        str(path),
        headers={"Cache-Control": "private, max-age=86400"},
    )


@router.get("/projects/{pid}/datasets/{ds}/labels/{name:path}")
def get_labels(pid: str, ds: str, name: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    ds_dir = _dataset_dir(state, pid, ds)
    lp = _label_path(ds_dir, name)
    boxes = _parse_yolo(lp.read_text(encoding="utf-8")) if lp.is_file() else []
    label_rel = lp.relative_to(ds_dir / "labels").as_posix() if lp.is_file() else Path(name).name
    return {"image": str(Path(label_rel).with_suffix(".jpg")), "boxes": boxes, "classes": _read_classes(ds_dir)}


@router.put("/projects/{pid}/datasets/{ds}/labels/{name:path}")
def put_labels(
    pid: str, ds: str, name: str, body: LabelsBody, state: ServerState = Depends(get_state)
) -> dict[str, Any]:
    ds_dir = _dataset_dir(state, pid, ds)
    classes = _read_classes(ds_dir)
    for b in body.boxes:
        if b.cls >= max(len(classes), 1):
            raise ApiError(f"类别索引 {b.cls} 超出类别表（共 {len(classes)} 类）", 400)
    # 兜底：越界框自动夹进 [0,1]，保证落盘就是合法 YOLO
    cleaned: list[dict[str, Any]] = []
    clamped = 0
    for b in body.boxes:
        box, changed = _clamp_box(b.model_dump())
        cleaned.append(box)
        clamped += 1 if changed else 0
    lp = _label_path(ds_dir, name)
    lp.parent.mkdir(parents=True, exist_ok=True)
    lp.write_text(_dump_yolo(cleaned), encoding="utf-8")
    return {
        "ok": True,
        "image": str(Path(_label_name(name) if name.endswith(".txt") else _image_name(name)).with_suffix(".jpg")),
        "boxes": len(cleaned),
        "clamped": clamped,
        "items": cleaned,
    }


# --------------------------------------------------------------------------- #
# 训练包导出
# --------------------------------------------------------------------------- #
class ExportInfo(BaseModel):
    """导出前的结构检查结果（不写盘，用于界面提示）。"""

    name: str
    images: int
    labels: int
    classes: int
    splits: list[str]
    has_split: bool
    has_data_yaml: bool
    duplicates: int = 0
    notes: list[str]


@router.get("/projects/{pid}/datasets/{ds}/export/info", response_model=ExportInfo)
def export_info(pid: str, ds: str, state: ServerState = Depends(get_state)) -> ExportInfo:
    """导出前先看看这个数据集够不够训练：有没有划分、有没有类别。"""
    from ...shared.yolo_pack import detect_layout

    ds_dir = _dataset_dir(state, pid, ds)
    try:
        layout = detect_layout(ds_dir)
    except ValueError as exc:
        raise ApiError(str(exc), 400) from exc

    notes: list[str] = []
    if not layout.splits:
        notes.append("这个数据集还没划分 train/val，训练前建议先跑「划分数据集」，否则验证指标没有意义")
    if not layout.class_names:
        notes.append("缺少类别表 classes.txt，导出的 data.yaml 里类别名会是占位值")
    if layout.image_count == 0:
        notes.append("目录里没有图片")
    missing = layout.image_count - layout.label_count
    if missing > 0:
        notes.append(f"{missing} 张图片没有标签文件（训练时会被当成负样本或忽略）")

    dupes = root_duplicates(ds_dir / "images")
    if dupes:
        notes.append(
            f"根目录下还有 {len(dupes)} 张划分前的原图；训练包只收 train/val 里的图，"
            "这些不会被重复打包，确认不需要后可以删掉以省磁盘"
        )

    return ExportInfo(
        name=ds,
        images=layout.image_count,
        labels=layout.label_count,
        classes=len(layout.class_names),
        splits=layout.splits,
        has_split=layout.is_split,
        has_data_yaml=layout.has_data_yaml,
        duplicates=len(dupes),
        notes=notes,
    )


@router.get("/projects/{pid}/datasets/{ds}/export")
def export_dataset(
    pid: str,
    ds: str,
    include_unlabeled: bool = Query(True, description="是否把没有标签的图片也打进包"),
    state: ServerState = Depends(get_state),
) -> FileResponse:
    """把数据集打成标准 YOLO 训练包（zip），解压即可 `yolo train data=data.yaml`。

    包里固定带：`data.yaml`（相对路径，换目录不用改）、`classes.txt`、`README.md`（含训练命令）。
    """
    from ...shared.yolo_pack import build_bundle

    ds_dir = _dataset_dir(state, pid, ds)
    export_dir = Path(state.config.cache_dir) / "exports" / pid
    export_dir.mkdir(parents=True, exist_ok=True)
    zip_path = export_dir / f"{ds}-train.zip"
    fd, tmp_name = tempfile.mkstemp(dir=str(export_dir), prefix=f".{ds}-", suffix=".zip.tmp")
    os.close(fd)
    tmp_zip = Path(tmp_name)

    try:
        info = build_bundle(ds_dir, tmp_zip, name=ds, include_unlabeled=include_unlabeled)
        tmp_zip.replace(zip_path)
    except ValueError as exc:
        tmp_zip.unlink(missing_ok=True)
        raise ApiError(f"打包失败：{exc}", 400) from exc
    except OSError as exc:
        tmp_zip.unlink(missing_ok=True)
        raise ApiError(f"打包失败：{type(exc).__name__}: {exc}", 500) from exc

    LOGGER.info("数据集 %s 导出训练包：%s（%d 个文件）", ds, zip_path.name, info["files"])
    return FileResponse(
        str(zip_path),
        media_type="application/zip",
        filename=f"{ds}-train.zip",
        headers={"X-Bundle-Files": str(info["files"]), "X-Bundle-Splits": ",".join(info["splits"])},
    )


@router.get("/projects/{pid}/datasets/{ds}/classes")
def get_classes(pid: str, ds: str, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    return {"classes": _read_classes(_dataset_dir(state, pid, ds))}


@router.put("/projects/{pid}/datasets/{ds}/classes")
def put_classes(
    pid: str, ds: str, body: ClassesBody, state: ServerState = Depends(get_state)
) -> dict[str, Any]:
    ds_dir = _dataset_dir(state, pid, ds)
    names = [c.strip() for c in body.classes if c and c.strip()]
    if len(names) > 200:
        raise ApiError("类别不能超过 200 个", 400)
    if len(set(names)) != len(names):
        raise ApiError("类别名不能重复", 400)
    (ds_dir / "classes.txt").write_text("\n".join(names) + ("\n" if names else ""), encoding="utf-8")
    info = _stats(ds_dir)
    _write_json(ds_dir, info)
    return {"ok": True, "classes": names, "dataset": info}


# --------------------------------------------------------------------------- #
# 合并数据集
# --------------------------------------------------------------------------- #
class MergeBody(BaseModel):
    name: str = Field(..., description="合并后的数据集名（不能与已有重名）")
    sources: list[str] = Field(..., min_length=2, description="要合并的数据集名（至少 2 个）")
    on_conflict: str = Field("prefix", description="同名图片处理：prefix / skip / overwrite")
    dry_run: bool = Field(False, description="只统计不写盘")
    note: str = ""


@router.post("/projects/{pid}/datasets/merge")
def merge_datasets_api(
    pid: str, body: MergeBody, state: ServerState = Depends(get_state)
) -> dict[str, Any]:
    """把同一项目下的多个数据集合成一个（类别并集 + 索引重映射）。"""
    from ...server.dataset_merge import MergeSource, merge_datasets

    name = (body.name or "").strip()
    if not NAME_RE.match(name):
        raise ApiError("数据集名只能用中英文、数字、点、下划线、短横线（≤64 字符）", 400)
    if body.on_conflict not in ("prefix", "skip", "overwrite"):
        raise ApiError("on_conflict 只能是 prefix / skip / overwrite", 400)

    base = state.projects.project_dir(pid)
    if not base.exists():
        raise NotFound(f"项目不存在：{pid}")

    names = [n.strip() for n in body.sources if n and n.strip()]
    if len(names) < 2:
        raise ApiError("至少选 2 个数据集才能合并", 400)
    if len(set(names)) != len(names):
        raise ApiError("源数据集不能重复", 400)

    sources = []
    for src_name in names:
        src_dir = _dataset_dir(state, pid, src_name)
        sources.append(MergeSource(name=src_name, path=src_dir))

    target = base / "datasets" / name
    if target.exists() and not body.dry_run:
        raise ApiError(f"数据集 `{name}` 已存在，换个名字或先删除（不会覆盖已有数据）", 409)

    try:
        result = merge_datasets(
            sources, target, name=name, on_conflict=body.on_conflict, dry_run=body.dry_run,
        )
    except ValueError as exc:
        raise ApiError(str(exc), 400) from exc
    except OSError as exc:
        raise ApiError(f"合并失败：{exc}", 500) from exc

    if not body.dry_run:
        info = _stats(target)
        _write_json(target, info)
        result["dataset"] = info
        LOGGER.info("合并数据集 %s ← %s：%d 图", name, names, result["images"])

    if body.dry_run:
        return {
            "ok": True,
            **result,
            "message": (
                f"预演 `{name}`：{result['images']} 图 / {result['labeled']} 已标注 / "
                f"{len(result['classes'])} 类（{', '.join(result['classes'][:8])}"
                + ("…" if len(result["classes"]) > 8 else "") + "）；确认后点「开始合并」"
            ),
        }
    return {
        "ok": True,
        **result,
        "message": (
            f"已合并 `{name}`：{result['images']} 图 / {result['labeled']} 已标注 / "
            f"{result['boxes']} 框 / {len(result['classes'])} 类"
            f"（改名 {result['renamed']}，跳过 {result['skipped']}，硬链接 {result['linked']}）"
        ),
    }
