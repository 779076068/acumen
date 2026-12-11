"""图片 I/O 与预览缩放（PIL 惰性导入，避免无 PIL 环境直接崩）。"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from ..kernel.errors import InvalidInputError, MissingDependencyError

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif", ".ppm"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"}


def _pil():
    try:
        from PIL import Image  # noqa: F401

        return Image
    except ImportError as exc:  # pragma: no cover
        raise MissingDependencyError("Pillow", extra="dev") from exc


def list_images(
    root: str | Path,
    recursive: bool = True,
    exts: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[Path]:
    r = Path(root)
    if r.is_file():
        if r.suffix.lower() in (set(exts) if exts else IMAGE_EXTS):
            return [r]
        raise InvalidInputError(f"不是支持的图片文件：{r}")
    if not r.exists():
        raise InvalidInputError(f"图片路径不存在：{r}")
    allowed = {e.lower() if e.startswith(".") else "." + e.lower() for e in (exts or IMAGE_EXTS)}
    it = r.rglob("*") if recursive else r.glob("*")
    files = sorted(
        p for p in it
        if p.is_file() and p.suffix.lower() in allowed and not _hidden(p, r)
    )
    if limit is not None:
        files = files[:limit]
    return files


def _hidden(path: Path, root: Path) -> bool:
    """路径里只要有一段以 `.` 开头就算隐藏。

    `.thumbs/` 是数据集的缩略图缓存（`<stem>_160.jpg`），`.split-staging/` 是划分的临时区。
    它们不是训练图片，递归收集时必须排除，否则会把缩略图当成原图（还匹配不到标签）。
    """
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = path
    return any(part.startswith(".") for part in rel.parts[:-1])


def iter_image_batches(paths: Iterable[Path], batch_size: int = 32) -> Iterator[list[Path]]:
    batch: list[Path] = []
    for p in paths:
        batch.append(p)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def image_size(path: str | Path) -> tuple[int, int]:
    Image = _pil()
    with Image.open(path) as im:
        return int(im.width), int(im.height)


def open_rgb(path: str | Path):
    Image = _pil()
    im = Image.open(path)
    if im.mode != "RGB":
        im = im.convert("RGB")
    return im


def save_image(img, path: str | Path, quality: int = 92) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() in (".jpg", ".jpeg"):
        img.save(p, quality=quality, optimize=True)
    else:
        img.save(p)
    return p


def letterbox(img, size: int | tuple[int, int], fill=(114, 114, 114)):
    """等比缩放 + 灰边填充，返回 (new_img, scale, (pad_x, pad_y))。"""
    tw, th = (size, size) if isinstance(size, int) else size
    w, h = img.size
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = img.resize((nw, nh))
    canvas = img.__class__.new("RGB", (tw, th), fill)
    px, py = (tw - nw) // 2, (th - nh) // 2
    canvas.paste(resized, (px, py))
    return canvas, scale, (px, py)


def thumbnail(img, max_side: int = 640):
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale >= 1.0:
        return img
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))))


def image_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTS


def resolve_images(
    value,
    recursive: bool = True,
    limit: int | None = None,
    exts: Sequence[str] | None = None,
) -> list[Path]:
    """把各种"一组图片"的表示统一解析成有序、去重的图片路径列表。

    支持：
        - 目录路径 / Artifact(dir) / Artifact(file)
        - 单张图片路径
        - 图片记录列表：[{"path": ...}, {"abs_path": ...}, "a.jpg", Path("b.jpg")]
        - dataset.scan 输出：{"images": [{...}], ...}
        - JSON 清单文件（内容为上述列表/字典）

    这样 `dataset.scan` 可以直接把"去重后的子集"交给下游 skill，而不必复制文件。
    """
    import json

    from ..kernel.errors import InvalidInputError

    def _from_entry(item) -> list[Path]:
        if item is None:
            return []
        if isinstance(item, (list, tuple, set)):
            out: list[Path] = []
            for sub in item:
                out.extend(_from_entry(sub))
            return out
        if isinstance(item, (str, Path)):
            p = Path(item)
            return list_images(p, recursive=recursive, exts=exts) if p.is_dir() else [p]
        if hasattr(item, "abs_path"):
            return _from_entry(item.abs_path())
        if isinstance(item, dict):
            for key in ("abs_path", "path", "file", "file_path", "image"):
                if item.get(key):
                    return _from_entry(item[key])
            if "images" in item:
                return _from_entry(item["images"])
            raise InvalidInputError(f"图片记录缺少 path 字段：{sorted(item)[:6]}")
        raise InvalidInputError(f"无法解析的图片项：{type(item).__name__}")

    if value is None:
        raise InvalidInputError("图片输入为空")

    if isinstance(value, (str, Path)) or hasattr(value, "abs_path"):
        p = Path(value.abs_path()) if hasattr(value, "abs_path") else Path(value)
        if p.is_file() and p.suffix.lower() == ".json":
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                raise InvalidInputError(f"读取图片清单失败：{p}（{exc}）") from exc
            return resolve_images(data, recursive=recursive, limit=limit, exts=exts)
        result = list_images(p, recursive=recursive, exts=exts, limit=None)
    elif isinstance(value, dict):
        result = _from_entry(value)
    elif isinstance(value, (list, tuple, set)):
        result = []
        for item in value:
            result.extend(_from_entry(item))
    else:
        raise InvalidInputError(f"无法解析的图片输入类型：{type(value).__name__}")

    seen: set[str] = set()
    unique: list[Path] = []
    for p in result:
        key = str(p).lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)
    if limit:
        unique = unique[: int(limit)]
    return unique

