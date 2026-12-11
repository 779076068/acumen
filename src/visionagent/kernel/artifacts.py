"""产物路径解析、哈希与目录安全。

约定：Skill 的输入既可能是 Artifact，也可能是裸路径字符串（便于单测），
统一用 `as_path()` / `as_paths()` 取值。
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Any, Iterable

from .contracts import Artifact
from .errors import ArtifactError, InvalidInputError

_CHUNK = 1024 * 1024
MAX_TREE_HASH_FILES = 5000


def sha256_file(path: str | Path, chunk: int = _CHUNK) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tree_digest(path: str | Path, max_files: int = MAX_TREE_HASH_FILES) -> tuple[str, int, int]:
    """目录指纹：(sha256, 文件数, 总字节)。文件过多时退化为"名字+大小"摘要。"""
    root = Path(path)
    h = hashlib.sha256()
    files = 0
    total = 0
    if root.is_file():
        size = root.stat().st_size
        return sha256_file(root), 1, size
    entries = sorted(p for p in root.rglob("*") if p.is_file())
    if len(entries) > max_files:
        for p in entries:
            rel = p.relative_to(root).as_posix()
            st = p.stat()
            h.update(f"{rel}\0{st.st_size}\0".encode())
            files += 1
            total += st.st_size
        return "light:" + h.hexdigest(), files, total
    for p in entries:
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode())
        h.update(b"\0")
        h.update(sha256_file(p).encode())
        files += 1
        total += p.stat().st_size
    return h.hexdigest(), files, total


def as_path(value: Any) -> Path:
    """把 Artifact / dict / str / Path 统一解析为绝对或相对路径。"""
    if isinstance(value, Artifact):
        return value.abs_path()
    if isinstance(value, (str, os.PathLike)):
        return Path(value)
    if isinstance(value, dict):
        if "abs_path" in value:
            return Path(value["abs_path"])
        if "path" in value:
            root = value.get("root")
            p = Path(value["path"])
            return p if p.is_absolute() or not root else Path(root) / p
    raise InvalidInputError(f"无法解析为路径的值：{type(value).__name__} {value!r}")


def as_paths(value: Any) -> list[Path]:
    """列表形式（foreach 聚合后的 list[Artifact] 也支持）。"""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [as_path(v) for v in value if v is not None]
    return [as_path(value)]


def as_artifact(value: Any) -> Artifact | None:
    if isinstance(value, Artifact):
        return value
    if isinstance(value, dict) and {"id", "kind", "path"} <= set(value):
        return Artifact(**value)
    return None


def iter_artifacts(value: Any) -> Iterable[Artifact]:
    art = as_artifact(value)
    if art is not None:
        yield art
        return
    if isinstance(value, dict):
        for v in value.values():
            yield from iter_artifacts(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from iter_artifacts(v)


def is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def ensure_within(child: str | Path, parent: str | Path, what: str = "路径") -> Path:
    c = Path(child).expanduser()
    if not is_within(c, Path(parent)):
        raise ArtifactError(f"{what}越界：{c} 不在 {parent} 之内")
    return c


def copy_into(src: str | Path, dest_dir: str | Path, name: str | None = None) -> Path:
    src_p = Path(src)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / (name or src_p.name)
    if src_p.is_dir():
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(src_p, target)
    else:
        shutil.copy2(src_p, target)
    return target


def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f}{unit}" if unit != "B" else f"{n}B"
        n /= 1024.0
    return f"{n:.1f}TB"
