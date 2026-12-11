"""数据集目录读取：支持嵌套结构（images/train/、images/val/）。

背景
----
最初数据集是扁平的：`images/x.jpg` + `labels/x.txt`，按文件名主干配对。
但跑过 `dataset.split` 之后会变成 `images/{train,val}/x.jpg` + `labels/{train,val}/x.txt`。
此时用 `iterdir()` 只看一层，就会把划分后的图片全部漏掉——快照变成空版本、
统计显示 0 张、标注页看不到图。

这里统一按**相对路径**配对：`images/train/x.jpg` ↔ `labels/train/x.txt`，
扁平结构就是相对路径为空的那一种情况，两种布局用同一套逻辑。
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".ppm"}


def iter_rel_files(root: Path) -> Iterator[Path]:
    """递归列出文件（跳过 .trash / .thumbs 这类隐藏目录），返回相对 root 的路径。"""
    if not root.is_dir():
        return
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        yield rel


def iter_images(images_dir: Path) -> list[tuple[Path, Path]]:
    """列出所有图片，返回 [(相对路径, 绝对路径)]，按相对路径排序。"""
    out: list[tuple[Path, Path]] = []
    for rel in iter_rel_files(images_dir):
        if rel.suffix.lower() in IMAGE_EXTS:
            out.append((rel, images_dir / rel))
    out.sort(key=lambda item: item[0].as_posix().lower())
    return out


def label_rel_for(image_rel: Path) -> Path:
    """图片相对路径 → 对应标签的相对路径（同一层，扩展名换 .txt）。"""
    return image_rel.with_suffix(".txt")


def label_path_for(images_dir: Path, labels_dir: Path, image_rel: Path) -> Path:
    """找到某张图片对应的标签文件路径。

    优先按相同相对路径找（`images/train/x.jpg` → `labels/train/x.txt`），
    找不到再退回扁平查找（`labels/x.txt`），兼容历史数据。
    """
    nested = labels_dir / label_rel_for(image_rel)
    if nested.is_file():
        return nested
    flat = labels_dir / f"{image_rel.stem}.txt"
    return flat if flat.is_file() else nested


def ambiguous_stems(images_dir: Path) -> dict[str, list[Path]]:
    """同一文件名主干出现在多个子目录的情况（如 train/x.jpg 与 val/x.jpg）。

    扁平配对会张冠李戴，调用方需要在界面上明确提示。
    """
    seen: dict[str, list[Path]] = {}
    for rel, _ in iter_images(images_dir):
        seen.setdefault(rel.stem, []).append(rel)
    return {stem: rels for stem, rels in seen.items() if len(rels) > 1}


def root_duplicates(images_dir: Path) -> list[Path]:
    """根目录下的图片里，已经在某个 split 子目录中存在的那些。

    `dataset.split` 的 copy 模式会保留原图，于是 images/ 根下留了一份、
    images/train 里又有一份，同一张图占两倍磁盘。这些是冗余副本，
    统计时要单独报出来，否则用户会看到「图片数突然翻倍」。
    """
    if not images_dir.is_dir():
        return []
    sub_stems: set[str] = set()
    for child in images_dir.iterdir():
        if child.is_dir():
            sub_stems.update(rel.stem for rel, _ in iter_images(child))
    if not sub_stems:
        return []
    out = []
    for rel, _abs in iter_images(images_dir):
        if len(rel.parts) == 1 and rel.stem in sub_stems:
            out.append(rel)
    return out
