"""数据集合并：把多个 YOLO 数据集合成一个（类别并集 + 索引重映射 + 文件去重）。

设计要点：
    - **类别并集**：按类名去重（保持首次出现顺序），各源标签的第一列按映射表重写；
    - **文件冲突**：同名图片默认加 `<源数据集>-` 前缀，避免互相覆盖；
    - **省空间**：同卷优先用硬链接（不占额外空间），失败再退回复制；
    - **可追溯**：目标目录写 `merge_manifest.json`，记录来源、映射表与文件数。
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset_files import IMAGE_EXTS, iter_images, label_path_for


@dataclass
class MergeSource:
    name: str
    path: Path
    classes: list[str] = field(default_factory=list)
    images: int = 0
    labeled: int = 0
    boxes: int = 0


def _read_classes(ds_dir: Path) -> list[str]:
    f = ds_dir / "classes.txt"
    if not f.is_file():
        return []
    return [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _list_images(ds_dir: Path) -> list[tuple[Path, Path]]:
    img_dir = ds_dir / "images"
    if not img_dir.is_dir():
        return []
    return iter_images(img_dir)


def _remap_label(src_txt: Path, dst_txt: Path, mapping: dict[int, int]) -> int:
    """把标签第一列按 mapping 重写；返回框数。越界/未知类别丢弃。"""
    if not src_txt.is_file() or src_txt.stat().st_size == 0:
        dst_txt.write_text("", encoding="utf-8")
        return 0
    out: list[str] = []
    dropped = 0
    for line in src_txt.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            old = int(float(parts[0]))
        except ValueError:
            continue
        if old not in mapping:
            dropped += 1
            continue
        out.append(" ".join([str(mapping[old]), *parts[1:6]]))
    dst_txt.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
    return len(out)


def _link_or_copy(src: Path, dst: Path) -> str:
    """优先硬链接（同卷零成本），失败退回复制。返回 'link' 或 'copy'。"""
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        return "link"
    except (OSError, AttributeError):
        shutil.copy2(src, dst)
        return "copy"


def merge_datasets(
    sources: list[MergeSource],
    target_dir: Path,
    *,
    name: str,
    on_conflict: str = "prefix",
    dry_run: bool = False,
) -> dict[str, Any]:
    """把多个源数据集合并进 target_dir。

    on_conflict:
        prefix  - 同名图片加源前缀（默认，最安全）
        skip    - 跳过同名图片
        overwrite - 后者覆盖前者（不推荐）
    """
    if on_conflict not in ("prefix", "skip", "overwrite"):
        raise ValueError("on_conflict 只能是 prefix / skip / overwrite")

    # ---- 1. 类别并集 ----
    merged: list[str] = []
    for src in sources:
        src.classes = src.classes or _read_classes(src.path)
        for c in src.classes:
            if c not in merged:
                merged.append(c)
    if not merged:
        merged = ["object"]

    mappings: dict[str, dict[int, int]] = {}
    for src in sources:
        classes = src.classes or _read_classes(src.path)
        if not classes:
            # 没有 classes.txt：按单类 "object" 处理
            mappings[src.name] = {0: merged.index("object")}
            continue
        mappings[src.name] = {i: merged.index(c) for i, c in enumerate(classes) if c in merged}

    images_dir = target_dir / "images"
    labels_dir = target_dir / "labels"
    if not dry_run:
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

    # ---- 2. 逐源复制 + 标签重映射 ----
    stats: dict[str, Any] = {
        "name": name,
        "classes": merged,
        "sources": [],
        "images": 0,
        "labeled": 0,
        "boxes": 0,
        "linked": 0,
        "copied": 0,
        "renamed": 0,
        "skipped": 0,
        "dropped_boxes": 0,
    }
    seen: set[str] = set()

    for src in sources:
        imgs = _list_images(src.path)
        src_stat = {
            "name": src.name,
            "path": str(src.path),
            "classes": src.classes or _read_classes(src.path),
            "class_map": mappings[src.name],
            "images": len(imgs),
            "imported": 0,
            "labeled": 0,
            "boxes": 0,
            "renamed": 0,
            "skipped": 0,
        }
        for rel, img in imgs:
            target_name = img.name
            if target_name in seen or (not dry_run and (images_dir / target_name).exists()):
                if on_conflict == "skip":
                    src_stat["skipped"] += 1
                    stats["skipped"] += 1
                    continue
                if on_conflict == "prefix":
                    target_name = f"{src.name}-{img.name}"
                    src_stat["renamed"] += 1
                    stats["renamed"] += 1
                    # 极端情况下仍冲突，追加序号
                    n = 2
                    while target_name in seen or (not dry_run and (images_dir / target_name).exists()):
                        target_name = f"{src.name}-{n}-{img.name}"
                        n += 1
            seen.add(target_name)

            src_lbl = label_path_for(src.path / "images", src.path / "labels", rel)
            dst_img = images_dir / target_name
            dst_lbl = labels_dir / f"{Path(target_name).stem}.txt"

            if not dry_run:
                how = _link_or_copy(img, dst_img)
                stats["linked" if how == "link" else "copied"] += 1
                n_boxes = _remap_label(src_lbl, dst_lbl, mappings[src.name])
            else:
                # 预演只做 stat，不读标签内容（几千张图也能秒回）
                has_label = src_lbl.is_file() and src_lbl.stat().st_size > 0
                n_boxes = 1 if has_label else 0

            src_stat["imported"] += 1
            stats["images"] += 1
            if n_boxes:
                src_stat["labeled"] += 1
                src_stat["boxes"] += n_boxes
                stats["labeled"] += 1
                stats["boxes"] += n_boxes
        stats["sources"].append(src_stat)

    # ---- 3. 类别表与清单 ----
    if not dry_run:
        (target_dir / "classes.txt").write_text(
            "\n".join(merged) + "\n", encoding="utf-8"
        )
        manifest = {
            "merged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "name": name,
            "classes": merged,
            "on_conflict": on_conflict,
            "sources": stats["sources"],
            "totals": {
                "images": stats["images"],
                "labeled": stats["labeled"],
                "boxes": stats["boxes"],
                "linked": stats["linked"],
                "copied": stats["copied"],
                "renamed": stats["renamed"],
                "skipped": stats["skipped"],
            },
        }
        (target_dir / "merge_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # 与其它数据集保持一致的 asset.json
        (target_dir / "asset.json").write_text(json.dumps({
            "name": name,
            "path": str(target_dir),
            "images": stats["images"],
            "labeled": stats["labeled"],
            "unlabeled": stats["images"] - stats["labeled"],
            "boxes": stats["boxes"],
            "classes": merged,
            "note": "合并自 " + ", ".join(s.name for s in sources),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    stats["dry_run"] = dry_run
    return stats
