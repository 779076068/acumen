"""把数据集整理成「可直接用于 YOLO 训练」的形态，并可打包成 zip。

背景
----
项目里的数据集是扁平结构（`images/` + `labels/` + `classes.txt`），
而 Ultralytics 训练要的是带 `data.yaml` 的目录，最好还有 train/val 划分。
这里提供三件事，供 skill 与 Web 接口共用：

- `detect_layout()`  → 认出目录结构（是否已划分、图片/标签在哪）
- `ensure_data_yaml()` → 缺 `data.yaml` 就按实际结构补一份（相对路径，可移植）
- `build_bundle()`   → 打成 zip：直接解压就能 `yolo train data=data.yaml`

设计约定
--------
- **不复制图片**：打包时用软链接/直接引用的方式写 zip，避免先把磁盘占满。
- **路径全部相对**：`data.yaml` 里写 `path: .`，换机器、换目录都能跑。
- **不发明新格式**：就是标准 YOLO 目录，第三方工具也能直接用。
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".ppm"}
SPLITS = ("train", "val", "test")
DATA_YAML_NAMES = ("data.yaml", "data.yml")

# 已经压缩过的格式：再 deflate 只是白烧 CPU，直接 store
PRECOMPRESSED = {".jpg", ".jpeg", ".png", ".webp", ".bmp"} | {".mp4", ".mov", ".zip", ".gz"}


# --------------------------------------------------------------------------- #
# 结构识别
# --------------------------------------------------------------------------- #
@dataclass
class Layout:
    """一个数据集的目录结构描述。"""

    root: Path
    images_root: Path
    labels_root: Path
    splits: list[str] = field(default_factory=list)   # 已存在的 split 子目录
    has_data_yaml: bool = False
    class_names: list[str] = field(default_factory=list)
    image_count: int = 0
    label_count: int = 0

    @property
    def is_split(self) -> bool:
        return bool(self.splits)


def _find_class_names(root: Path) -> list[str]:
    for name in ("classes.txt", "classmap.json"):
        path = root / name
        if not path.is_file():
            continue
        try:
            if name.endswith(".json"):
                import json

                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    names = data.get("names") or []
                    return [str(n) for n in names]
                return [str(n) for n in data]
            return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError, ValueError):
            continue
    for name in DATA_YAML_NAMES:
        path = root / name
        if path.is_file():
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                raw = data.get("names")
                if isinstance(raw, dict):
                    return [str(raw[k]) for k in sorted(raw, key=lambda x: int(x))]
                if isinstance(raw, list):
                    return [str(v) for v in raw]
            except (OSError, yaml.YAMLError, ValueError):
                continue
    return []


def _count_images(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(1 for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _effective_roots(images_root: Path, labels_root: Path, splits: list[str]) -> tuple[list[Path], list[Path]]:
    """实际会被打包的目录。

    划分后 `images/` 里同时有原始图和 `images/{train,val}` 副本（copy 模式下原图保留），
    如果按整个 images/ 统计会把数量算成两倍。所以有 split 时只看 split 子目录。
    """
    if splits:
        img = [images_root / s for s in splits if (images_root / s).is_dir()]
        lab = [labels_root / s for s in splits if (labels_root / s).is_dir()]
        return img, lab
    return [images_root], [labels_root]


def detect_layout(dataset: str | Path) -> Layout:
    """认出数据集结构；找不到图片目录时抛 ValueError。"""
    root = Path(dataset).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"数据集目录不存在：{root}")

    images_root = root
    for cand in (root / "images", root):
        if _count_images(cand) or (cand / "train").is_dir() or (cand / "val").is_dir():
            images_root = cand
            break
    else:
        raise ValueError(f"{root} 下找不到图片（期望 images/ 或直接放图片）")

    labels_root = root / "labels" if (root / "labels").is_dir() else images_root
    splits = [s for s in SPLITS if (images_root / s).is_dir()]
    has_yaml = any((root / n).is_file() for n in DATA_YAML_NAMES)

    # 只统计真正会进包的部分，避免「原图 + 副本」重复计数
    img_dirs, lab_dirs = _effective_roots(images_root, labels_root, splits)
    image_count = sum(_count_images(d) for d in img_dirs)
    label_count = sum(
        sum(1 for p in d.rglob("*.txt") if p.is_file()) for d in lab_dirs if d.is_dir()
    )

    return Layout(
        root=root,
        images_root=images_root,
        labels_root=labels_root,
        splits=splits,
        has_data_yaml=has_yaml,
        class_names=_find_class_names(root),
        image_count=image_count,
        label_count=label_count,
    )


# --------------------------------------------------------------------------- #
# data.yaml
# --------------------------------------------------------------------------- #
def _split_rel(images_root: Path, root: Path, split: str) -> str:
    """data.yaml 里的相对路径（相对 data.yaml 所在目录）。"""
    return (images_root / split).relative_to(root).as_posix()


def _yaml_path_value(root: Path, *, portable: bool) -> str:
    """data.yaml 里 `path:` 该写什么。

    - 本机训练：写**绝对路径**。Ultralytics 解析相对 path 时是相对"当前工作目录"，
      而不是 data.yaml 所在目录；训练子进程的 cwd 在 run 的 out/ 下，
      写 `.` 会让它去找 `<run>/out/images/val`，直接报 images not found。
    - 打训练包：写 `.`，让别人解压到哪都能跑（包里 README 要求在该目录内执行）。
    """
    if portable:
        return "."
    try:
        return root.resolve().as_posix()
    except OSError:  # pragma: no cover - 极端路径
        return "."


def _yaml_path_is_broken(data: dict[str, Any], root: Path) -> bool:
    """判断已有 data.yaml 的 path 是不是"相对且指不到"的坏值。"""
    raw = str(data.get("path") or "").strip()
    if not raw:
        return False
    path = Path(raw)
    if path.is_absolute():
        return not path.exists()
    # 相对路径：Ultralytics 按 cwd 解析，只有恰好等于数据集目录时才对
    return path.resolve() != root.resolve()


def ensure_data_yaml(dataset: str | Path, *, overwrite: bool = False,
                     fallback_split: str = "train",
                     portable: bool = False) -> tuple[Path, dict[str, Any], list[str]]:
    """保证目录里有可用的 data.yaml，返回 (路径, 内容, 提示信息)。

    没有 data.yaml 时按实际结构生成：
    - 已有 train/val/test 子目录 → 原样写入；
    - 未划分（扁平 images/）→ train 与 val 都指向该目录，并给出「建议先划分」的提示。

    `portable=True` 时 `path: .`（给训练包用），否则写绝对路径（本机训练用）。
    """
    layout = detect_layout(dataset)
    root = layout.root
    notes: list[str] = []

    existing = next((root / n for n in DATA_YAML_NAMES if (root / n).is_file()), None)
    if existing is not None and not overwrite:
        data = yaml.safe_load(existing.read_text(encoding="utf-8")) or {}
        if not layout.class_names and data.get("names"):
            raw = data["names"]
            layout.class_names = (
                [str(raw[k]) for k in sorted(raw, key=lambda x: int(x))] if isinstance(raw, dict)
                else [str(v) for v in raw]
            )
        # 旧版本写过 `path: .`，在别的 cwd 下训练会找不到图片；顺手修掉
        if not portable and _yaml_path_is_broken(data, root):
            data["path"] = _yaml_path_value(root, portable=False)
            existing.write_text(
                yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
            )
            notes.append("已把 data.yaml 的 path 改成绝对路径（相对路径在训练子进程里找不到图片）")
        return existing, data, notes

    if not layout.class_names:
        raise ValueError(
            f"{root} 缺少类别文件（classes.txt / data.yaml 里的 names），"
            "无法生成可训练的 data.yaml"
        )

    payload: dict[str, Any] = {"path": _yaml_path_value(root, portable=portable),
                               "nc": len(layout.class_names),
                               "names": list(layout.class_names)}

    if layout.splits:
        for split in layout.splits:
            payload[split] = _split_rel(layout.images_root, root, split)
        if "val" not in payload:
            # 只划了 train 的情况：val 复用 train，至少能让 Ultralytics 跑起来
            payload["val"] = payload["train"]
            notes.append("没有 val 划分，data.yaml 里 val 暂指向 train（建议先跑 dataset.split）")
    else:
        rel = layout.images_root.relative_to(root).as_posix()
        rel = "" if rel == "." else rel
        payload["train"] = rel or "."
        payload["val"] = rel or "."
        notes.append(
            "数据集未划分：data.yaml 里 train/val 都指向同一目录，"
            "指标会失真；正式训练前建议先跑「划分数据集」"
        )

    target = root / "data.yaml"
    target.write_text(
        "# 由 Acumen 自动生成：可直接用于 YOLO 训练\n"
        + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return target, payload, notes


# --------------------------------------------------------------------------- #
# 打训练包
# --------------------------------------------------------------------------- #
README_TEMPLATE = """\
# {name} 训练包

由 Acumen 导出，目录就是标准 YOLO 结构，解压即可训练。

## 结构

```
{name}/
  data.yaml          训练配置（路径均为相对路径，换目录不用改）
  classes.txt        类别表（{nc} 类）
  images/{split_list}      图片
  labels/{split_list}      同名 .txt 标签（YOLO 归一化 xywh）
```

## 直接训练

```bash
pip install ultralytics
yolo detect train data=data.yaml model=yolo11n.pt epochs=100 imgsz=640
```

或者在 Python 里：

```python
from ultralytics import YOLO
YOLO("yolo11n.pt").train(data="data.yaml", epochs=100, imgsz=640)
```

## 统计

{stats}

## 备注

{notes}
"""


def _iter_files(path: Path) -> Iterable[Path]:
    for p in sorted(path.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            yield p


def _write_entry(zf: zipfile.ZipFile, path: Path, arcname: str) -> int:
    """图片这类已压缩格式直接 store，文本才 deflate —— 大包能快好几倍。"""
    mode = zipfile.ZIP_STORED if path.suffix.lower() in PRECOMPRESSED else zipfile.ZIP_DEFLATED
    zf.write(path, arcname, compress_type=mode)
    return path.stat().st_size


def build_bundle(
    dataset: str | Path,
    zip_path: str | Path,
    *,
    name: str | None = None,
    include_unlabeled: bool = True,
    compression: int = 6,
) -> dict[str, Any]:
    """把数据集打成可直接训练 / 直接分发的 zip。

    返回统计信息，供接口回显。
    """
    layout = detect_layout(dataset)
    root = layout.root
    bundle_name = (name or root.name).strip() or "dataset"
    yaml_path, payload, notes = ensure_data_yaml(root)

    written = 0
    skipped = 0
    total_bytes = 0
    zip_target = Path(zip_path)
    zip_target.parent.mkdir(parents=True, exist_ok=True)

    if not include_unlabeled:
        notes.append("已跳过没有标签的图片")

    with zipfile.ZipFile(zip_target, "w", zipfile.ZIP_DEFLATED, compresslevel=compression) as zf:
        # 1) data.yaml —— 包里用 `path: .`（可移植），但磁盘上的 data.yaml 保持绝对路径，
        #    否则本机训练子进程（cwd 在 run/out 下）会找不到图片。
        portable = dict(payload)
        portable["path"] = "."
        zf.writestr(f"{bundle_name}/data.yaml",
                    yaml.safe_dump(portable, allow_unicode=True, sort_keys=False))
        # 2) classes.txt（没有就按 data.yaml 的 names 补一份，方便别的工具读）
        classes = root / "classes.txt"
        if classes.is_file():
            _write_entry(zf, classes, f"{bundle_name}/classes.txt")
        else:
            zf.writestr(f"{bundle_name}/classes.txt",
                        "\n".join(layout.class_names) + ("\n" if layout.class_names else ""))

        # 3) 图片与标签
        stats_per_split: dict[str, int] = {}
        for rel_base, base in (("images", layout.images_root), ("labels", layout.labels_root)):
            if not base.is_dir():
                continue
            for split in (layout.splits or [""]):
                split_dir = base / split if split else base
                if not split_dir.is_dir():
                    continue
                for file in _iter_files(split_dir):
                    if file.suffix.lower() in IMAGE_EXTS:
                        if not include_unlabeled:
                            label = layout.labels_root / split / f"{file.stem}.txt" if split else \
                                layout.labels_root / f"{file.stem}.txt"
                            if not label.is_file():
                                skipped += 1
                                continue
                        if rel_base == "images":
                            stats_per_split[split or "all"] = stats_per_split.get(split or "all", 0) + 1
                    elif file.suffix.lower() != ".txt":
                        skipped += 1
                        continue
                    arc = f"{bundle_name}/{rel_base}/{split + '/' if split else ''}{file.name}"
                    total_bytes += _write_entry(zf, file, arc)
                    written += 1

        # 4) 说明文件
        stats_lines = [f"- 图片 {layout.image_count} 张，标签 {layout.label_count} 个"]
        for split, n in sorted(stats_per_split.items()):
            stats_lines.append(f"- {split}: {n} 张")
        if not layout.splits:
            stats_lines.append("- 未划分 train/val（建议先跑一次「划分数据集」）")
        stats = "\n".join(stats_lines)
        zf.writestr(
            f"{bundle_name}/README.md",
            README_TEMPLATE.format(
                name=bundle_name,
                nc=len(layout.class_names),
                split_list="/".join(layout.splits) if layout.splits else "(未划分)",
                stats=stats,
                notes="\n".join(f"- {n}" for n in notes) or "- 无",
            ),
        )

    return {
        "path": str(zip_target),
        "name": bundle_name,
        "size": zip_target.stat().st_size,
        # files = zip 里的条目总数（含 data.yaml / classes.txt / README），
        # 与解压后看到的文件数一致，便于界面直接显示
        "files": written + 3,
        "skipped": skipped,
        "uncompressed": total_bytes,
        "splits": layout.splits,
        "images": layout.image_count,
        "labels": layout.label_count,
        "classes": len(layout.class_names),
        "has_split": bool(layout.splits),
        "data_yaml": payload,
        "notes": notes,
    }
