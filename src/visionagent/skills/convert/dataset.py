"""convert.dataset：YOLO / COCO / LabelMe 数据集格式互转。

内存模型统一用 `shared.labels.LabelStore`（归一化中心点 xywh + ClassMap），
所以转换是“读成 LabelStore → 按目标格式落盘”，类别与框数在往返中守恒。

产物布局（全部在 ctx.out_dir() 下）::

    <out>/
      data.yaml                     # 统一重写：names + train/val 图片目录
      classes.txt                   # 类别表
      labels/<split>/*.txt          # to_format=yolo
      annotations/<split>.json      # to_format=coco
      labelme/<split>/*.json        # to_format=labelme
      summary.json

说明：为节省空间**不复制图片**，data.yaml 的 train/val 优先指向源图片目录（绝对路径）；
源里没有图片目录时退化为 `images/<split>`（空目录，需自行填充）。
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill
from ...shared.labels import (
    ClassMap,
    Detection,
    ImageLabels,
    LabelStore,
    attach_image_sizes,
    load_coco,
    load_labelme,
    load_yolo,
    save_coco,
    save_labelme,
    save_yolo,
)

SPLIT_KEYS = ("train", "val", "test", "valid")


# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #
class ConvertDatasetParams(BaseModel):
    """数据集格式转换参数。"""

    from_format: Literal["yolo", "coco", "labelme", "voc"] = Field(
        "yolo", description="源格式：yolo / coco / labelme（voc 暂不支持，会给出明确错误）")
    to_format: Literal["yolo", "coco", "labelme"] = Field(
        "coco", description="目标格式：yolo / coco / labelme")
    val_ratio: float = Field(0.0, ge=0.0, lt=1.0, description="没有 val 时按比例切分（0 表示不切）")
    seed: int = Field(42, description="切分随机种子")


# --------------------------------------------------------------------------- #
# 读取
# --------------------------------------------------------------------------- #
def _find_data_yaml(dataset: Path) -> Path | None:
    for name in ("data.yaml", "data.yml"):
        candidate = dataset / name
        if candidate.is_file():
            return candidate
    return None


def _names_from_yaml(data: dict[str, Any], where: Path) -> list[str]:
    names = data.get("names")
    if names is None:
        raise InvalidInputError(f"{where} 缺少 `names`，无法确定类别表")
    if isinstance(names, dict):
        try:
            keys = sorted(names, key=lambda k: int(k))
        except (TypeError, ValueError):
            keys = sorted(names)
        names = [names[k] for k in keys]
    if not isinstance(names, (list, tuple)) or not names:
        raise InvalidInputError(f"{where} 的 `names` 非法：{names!r}")
    return [str(n) for n in names]


def _resolve_dirs(base: Path, value: Any) -> list[Path]:
    items = value if isinstance(value, (list, tuple)) else [value]
    out: list[Path] = []
    for item in items:
        p = Path(str(item)).expanduser()
        if not p.is_absolute():
            p = (base / p).resolve()
        if p.is_file():
            if p.suffix.lower() == ".txt":
                # 图片列表文件：取母目录即可（只用于找图片尺寸）
                out.append(p.parent)
            continue
        if p.is_dir():
            out.append(p)
    return out


def _guess_labels_dir(image_dir: Path, dataset: Path, split: str) -> Path | None:
    parts = list(image_dir.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        candidate = Path(*parts[:idx], "labels", *parts[idx + 1:])
        if candidate.is_dir():
            return candidate
    for candidate in (dataset / "labels" / split, dataset / "labels"):
        if candidate.is_dir() and any(candidate.glob("*.txt")):
            return candidate
    return None


def _merge_into(target: LabelStore, other: LabelStore) -> None:
    for name, item in other.images.items():
        if name in target.images:
            target.images[name].detections.extend(item.detections)
        else:
            target.images[name] = item


def _load_yolo_dataset(dataset: Path) -> tuple[dict[str, LabelStore], ClassMap, dict[str, str]]:
    yaml_path = _find_data_yaml(dataset)
    if yaml_path is None:
        raise InvalidInputError(
            f"from_format=yolo 需要数据集根目录含 data.yaml：{dataset}\n"
            "（若是纯标签目录，请先转成标准 YOLO 数据集结构）"
        )
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise InvalidInputError(f"data.yaml 解析失败（{yaml_path}）：{exc}") from exc
    if not isinstance(data, dict):
        raise InvalidInputError(f"data.yaml 顶层必须是 mapping：{yaml_path}")

    names = _names_from_yaml(data, yaml_path)
    class_map = ClassMap(names)
    base = dataset
    raw_path = data.get("path")
    if isinstance(raw_path, str) and raw_path.strip():
        candidate = Path(raw_path).expanduser()
        base = candidate if candidate.is_absolute() else (dataset / candidate)
        base = base.resolve()

    splits: dict[str, LabelStore] = {}
    image_dirs: dict[str, str] = {}
    for key in SPLIT_KEYS:
        if key not in data or data[key] in (None, "", []):
            continue
        dirs = _resolve_dirs(base, data[key])
        if not dirs:
            raise InvalidInputError(f"data.yaml 中 `{key}` 没有可解析的图片目录")
        store = LabelStore(class_map=class_map, format="yolo")
        for image_dir in dirs:
            label_dir = _guess_labels_dir(image_dir, dataset, key)
            if label_dir is None:
                raise InvalidInputError(
                    f"`{key}` 的图片目录 {image_dir} 找不到对应 labels 目录"
                    "（应形成 images/<split> 与 labels/<split> 平行结构）"
                )
            part = load_yolo(label_dir, class_map)
            attach_image_sizes(part, image_dir)
            _merge_into(store, part)
        splits[key] = store
        image_dirs[key] = str(dirs[0])

    if not splits:
        raise InvalidInputError(f"data.yaml 没有任何 train/val/test 划分：{yaml_path}")
    return splits, class_map, image_dirs


def _load_coco_dataset(dataset: Path) -> tuple[dict[str, LabelStore], ClassMap, dict[str, str]]:
    ann_dir = dataset / "annotations"
    files = sorted(ann_dir.glob("*.json")) if ann_dir.is_dir() else sorted(dataset.glob("*.json"))
    if not files:
        raise InvalidInputError(
            f"from_format=coco 找不到 COCO 标注 JSON：{dataset}（应为 annotations/*.json 或根目录 *.json）"
        )
    splits: dict[str, LabelStore] = {}
    image_dirs: dict[str, str] = {}
    for path in files:
        try:
            store = load_coco(path)
        except (OSError, ValueError, KeyError) as exc:
            raise InvalidInputError(f"读取 COCO 标注失败（{path}）：{exc}") from exc
        if not store.images:
            continue
        split = path.stem
        for candidate in (dataset / "images" / split, dataset / "images", dataset):
            if candidate.is_dir():
                attach_image_sizes(store, candidate)
                image_dirs[split] = str(candidate)
                break
        splits[split] = store
    if not splits:
        raise InvalidInputError(f"COCO 标注里没有任何图片：{dataset}")
    return splits, _unify_class_maps(splits), image_dirs


def _load_labelme_dataset(dataset: Path) -> tuple[dict[str, LabelStore], ClassMap, dict[str, str]]:
    splits: dict[str, LabelStore] = {}
    top = sorted(dataset.glob("*.json"))
    if top:
        splits["train"] = load_labelme(dataset)
    else:
        for sub in sorted(p for p in dataset.iterdir() if p.is_dir()):
            if list(sub.glob("*.json")):
                splits[sub.name] = load_labelme(sub)
    if not splits:
        raise InvalidInputError(
            f"from_format=labelme 找不到 LabelMe JSON：{dataset}（根目录或 split 子目录下应有 *.json）"
        )
    splits = {k: v for k, v in splits.items() if v.images}
    if not splits:
        raise InvalidInputError(f"LabelMe 标注里没有任何有效图片：{dataset}")
    return splits, _unify_class_maps(splits), {}


def _unify_class_maps(splits: dict[str, LabelStore]) -> ClassMap:
    """把多个 split（可能各自类别表不同）统一到一张按出现顺序的类别表，并 remap。"""
    class_map = ClassMap([])
    for store in splits.values():
        for name in store.class_map.names:
            class_map.id_of(name, create=True)
    for key, store in list(splits.items()):
        if store.class_map is class_map:
            continue
        remapped = LabelStore(class_map=class_map, format=store.format, meta=dict(store.meta))
        for name, item in store.images.items():
            dets = []
            for det in item.detections:
                cname = store.class_map.name_of(det.class_id)
                dets.append(Detection(class_map.id_of(cname, create=True), det.xywh, det.score,
                                      cname, dict(det.attrs)))
            remapped.images[name] = ImageLabels(
                name, dets, item.width, item.height, item.file_name, dict(item.extra))
        splits[key] = remapped
    return class_map


# --------------------------------------------------------------------------- #
# 切分
# --------------------------------------------------------------------------- #
def _apply_val_ratio(splits: dict[str, LabelStore], class_map: ClassMap,
                     ratio: float, seed: int) -> dict[str, LabelStore]:
    """没有 val 时从现有 split 里按比例抽一部分图片做 val（确定性切分）。"""
    if ratio <= 0:
        return splits
    if "val" in splits and len(splits["val"].images) > 0:
        return splits
    pool: list[str] = []
    for store in splits.values():
        pool.extend(store.images)
    if len(pool) < 2:
        return splits
    ordered = sorted(pool)
    random.Random(seed).shuffle(ordered)
    n_val = max(1, int(round(len(ordered) * ratio)))
    n_val = min(n_val, len(ordered) - 1)
    chosen = set(ordered[:n_val])

    new_splits: dict[str, LabelStore] = {}
    val_store = LabelStore(class_map=class_map, format="yolo")
    for split, store in splits.items():
        keep = LabelStore(class_map=class_map, format=store.format)
        for name, item in store.images.items():
            if name in chosen:
                val_store.images[name] = item
            else:
                keep.images[name] = item
        if keep.images:
            new_splits[split] = keep
    new_splits["val"] = val_store
    return new_splits


# --------------------------------------------------------------------------- #
# 写出
# --------------------------------------------------------------------------- #
def _image_ref(out: Path, split: str, source_images: dict[str, str]) -> str:
    src = source_images.get(split)
    if src and Path(src).is_dir():
        return Path(src).resolve().as_posix()
    target = out / "images" / split
    target.mkdir(parents=True, exist_ok=True)
    return f"images/{split}"


def _check_sizes(splits: dict[str, LabelStore], to_format: str) -> None:
    if to_format != "coco":
        return
    for split, store in splits.items():
        missing = [n for n, item in store.images.items() if not (item.width and item.height)]
        if missing:
            raise InvalidInputError(
                f"转成 COCO 需要图片像素尺寸，`{split}` 有 {len(missing)} 张缺尺寸"
                f"（例如 {missing[0]}）。请保留源图片目录，让转换时能读到图片尺寸。"
            )


def _write_dataset(out: Path, splits: dict[str, LabelStore], class_map: ClassMap,
                   to_format: str, source_images: dict[str, str]) -> dict[str, Any]:
    _check_sizes(splits, to_format)
    class_map.save(out / "classes.txt")

    split_summary: dict[str, Any] = {}
    for split, store in sorted(splits.items()):
        if to_format == "yolo":
            save_yolo(store, out / "labels" / split, write_classes=False)
            location = f"labels/{split}"
        elif to_format == "coco":
            save_coco(store, out / "annotations" / f"{split}.json")
            location = f"annotations/{split}.json"
        else:  # labelme
            save_labelme(store, out / "labelme" / split)
            location = f"labelme/{split}"
        split_summary[split] = {
            "images": len(store.images),
            "boxes": store.total_boxes(),
            "location": location,
            "images_ref": _image_ref(out, split, source_images),
        }

    data_yaml: dict[str, Any] = {
        # 绝对路径：Ultralytics 按 cwd 解析相对 path，训练子进程里会找不到图片
        "path": out.resolve().as_posix(),
        "nc": len(class_map),
        "names": class_map.names,
    }
    for split, meta in split_summary.items():
        key = "val" if split == "valid" else split
        data_yaml[key] = meta["images_ref"]
    (out / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return {"splits": split_summary, "data_yaml": "data.yaml"}


# --------------------------------------------------------------------------- #
# Skill
# --------------------------------------------------------------------------- #
class ConvertDataset(Skill):
    """数据集格式互转（YOLO / COCO / LabelMe）。"""

    id = "convert.dataset"
    name = "数据集格式转换"
    category = "convert"
    summary = "在 YOLO / COCO / LabelMe 之间互转数据集，重写 data.yaml，并统计每个 split 的图片/框/类别"
    description = (
        "读取源数据集为统一 LabelStore（归一化 xywh），再按目标格式落盘。\n"
        "输出包含 data.yaml + classes.txt + 各 split 标签；为省空间不复制图片，"
        "data.yaml 的 train/val 优先指向源图片目录（绝对路径），否则退化为 images/<split>。\n"
        "VOC 暂未实现（会抛 InvalidInputError 说明）。"
    )
    Inputs = {
        "dataset": PortSpec(type="dataset", required=True,
                            description="源数据集目录（yolo 需含 data.yaml；coco 需 annotations/*.json）"),
    }
    Outputs = {
        "dataset": PortSpec(type="dir", description="转换后的数据集目录"),
        "summary": PortSpec(type="json", description="summary.json：split 统计、类别映射、路径"),
    }
    Params = ConvertDatasetParams
    Tags = ["convert", "dataset", "yolo", "coco", "labelme"]
    Deterministic = True
    TimeoutS = 1800

    def run(self, ctx, inputs: dict[str, Any], params: ConvertDatasetParams) -> SkillResult:
        if inputs.get("dataset") is None:
            raise InvalidInputError("convert.dataset 缺少必需输入 dataset（数据集目录）")
        source = as_path(inputs["dataset"])
        if not source.exists():
            raise InvalidInputError(f"数据集目录不存在：{source}")
        if not source.is_dir():
            raise InvalidInputError(f"dataset 输入应为目录，收到文件：{source}")
        if params.from_format == "voc":
            raise InvalidInputError(
                "from_format=voc 暂未实现（VOC XML 解析成本较高）。"
                "请先用标注工具导出为 YOLO / COCO / LabelMe，再调用本 skill。"
            )
        if params.from_format == "yolo":
            splits, class_map, source_images = _load_yolo_dataset(source)
        elif params.from_format == "coco":
            splits, class_map, source_images = _load_coco_dataset(source)
        elif params.from_format == "labelme":
            splits, class_map, source_images = _load_labelme_dataset(source)
        else:
            raise InvalidInputError(
                f"不支持的 from_format={params.from_format!r}（可选 yolo / coco / labelme / voc）")

        splits = _apply_val_ratio(splits, class_map, float(params.val_ratio), int(params.seed))
        if not splits:
            raise InvalidInputError(f"源数据集没有任何可用标注：{source}")

        ctx.info(f"读取完成：{params.from_format} → {len(splits)} 个 split / {len(class_map)} 类",
                 source=str(source))
        out = ctx.out_dir() / "dataset"
        out.mkdir(parents=True, exist_ok=True)
        written = _write_dataset(out, splits, class_map, params.to_format, source_images)

        summary = {
            "from_format": params.from_format,
            "to_format": params.to_format,
            "source": str(source.resolve()),
            "output": str(out),
            "classes": class_map.names,
            "num_classes": len(class_map),
            "class_counts": {
                cname: sum(1 for store in splits.values()
                           for item in store.images.values()
                           for det in item.detections if det.class_id == idx)
                for idx, cname in enumerate(class_map.names)
            },
            "splits": written["splits"],
            "images_total": sum(s["images"] for s in written["splits"].values()),
            "boxes_total": sum(s["boxes"] for s in written["splits"].values()),
            "val_ratio": float(params.val_ratio),
            "seed": int(params.seed),
            "data_yaml": str(out / "data.yaml"),
            "notes": [
                "图片未复制：data.yaml 的 train/val 优先指向源图片目录（绝对路径）",
                "若目标格式为 coco，类别 id 从 1 开始（COCO 约定），读回时映射回 0..N-1",
            ],
        }
        ctx.save_text("data.yaml", (out / "data.yaml").read_text(encoding="utf-8"), kind="text")
        summary_art = ctx.save_json("summary.json", summary)
        dataset_art = ctx.save_artifact(out, kind="dataset",
                                        meta={"format": params.to_format,
                                              "classes": len(class_map)})
        for split, meta in written["splits"].items():
            ctx.progress(1, 1, f"{split}: {meta['images']} 图 / {meta['boxes']} 框")
        ctx.info(f"转换完成：{params.to_format}，共 {summary['images_total']} 图 / "
                 f"{summary['boxes_total']} 框 / {summary['num_classes']} 类")
        return SkillResult(
            outputs={"dataset": dataset_art, "summary": summary_art},
            metrics={
                "images": float(summary["images_total"]),
                "boxes": float(summary["boxes_total"]),
                "classes": float(summary["num_classes"]),
                "splits": float(len(written["splits"])),
            },
            data={"summary": summary},
            message=(f"{params.from_format} → {params.to_format}：{summary['images_total']} 图 / "
                     f"{summary['boxes_total']} 框 / {summary['num_classes']} 类"),
        )


SKILLS = [ConvertDataset]
