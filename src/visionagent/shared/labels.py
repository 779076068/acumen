"""标签数据模型与格式互转：YOLO / COCO / LabelMe / CSV。

设计约定
--------
- 内存中检测框统一为 **归一化中心点 xywh**（与 YOLO txt 一致），像素坐标只在 I/O 边界出现。
- 类别映射（ClassMap）与检测框（LabelStore）分离，便于"打伪标签时新增类别"。
- 每个格式的读/写都要能在没有类别名的情况下工作（用 `class_0` 这类占位名），
  但一旦提供了 ClassMap 就保持 id → name 稳定。
"""

from __future__ import annotations

import csv
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

LOGGER = logging.getLogger(__name__)

from .geometry import area, clip_xywh, iou, to_normalized, to_pixels, xywh_to_xyxy

FORMATS = ("yolo", "coco", "labelme", "csv")


# --------------------------------------------------------------------------- #
# 基础类型
# --------------------------------------------------------------------------- #
@dataclass
class Detection:
    class_id: int
    xywh: tuple[float, float, float, float]
    score: float | None = None
    class_name: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.xywh = tuple(float(v) for v in self.xywh)  # type: ignore[assignment]

    def xyxy(self) -> tuple[float, float, float, float]:
        return xywh_to_xyxy(self.xywh)

    def pixel_xyxy(self, width: int, height: int) -> tuple[float, float, float, float]:
        x, y, w, h = to_pixels(self.xywh, width, height)
        return xywh_to_xyxy((x, y, w, h))

    def clipped(self) -> "Detection":
        return Detection(self.class_id, clip_xywh(self.xywh), self.score, self.class_name, dict(self.attrs))

    def to_dict(self, with_name: bool = False) -> dict[str, Any]:
        d = {"class_id": self.class_id, "xywh": list(self.xywh)}
        if self.score is not None:
            d["score"] = round(float(self.score), 6)
        if with_name and self.class_name:
            d["class_name"] = self.class_name
        if self.attrs:
            d["attrs"] = dict(self.attrs)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Detection":
        box = d.get("xywh") or d.get("bbox")
        if box is None and "x" in d:
            box = [d["x"], d["y"], d.get("w", 0), d.get("h", 0)]
        if box is None:
            raise ValueError(f"无法解析检测框：{d}")
        return cls(
            class_id=int(d.get("class_id", d.get("cls", 0))),
            xywh=tuple(float(v) for v in box),  # type: ignore[arg-type]
            score=None if d.get("score") is None else float(d["score"]),
            class_name=str(d.get("class_name") or d.get("label") or ""),
            attrs=dict(d.get("attrs") or {}),
        )


@dataclass
class ImageLabels:
    name: str
    detections: list[Detection] = field(default_factory=list)
    width: int | None = None
    height: int | None = None
    file_name: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.detections)


class ClassMap:
    """有序类别表：id ↔ name 双向、可增量扩展、可持久化。"""

    def __init__(self, names: Sequence[str] | dict[int, str] | None = None):
        self._names: list[str] = []
        if names is None:
            return
        if isinstance(names, dict):
            if not names:
                return
            max_id = max(int(k) for k in names)
            # YAML/JSON 里 id 可能是字符串键（"0": cat），取值时两种都试
            self._names = [
                str(names.get(i, names.get(str(i), f"class_{i}"))) for i in range(max_id + 1)
            ]
        else:
            self._names = [str(n) for n in names]

    # -- 基本 -------------------------------------------------------------
    @property
    def names(self) -> list[str]:
        return list(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __contains__(self, name: str) -> bool:
        return name in self._names

    def name_of(self, class_id: int) -> str:
        if 0 <= class_id < len(self._names):
            return self._names[class_id]
        return f"class_{class_id}"

    def id_of(self, name: str, create: bool = True) -> int:
        name = str(name).strip()
        if name in self._names:
            return self._names.index(name)
        if not create:
            return -1
        self._names.append(name)
        return len(self._names) - 1

    def add(self, name: str) -> int:
        return self.id_of(name, create=True)

    def extend(self, names: Iterable[str]) -> list[int]:
        return [self.add(n) for n in names]

    def to_dict(self) -> dict[str, Any]:
        return {"names": self.names}

    def copy(self) -> "ClassMap":
        return ClassMap(self.names)

    # -- 持久化 -----------------------------------------------------------
    @classmethod
    def from_dict(cls, data: Any) -> "ClassMap":
        if isinstance(data, dict):
            if "names" in data:
                return cls(data["names"])
            return cls(data)  # {0: "cat", 1: "dog"}
        if isinstance(data, list):
            return cls(data)
        raise ValueError(f"无法解析类别表：{data!r}")

    @classmethod
    def load(cls, path: str | Path) -> "ClassMap":
        p = Path(path)
        if p.is_dir():
            for cand in ("classes.txt", "classmap.json", "data.yaml", "classes.json"):
                if (p / cand).exists():
                    return cls.load(p / cand)
            raise FileNotFoundError(f"目录 {p} 下没有类别文件（classes.txt / data.yaml / classmap.json）")
        text = p.read_text(encoding="utf-8")
        if p.suffix in (".yaml", ".yml"):
            import yaml

            data = yaml.safe_load(text) or {}
            return cls(data.get("names") or [])
        if p.suffix == ".json":
            return cls.from_dict(json.loads(text))
        names = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return cls(names)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix in (".yaml", ".yml"):
            import yaml

            p.write_text(
                yaml.safe_dump({"nc": len(self), "names": self.names}, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
        elif p.suffix == ".json":
            p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            p.write_text("\n".join(self._names) + ("\n" if self._names else ""), encoding="utf-8")
        return p

    def __repr__(self) -> str:  # pragma: no cover
        return f"ClassMap({len(self)}: {', '.join(self.names[:6])}{'...' if len(self) > 6 else ''})"


# --------------------------------------------------------------------------- #
# 标签集合
# --------------------------------------------------------------------------- #
@dataclass
class LabelStore:
    images: dict[str, ImageLabels] = field(default_factory=dict)
    class_map: ClassMap = field(default_factory=ClassMap)
    format: str = "yolo"
    meta: dict[str, Any] = field(default_factory=dict)

    # -- 增删查 -----------------------------------------------------------
    def add(
        self,
        name: str,
        detections: Sequence[Detection] | None = None,
        width: int | None = None,
        height: int | None = None,
        file_name: str | None = None,
    ) -> ImageLabels:
        item = ImageLabels(name=name, detections=list(detections or []), width=width,
                           height=height, file_name=file_name)
        self.images[name] = item
        return item

    def get(self, name: str) -> ImageLabels | None:
        return self.images.get(name)

    def names(self) -> list[str]:
        return sorted(self.images)

    def __len__(self) -> int:
        return len(self.images)

    def __iter__(self) -> Iterator[ImageLabels]:
        return iter(self.images[k] for k in sorted(self.images))

    def total_boxes(self) -> int:
        return sum(len(v.detections) for v in self.images.values())

    def class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.images.values():
            for d in item.detections:
                counts[self.class_map.name_of(d.class_id)] = counts.get(
                    self.class_map.name_of(d.class_id), 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def boxes_per_image(self) -> dict[str, int]:
        return {k: len(v.detections) for k, v in sorted(self.images.items())}
    # -- 变换 -------------------------------------------------------------
    def filter(
        self,
        min_conf: float | None = None,
        classes: Sequence[str] | None = None,
        min_area: float | None = None,
        drop_empty: bool = False,
        drop_unscored: bool = False,
    ) -> "LabelStore":
        keep_ids = None
        if classes is not None:
            keep_ids = {self.class_map.id_of(c, create=False) for c in classes}
            keep_ids.discard(-1)
        out = LabelStore(class_map=self.class_map, format=self.format, meta=dict(self.meta))
        for name, item in self.images.items():
            dets = []
            for d in item.detections:
                if min_conf is not None:
                    if d.score is None:
                        if drop_unscored:
                            continue
                    elif d.score < min_conf:
                        continue
                if keep_ids is not None and d.class_id not in keep_ids:
                    continue
                if min_area is not None and area(d.xywh) < min_area:
                    continue
                dets.append(d)
            if drop_empty and not dets:
                continue
            out.images[name] = ImageLabels(name, dets, item.width, item.height, item.file_name, dict(item.extra))
        return out

    def subset(self, names: Iterable[str]) -> "LabelStore":
        out = LabelStore(class_map=self.class_map, format=self.format, meta=dict(self.meta))
        for n in names:
            if n in self.images:
                out.images[n] = self.images[n]
        return out

    def merge(self, other: "LabelStore", dedupe_iou: float | None = 0.9) -> "LabelStore":
        """按类别名合并（避免 id 错位），可选去重。"""
        out = LabelStore(class_map=self.class_map.copy(), format=self.format, meta=dict(self.meta))
        for name, item in self.images.items():
            out.images[name] = ImageLabels(name, [self._remap(d, self.class_map, out.class_map) for d in item.detections],
                                           item.width, item.height, item.file_name, dict(item.extra))
        for name, item in other.images.items():
            target = out.images.setdefault(name, ImageLabels(name, [], item.width, item.height, item.file_name))
            converted = [self._remap(d, other.class_map, out.class_map) for d in item.detections]
            if dedupe_iou is None:
                target.detections.extend(converted)
                continue
            for cand in converted:
                dup = any(
                    cand.class_id == ex.class_id and iou(cand.xywh, ex.xywh) >= dedupe_iou
                    for ex in target.detections
                )
                if not dup:
                    target.detections.append(cand)
        return out

    @staticmethod
    def _remap(det: Detection, src: ClassMap, dst: ClassMap) -> Detection:
        name = src.name_of(det.class_id)
        new_id = dst.id_of(name, create=True)
        return Detection(new_id, det.xywh, det.score, name, dict(det.attrs))

    # -- 统计 -------------------------------------------------------------
    def statistics(self) -> dict[str, Any]:
        counts = self.class_counts()
        per_image = self.boxes_per_image()
        total = self.total_boxes()
        scores = [d.score for item in self.images.values() for d in item.detections if d.score is not None]
        return {
            "images": len(self.images),
            "empty_images": sum(1 for v in per_image.values() if v == 0),
            "boxes": total,
            "boxes_per_image_avg": round(total / len(self.images), 3) if self.images else 0.0,
            "boxes_per_image_max": max(per_image.values(), default=0),
            "class_counts": counts,
            "num_classes_present": len(counts),
            "missing_classes": [n for n in self.class_map.names if n not in counts],
            "score_mean": round(sum(scores) / len(scores), 4) if scores else None,
            "score_min": round(min(scores), 4) if scores else None,
        }


# --------------------------------------------------------------------------- #
# YOLO
# --------------------------------------------------------------------------- #
def _parse_yolo_line(line: str) -> Detection | None:
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        cls = int(float(parts[0]))
        cx, cy, w, h = (float(v) for v in parts[1:5])
        score = float(parts[5]) if len(parts) >= 6 else None
    except ValueError:
        return None
    return Detection(cls, (cx, cy, w, h), score)


def load_yolo(labels_dir: str | Path, class_map: ClassMap | None = None,
              image_sizes: dict[str, tuple[int, int]] | None = None,
              recursive: bool = True) -> LabelStore:
    d = Path(labels_dir)
    if not d.exists():
        raise FileNotFoundError(f"标签目录不存在：{d}")
    if d.is_file():
        d = d.parent
    cm = class_map or _guess_class_map(d)
    store = LabelStore(class_map=cm, format="yolo")
    # 递归：划分过的数据集标签在 labels/train、labels/val 里，只取一层会一个都读不到。
    # 同名不同子目录（train/x.txt 与 val/x.txt）用 "子目录/stem" 作为键，避免互相覆盖。
    from collections import Counter

    found = sorted(d.rglob("*.txt")) if recursive else sorted(d.glob("*.txt"))
    stem_counts = Counter(p.stem for p in found)
    duplicated = {s for s, c in stem_counts.items() if c > 1}
    for txt in found:
        if txt.name in ("classes.txt", "train.txt", "val.txt", "test.txt"):
            continue
        dets = []
        for ln in txt.read_text(encoding="utf-8", errors="replace").splitlines():
            det = _parse_yolo_line(ln)
            if det is not None:
                det.class_name = cm.name_of(det.class_id)
                dets.append(det)
        w, h = (image_sizes or {}).get(txt.stem, (None, None))
        key = txt.stem
        if key in duplicated:
            # 用「相对 labels 根的路径」区分：扁平文件仍是 x，
            # 划分过的变成 train/x、val/x；不额外塞 stem 别名，
            # 否则 total_boxes() 会把同一份算两遍
            try:
                key = txt.relative_to(d).with_suffix("").as_posix()
            except ValueError:
                key = f"{txt.parent.name}/{txt.stem}"
        store.add(key, dets, width=w, height=h, file_name=txt.name)
    return store


def _guess_class_map(labels_dir: Path) -> ClassMap:
    for base in (labels_dir, labels_dir.parent):
        for cand in ("classes.txt", "classmap.json", "data.yaml"):
            p = base / cand
            if p.exists():
                try:
                    return ClassMap.load(p)
                except Exception:
                    continue
    # 退化为递归扫描最大 class id（兼容 train/val 嵌套标签目录）
    max_id = -1
    for txt in labels_dir.rglob("*.txt"):
        if txt.name in ("classes.txt", "train.txt", "val.txt", "test.txt"):
            continue
        for ln in txt.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = ln.split()
            if parts:
                try:
                    max_id = max(max_id, int(float(parts[0])))
                except ValueError:
                    pass
    return ClassMap([f"class_{i}" for i in range(max_id + 1)])


def save_yolo(
    store: LabelStore,
    out_dir: str | Path,
    write_classes: bool = True,
    include_score: bool = False,
) -> Path:
    """写出 YOLO 检测标签。

    注意：ultralytics 的检测标签**只接受 5 列**（`class cx cy w h`），
    多写一列 confidence 会让整批图片被判为 corrupt（"labels require 5 columns"）。
    因此默认不写 score；确需保留置信度（人工复核/排序）时显式传 include_score=True，
    但那种目录不能直接拿去训练。
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, item in store.images.items():
        lines = []
        for d in item.detections:
            cx, cy, w, h = clip_xywh(d.xywh)
            line = f"{int(d.class_id)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
            if include_score and d.score is not None:
                line += f" {d.score:.4f}"
            lines.append(line)
        target = out / f"{name}.txt"
        # name 可能带子目录（划分过的数据是 train/x），父目录得先建出来
        if target.parent != out:
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    if write_classes:
        store.class_map.save(out / "classes.txt")
        store.class_map.save(out / "data.yaml")
    return out


# --------------------------------------------------------------------------- #
# COCO
# --------------------------------------------------------------------------- #
def load_coco(path: str | Path) -> LabelStore:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    cats = sorted(data.get("categories") or [], key=lambda c: int(c["id"]))
    cm = ClassMap([str(c.get("name", f"class_{c['id']}")) for c in cats])
    id_to_idx = {int(c["id"]): i for i, c in enumerate(cats)}
    store = LabelStore(class_map=cm, format="coco")
    store.meta["source_categories"] = {int(c["id"]): str(c.get("name")) for c in cats}
    for img in data.get("images") or []:
        width = int(img.get("width") or 0)
        height = int(img.get("height") or 0)
        name = Path(str(img.get("file_name") or img.get("id"))).stem
        store.add(name, [], width=width or None, height=height or None,
                  file_name=img.get("file_name"))
    id_to_name = {int(img.get("id")): Path(str(img.get("file_name") or img.get("id"))).stem
                  for img in data.get("images") or []}
    for ann in data.get("annotations") or []:
        name = id_to_name.get(int(ann.get("image_id", -1)))
        item = store.images.get(name) if name else None
        if item is None:
            continue
        x, y, w, h = (float(v) for v in ann.get("bbox", [0, 0, 0, 0]))
        iw = item.width or 0
        ih = item.height or 0
        if iw <= 0 or ih <= 0:
            continue
        det = Detection(
            class_id=id_to_idx.get(int(ann.get("category_id", -1)), 0),
            xywh=to_normalized((x, y, x + w, y + h), iw, ih),
            score=ann.get("score"),
            class_name=cm.name_of(id_to_idx.get(int(ann.get("category_id", -1)), 0)),
            attrs={k: ann[k] for k in ("iscrowd", "segmentation") if k in ann and k != "segmentation"},
        )
        item.detections.append(det)
    return store


def save_coco(store: LabelStore, out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    name_to_id: dict[str, int] = {}
    for idx, (name, item) in enumerate(sorted(store.images.items()), start=1):
        name_to_id[name] = idx
        file_name = item.file_name or Path(name).name
        images.append({
            "id": idx, "file_name": file_name,
            "width": int(item.width or 0), "height": int(item.height or 0),
        })
    ann_id = 1
    for name, item in sorted(store.images.items()):
        iw, ih = item.width or 0, item.height or 0
        if iw <= 0 or ih <= 0:
            continue
        for d in item.detections:
            x1, y1, x2, y2 = d.pixel_xyxy(iw, ih)
            annotations.append({
                "id": ann_id, "image_id": name_to_id[name], "category_id": int(d.class_id) + 1,
                "bbox": [round(x1, 2), round(y1, 2), round(max(0.0, x2 - x1), 2), round(max(0.0, y2 - y1), 2)],
                "area": round(max(0.0, x2 - x1) * max(0.0, y2 - y1), 2),
                "iscrowd": 0,
            })
            ann_id += 1
    categories = [{"id": i + 1, "name": n, "supercategory": "object"} for i, n in enumerate(store.class_map.names)]
    out.write_text(json.dumps({"images": images, "annotations": annotations, "categories": categories},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def save_coco_predictions(store: LabelStore, out_path: str | Path) -> Path:
    """COCO 预测结果格式（含 score），用于 pycocotools 评估。"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    name_to_id = {name: i for i, name in enumerate(sorted(store.images), start=1)}
    preds = []
    for name, item in sorted(store.images.items()):
        iw, ih = item.width or 0, item.height or 0
        if iw <= 0 or ih <= 0:
            continue
        for d in item.detections:
            x1, y1, x2, y2 = d.pixel_xyxy(iw, ih)
            preds.append({
                "image_id": name_to_id[name], "category_id": int(d.class_id) + 1,
                "bbox": [round(x1, 2), round(y1, 2), round(max(0.0, x2 - x1), 2), round(max(0.0, y2 - y1), 2)],
                "score": round(float(d.score if d.score is not None else 1.0), 5),
            })
    out.write_text(json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- #
# LabelMe
# --------------------------------------------------------------------------- #
def load_labelme(path: str | Path, class_map: ClassMap | None = None) -> LabelStore:
    p = Path(path)
    files = [p] if p.is_file() else sorted(p.glob("*.json"))
    cm = class_map or ClassMap([])
    store = LabelStore(class_map=cm, format="labelme")
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if "shapes" not in data:
            continue
        w = int(data.get("imageWidth") or 0)
        h = int(data.get("imageHeight") or 0)
        file_name = data.get("imagePath") or f.stem
        name = Path(file_name).stem
        item = store.add(name, [], width=w or None, height=h or None, file_name=file_name)
        if w <= 0 or h <= 0:
            continue
        for shape in data.get("shapes") or []:
            label = str(shape.get("label", "unknown"))
            pts = shape.get("points") or []
            if not pts:
                continue
            xs = [float(pt[0]) for pt in pts]
            ys = [float(pt[1]) for pt in pts]
            xyxy = (min(xs), min(ys), max(xs), max(ys))
            if xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]:
                continue
            cid = cm.id_of(label, create=True)
            item.detections.append(Detection(cid, to_normalized(xyxy, w, h), None, label,
                                             {"shape_type": shape.get("shape_type", "rectangle")}))
    return store


def save_labelme(store: LabelStore, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, item in store.images.items():
        iw, ih = item.width or 0, item.height or 0
        shapes = []
        if iw > 0 and ih > 0:
            for d in item.detections:
                x1, y1, x2, y2 = d.pixel_xyxy(iw, ih)
                shapes.append({
                    "label": store.class_map.name_of(d.class_id),
                    "points": [[round(x1, 2), round(y1, 2)], [round(x2, 2), round(y2, 2)]],
                    "group_id": None, "shape_type": "rectangle", "flags": {},
                })
        payload = {
            "version": "5.2.1", "flags": {}, "shapes": shapes,
            "imagePath": item.file_name or f"{name}.jpg",
            "imageData": None, "imageHeight": ih, "imageWidth": iw,
        }
        (out / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
CSV_HEADER = ["image", "class_id", "class_name", "cx", "cy", "w", "h", "score"]


def load_csv(path: str | Path, class_map: ClassMap | None = None) -> LabelStore:
    p = Path(path)
    cm = class_map or ClassMap([])
    store = LabelStore(class_map=cm, format="csv")
    with open(p, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            name = str(row.get("image", "")).strip()
            if not name:
                continue
            item = store.images.get(name) or store.add(name)
            cname = str(row.get("class_name") or "").strip()
            cid = int(float(row.get("class_id") or cm.id_of(cname or "unknown")))
            if cname:
                cm.id_of(cname, create=True)
            item.detections.append(Detection(
                cid, (float(row["cx"]), float(row["cy"]), float(row["w"]), float(row["h"])),
                None if not row.get("score") else float(row["score"]), cname,
            ))
    return store


def save_csv(store: LabelStore, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for name, item in sorted(store.images.items()):
            for d in item.detections:
                w.writerow([name, d.class_id, store.class_map.name_of(d.class_id),
                            f"{d.xywh[0]:.6f}", f"{d.xywh[1]:.6f}", f"{d.xywh[2]:.6f}", f"{d.xywh[3]:.6f}",
                            "" if d.score is None else f"{d.score:.4f}"])
    return out


# --------------------------------------------------------------------------- #
# 统一入口
# --------------------------------------------------------------------------- #
def detect_format(path: str | Path) -> str:
    p = Path(path)
    if p.is_file():
        if p.suffix.lower() == ".csv":
            return "csv"
        if p.suffix.lower() in (".json",):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return "labelme"
            if isinstance(data, dict) and "images" in data and "annotations" in data:
                return "coco"
            if isinstance(data, dict) and "shapes" in data:
                return "labelme"
            if isinstance(data, list):
                return "coco" if data and "image_id" in (data[0] or {}) else "csv"
            return "coco"
        if p.suffix.lower() in (".txt", ".yaml", ".yml"):
            return "yolo"
        raise ValueError(f"无法识别的标签文件：{p}")
    if p.is_dir():
        # 递归找：划分过的数据集标签在 labels/train、labels/val 里，
        # 只看一层会误判成「没有标签」
        if any(p.rglob("*.txt")):
            return "yolo"
        if any(p.rglob("*.json")):
            return "labelme"
        raise ValueError(f"目录 {p} 中没有 .txt/.json 标签")
    raise FileNotFoundError(p)


def load_labels(
    path: str | Path,
    fmt: str = "auto",
    class_map: ClassMap | None = None,
    image_sizes: dict[str, tuple[int, int]] | None = None,
    *,
    allow_empty: bool = False,
) -> LabelStore:
    """读标签。

    allow_empty=True 时，「目录里一个标签文件都没有」不算错误，返回空 store。
    用于「这个数据集还没标过」这种正常情况——应该报警，但不该让整条流水线挂掉。
    """
    fmt = (fmt or "auto").lower()
    if fmt == "auto":
        try:
            fmt = detect_format(path)
        except ValueError as exc:
            if not allow_empty:
                raise
            p = Path(path)
            if p.is_dir() and not any(p.rglob("*.txt")) and not any(p.rglob("*.json")):
                LOGGER.warning("%s；已按「没有任何标签」处理", exc)
                return LabelStore(class_map=class_map or ClassMap(names=[]), format="yolo")
            raise
    if fmt == "yolo":
        return load_yolo(path, class_map, image_sizes)
    if fmt == "coco":
        return load_coco(path)
    if fmt == "labelme":
        return load_labelme(path, class_map)
    if fmt == "csv":
        return load_csv(path, class_map)
    raise ValueError(f"不支持的标签格式：{fmt}（可选 {', '.join(FORMATS)}）")


def save_labels(store: LabelStore, out_path: str | Path, fmt: str = "yolo") -> Path:
    fmt = fmt.lower()
    if fmt == "yolo":
        return save_yolo(store, out_path)
    if fmt == "coco":
        p = Path(out_path)
        if p.suffix.lower() != ".json":
            p = p / "annotations.json"
        return save_coco(store, p)
    if fmt == "labelme":
        return save_labelme(store, out_path)
    if fmt == "csv":
        p = Path(out_path)
        if p.suffix.lower() != ".csv":
            p = p / "labels.csv"
        return save_csv(store, p)
    raise ValueError(f"不支持的标签格式：{fmt}")


# --------------------------------------------------------------------------- #
# 校验 / 统计
# --------------------------------------------------------------------------- #
def validate_store(store: LabelStore, max_boxes_per_image: int = 300) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for name, item in store.images.items():
        if not item.detections and not (item.width and item.height):
            issues.append({"level": "warn", "image": name, "code": "no_labels", "message": "无标签且无图像尺寸"})
        if len(item.detections) > max_boxes_per_image:
            issues.append({"level": "warn", "image": name, "code": "too_many_boxes",
                           "message": f"框数 {len(item.detections)} 超过阈值 {max_boxes_per_image}"})
        seen: list[tuple[int, Detection]] = []
        for idx, d in enumerate(item.detections):
            x, y, w, h = d.xywh
            if not all(math.isfinite(v) for v in (x, y, w, h)):
                issues.append({"level": "error", "image": name, "code": "nan",
                               "message": f"第 {idx} 个框含 NaN/Inf", "box": idx})
                continue
            if w <= 0 or h <= 0:
                issues.append({"level": "error", "image": name, "code": "zero_area",
                               "message": f"第 {idx} 个框面积 <= 0", "box": idx})
            x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
            if x < -0.01 or y < -0.01 or x > 1.01 or y > 1.01 or x1 < -0.02 or y1 < -0.02 or x2 > 1.02 or y2 > 1.02:
                issues.append({"level": "warn", "image": name, "code": "out_of_bounds",
                               "message": f"第 {idx} 个框越界 ({x:.3f},{y:.3f},{w:.3f},{h:.3f})", "box": idx})
            if w > 0.98 and h > 0.98:
                issues.append({"level": "info", "image": name, "code": "full_frame",
                               "message": f"第 {idx} 个框几乎覆盖整图", "box": idx})
            if d.class_id < 0 or d.class_id >= max(1, len(store.class_map)):
                issues.append({"level": "error", "image": name, "code": "bad_class",
                               "message": f"第 {idx} 个框类别 id={d.class_id} 超出类别表", "box": idx})
            for prev_idx, prev in seen:
                if d.class_id == prev.class_id and iou(d.xywh, prev.xywh) > 0.95:
                    issues.append({"level": "info", "image": name, "code": "duplicate",
                                   "message": f"第 {idx} 与第 {prev_idx} 个框几乎重合", "box": idx})
                    break
            seen.append((idx, d))
    return issues


def attach_image_sizes(store: LabelStore, images_source: Any) -> int:
    """用图片来源（目录 / 图片清单 / 路径列表）补齐标签的宽高。

    返回补齐数量。图片按 stem 与标签名匹配，匹配不到时再按 file_name 兜底。
    """
    from .images import image_size, resolve_images

    files = resolve_images(images_source)
    by_stem: dict[str, Path] = {}
    for p in files:
        by_stem.setdefault(p.stem, p)
    filled = 0
    for name, item in store.images.items():
        if item.width and item.height:
            continue
        p = by_stem.get(name)
        if p is None and item.file_name:
            cand = Path(item.file_name)
            p = by_stem.get(cand.stem)
        if p and p.exists():
            try:
                w, h = image_size(p)
            except Exception:
                continue
            item.width, item.height = w, h
            item.file_name = item.file_name or p.name
            filled += 1
    return filled
