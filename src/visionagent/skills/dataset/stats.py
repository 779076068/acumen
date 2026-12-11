"""dataset.stats：数据集体检（纯统计，不画图；可视化由 viz 模块负责）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill
from ...shared.geometry import area
from ...shared.images import IMAGE_EXTS, image_size, list_images
from ...shared.labels import LabelStore, load_labels
from .scan import resolve_image_inputs

CANCEL_EVERY = 50
ASPECT_ANOMALY = 3.0  # 宽高比 >3 或 <1/3 视为异常
TINY_AREA = 0.001  # 归一化面积 <0.1% 视为极小框（640x480 下约 17x17 px）


def _hist(values: list[int]) -> dict[str, int]:
    counts: dict[int, int] = {}
    for v in values:
        counts[int(v)] = counts.get(int(v), 0) + 1
    return {str(k): counts[k] for k in sorted(counts)}


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return round(ordered[mid], 6)
    return round((ordered[mid - 1] + ordered[mid]) / 2, 6)


class StatsParams(BaseModel):
    top_k: int = Field(20, ge=1, le=500, description="table 最多输出多少个类别（按框数降序）")


class DatasetStats(Skill):
    """对数据集或「图片目录 + 标签集合」做体检：规模、空图率、尺寸/类别分布、异常框。"""

    id = "dataset.stats"
    name = "数据集体检"
    category = "dataset"
    summary = "统计图片/标签规模、空图率、尺寸与类别分布、宽高比异常、极小框比例"
    Inputs = {
        "dataset": PortSpec(type="dir", required=False,
                            description="数据集目录（优先；缺 images/labels 时用下面的端口补）"),
        "images": PortSpec(type="image_set", required=False,
                           description="图片目录 / 单图 / 图片记录列表 / 清单 JSON（与 dataset 二选一）"),
        "labels": PortSpec(type="label_set", required=False, description="标签集合（可选）"),
    }
    Outputs = {
        "stats": PortSpec(type="json", description="结构化体检结果"),
        "table": PortSpec(type="table", description="每类一行 [{class,boxes,images,ratio}]"),
    }
    Params = StatsParams
    Tags = ["dataset", "stats", "audit"]
    TimeoutS = 1800

    def run(self, ctx, inputs: dict[str, Any], params: StatsParams) -> SkillResult:  # type: ignore[override]
        ds_value, images_value, labels_value = inputs.get("dataset"), inputs.get("images"), inputs.get("labels")
        if ds_value is None and images_value is None:
            raise InvalidInputError("dataset 与 images 至少提供一个")

        warnings: list[str] = []
        ds: Path | None = None
        images_root: Path | None = None
        labels_path: Path | None = None

        if ds_value is not None:
            ds = as_path(ds_value)
            if not ds.exists() or not ds.is_dir():
                raise InvalidInputError(f"数据集目录不存在：{ds}")
            if (ds / "images").is_dir():
                images_root = ds / "images"
            elif any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in ds.iterdir()):
                images_root = ds
            if (ds / "labels").is_dir():
                labels_path = ds / "labels"

        explicit_files: list[Path] | None = None
        if images_value is not None:
            if isinstance(images_value, (str, Path)) or hasattr(images_value, "abs_path"):
                p = as_path(images_value)
                if not p.exists():
                    raise InvalidInputError(f"图片路径不存在：{p}")
                if p.is_dir():
                    images_root = p
                else:
                    images_root = p.parent
                    explicit_files = [p] if p.suffix.lower() in IMAGE_EXTS else resolve_image_inputs(p)
            else:  # 图片记录列表 / {"images": [...]}
                try:
                    explicit_files = resolve_image_inputs(images_value)
                except InvalidInputError:
                    raise
                except Exception as exc:
                    raise InvalidInputError(f"解析图片输入失败：{exc}") from exc
        if labels_value is not None:
            labels_path = as_path(labels_value)
            if not labels_path.exists():
                raise InvalidInputError(f"标签路径不存在：{labels_path}")

        explicit_labels = labels_value is not None
        store: LabelStore | None = None
        if labels_path is not None:
            try:
                store = load_labels(labels_path)
            except Exception as exc:
                if explicit_labels:
                    raise InvalidInputError(f"读取标签失败（{labels_path}）：{exc}") from exc
                warnings.append(f"标签读取失败，仅统计图片：{exc}")

        # -- 图片尺寸 ---------------------------------------------------------
        files: list[Path] = []
        if explicit_files is not None:
            files = explicit_files
        elif images_root is not None:
            if not images_root.is_dir():
                raise InvalidInputError(f"图片端口需要目录：{images_root}")
            files = list_images(images_root, recursive=False)
            if not files:  # move 划分后根目录可能没有图片，退化为递归
                files = list_images(images_root, recursive=True)
        if not files and store is None:
            raise InvalidInputError("没有任何图片或标签可供统计")

        sizes: dict[str, tuple[int, int]] = {}
        widths: list[int] = []
        heights: list[int] = []
        total_bytes = 0
        unreadable = 0
        for idx, p in enumerate(files, start=1):
            if idx % CANCEL_EVERY == 0:
                ctx.check_cancel()
            try:
                w, h = image_size(p)
                total_bytes += p.stat().st_size
            except Exception:
                unreadable += 1
                continue
            sizes[p.stem] = (w, h)
            widths.append(w)
            heights.append(h)
        if unreadable:
            warnings.append(f"{unreadable} 张图片无法解码，未计入尺寸统计")

        # 标签里有尺寸但没给图片目录时，用标签自带尺寸兜底
        if store is not None:
            for name, item in store.images.items():
                if name not in sizes and item.width and item.height:
                    sizes[name] = (int(item.width), int(item.height))

        aspect_anomalies: list[str] = []
        for name, (w, h) in sizes.items():
            if not w or not h:
                continue
            ratio = w / h
            if ratio > ASPECT_ANOMALY or ratio < 1 / ASPECT_ANOMALY:
                aspect_anomalies.append(name)

        # -- 标签统计 ---------------------------------------------------------
        boxes_total = 0
        boxes_per_image: dict[str, int] = {}
        class_boxes: dict[str, int] = {}
        class_images: dict[str, int] = {}
        tiny = 0
        areas: list[float] = []
        if store is not None:
            for name, item in store.images.items():
                boxes_per_image[name] = len(item.detections)
                boxes_total += len(item.detections)
                seen: set[str] = set()
                for d in item.detections:
                    cname = store.class_map.name_of(d.class_id)
                    class_boxes[cname] = class_boxes.get(cname, 0) + 1
                    if cname not in seen:
                        class_images[cname] = class_images.get(cname, 0) + 1
                        seen.add(cname)
                    a = area(d.xywh)
                    areas.append(a)
                    if a < TINY_AREA:
                        tiny += 1

        all_images = set(sizes) | set(boxes_per_image)
        empty_images = sum(1 for n in all_images if boxes_per_image.get(n, 0) == 0)
        total_images = len(all_images)
        class_boxes = dict(sorted(class_boxes.items(), key=lambda kv: (-kv[1], kv[0])))
        class_images = dict(sorted(class_images.items(), key=lambda kv: (-kv[1], kv[0])))

        table = [
            {
                "class": cname,
                "boxes": n,
                "images": class_images.get(cname, 0),
                "ratio": round(n / boxes_total, 4) if boxes_total else 0.0,
            }
            for cname, n in list(class_boxes.items())[: params.top_k]
        ]

        missing_classes = (
            [n for n in store.class_map.names if n not in class_boxes] if store is not None else []
        )
        stats: dict[str, Any] = {
            "source": {
                "dataset": str(ds) if ds is not None else None,
                "images": str(images_root) if images_root is not None else "inline",
                "labels": str(labels_path) if labels_path is not None else None,
            },
            # -- 便捷字段（UI 卡片直接用） --
            "count": total_images,
            "images": total_images,
            "boxes": boxes_total,
            "classes": len(class_boxes),
            "empty_images": empty_images,
            "empty_ratio": round(empty_images / total_images, 4) if total_images else 0.0,
            # -- 明细 --
            "image_stats": {
                "count": len(sizes),
                "total_bytes": total_bytes,
                "width_hist": _hist(widths),
                "height_hist": _hist(heights),
                "avg_width": round(sum(widths) / len(widths), 2) if widths else None,
                "avg_height": round(sum(heights) / len(heights), 2) if heights else None,
                "unreadable": unreadable,
                "aspect_anomalies": len(aspect_anomalies),
                "aspect_anomaly_names": sorted(aspect_anomalies)[: params.top_k],
            },
            "label_stats": {
                "images": len(boxes_per_image),
                "boxes": boxes_total,
                "empty_images": sum(1 for v in boxes_per_image.values() if v == 0),
                "boxes_per_image_avg": round(boxes_total / len(boxes_per_image), 3)
                if boxes_per_image else 0.0,
                "boxes_per_image_max": max(boxes_per_image.values(), default=0),
            },
            "class_stats": {
                "count": len(class_boxes),
                "distribution": class_boxes,
                "per_class_images": class_images,
                "missing": missing_classes,
            },
            "box_stats": {
                "total": boxes_total,
                "tiny": tiny,
                "tiny_ratio": round(tiny / boxes_total, 4) if boxes_total else 0.0,
                "area_mean": round(sum(areas) / len(areas), 6) if areas else None,
                "area_median": _median(areas),
                "aspect_anomaly_threshold": ASPECT_ANOMALY,
                "tiny_area_threshold": TINY_AREA,
            },
            "warnings": warnings,
        }

        ctx.info(f"体检完成：{total_images} 图 / {boxes_total} 框 / {len(class_boxes)} 类")
        return SkillResult(
            outputs={"stats": stats, "table": table},
            metrics={
                "images": float(total_images),
                "boxes": float(boxes_total),
                "classes": float(len(class_boxes)),
                "empty_images": float(empty_images),
            },
            message=f"{total_images} 图 / {boxes_total} 框，空图率 {stats['empty_ratio']:.2%}",
            warnings=warnings,
        )


SKILLS = [DatasetStats]
