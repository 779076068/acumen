"""label.convert：标签格式互转（YOLO / COCO / LabelMe / CSV）。

内部统一走 `shared.labels` 的 LabelStore：读入任意格式 → 内存规范化 → 写出目标格式。
YOLO/LabelMe 需要图像宽高才能正确换算像素坐标，可用 `image_sizes_from` 指定图片目录补齐。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill
from ...shared.images import image_size, list_images
from ...shared.labels import (
    ClassMap,
    LabelStore,
    attach_image_sizes,
    load_labels,
    save_labels,
)


class ConvertParams(BaseModel):
    from_format: Literal["auto", "yolo", "coco", "labelme", "csv"] = Field(
        "auto", description="源格式；auto 时按目录/文件特征识别"
    )
    to_format: Literal["yolo", "coco", "labelme", "csv"] = Field("yolo", description="目标格式")
    class_names: list[str] | None = Field(None, description="显式类别表（YOLO/txt 缺 classes.txt 时用）")
    image_sizes_from: str | None = Field(
        None, description="图片目录路径字符串：用于补齐宽高（COCO/LabelMe 互转必需）"
    )


def _unmapped_ids(store: LabelStore) -> list[int]:
    """返回落在类别表之外、只能退化成 class_N 的 id。"""
    limit = max(1, len(store.class_map))
    ids = {d.class_id for item in store.images.values() for d in item.detections}
    return sorted(i for i in ids if i < 0 or i >= limit)


def read_store(path: str | Path, fmt: str = "auto", class_names: list[str] | None = None,
               image_sizes: dict[str, tuple[int, int]] | None = None,
               allow_empty: bool = False) -> LabelStore:
    """统一读入，失败抛 InvalidInputError（供 io/validate/merge/statistics 复用）。"""
    p = Path(path)
    if not p.exists():
        raise InvalidInputError(f"标签路径不存在：{p}")
    preset = ClassMap(class_names) if class_names else None
    try:
        store = load_labels(p, fmt=fmt, class_map=preset, image_sizes=image_sizes,
                             allow_empty=allow_empty)
    except Exception as exc:
        raise InvalidInputError(f"读取标签失败（{p}, format={fmt}）：{exc}") from exc
    if not store.images and not allow_empty:
        raise InvalidInputError(f"标签为空（{p}, format={fmt}）：没有任何图片/标注记录")
    return store


def image_sizes_of(dir_path: str | Path) -> dict[str, tuple[int, int]]:
    """扫描图片目录得到 {stem: (w, h)}；读不出的图片跳过。"""
    d = Path(dir_path)
    if not d.exists():
        raise InvalidInputError(f"图片目录不存在：{d}")
    sizes: dict[str, tuple[int, int]] = {}
    for p in list_images(d):
        try:
            sizes[p.stem] = image_size(p)
        except Exception:
            continue
    if not sizes:
        raise InvalidInputError(f"{d} 下没有可读图片，无法补齐尺寸")
    return sizes


class LabelConvert(Skill):
    """YOLO / COCO / LabelMe / CSV 标签互转，保持类别映射。"""

    id = "label.convert"
    name = "标签格式互转"
    category = "label"
    summary = "YOLO / COCO / LabelMe / CSV 标签互转，统计转换前后框数与类别数"
    Inputs = {
        "labels": PortSpec(type="label_set", required=True, description="源标签集合（目录或 COCO json / CSV）"),
    }
    Outputs = {
        "labels": PortSpec(type="label_set", description="目标格式的标签集合（yolo 目录含 classes.txt+data.yaml）"),
        "summary": PortSpec(type="json", description="转换摘要：格式、框数、类别数、告警"),
    }
    Params = ConvertParams
    Tags = ["label", "convert", "yolo", "coco", "labelme"]
    TimeoutS = 1200

    def run(self, ctx, inputs: dict[str, Any], params: ConvertParams) -> SkillResult:  # type: ignore[override]
        src = as_path(inputs["labels"])
        warnings: list[str] = []

        image_sizes: dict[str, tuple[int, int]] | None = None
        sizes_dir: Path | None = None
        if params.image_sizes_from:
            sizes_dir = Path(params.image_sizes_from)
            image_sizes = image_sizes_of(sizes_dir)

        store = read_store(src, params.from_format, params.class_names, image_sizes)
        if sizes_dir is not None:
            attach_image_sizes(store, sizes_dir)  # COCO/LabelMe 自带尺寸缺失时补齐

        boxes_before = store.total_boxes()
        classes_before = len(store.class_map)
        unmapped = _unmapped_ids(store)
        if unmapped:
            warnings.append(
                f"{len(unmapped)} 个类别 id 无法映射到类别表（{', '.join(map(str, unmapped[:8]))}），"
                "已退化为 class_N 名称"
            )
        missing_size = [n for n, it in store.images.items() if not (it.width and it.height)]
        if missing_size and params.to_format in ("coco", "labelme"):
            warnings.append(
                f"{len(missing_size)} 张图缺少宽高，{params.to_format} 会丢失这些图的框；"
                "请用 image_sizes_from 指定图片目录"
            )

        out_base = ctx.out_dir(f"labels_{params.to_format}")
        out_path = save_labels(store, out_base, fmt=params.to_format)
        boxes_written = store.total_boxes()

        boxes_reloaded: int | None = None
        try:
            back = load_labels(out_path if out_path.is_file() else out_base, fmt=params.to_format)
            boxes_reloaded = back.total_boxes()
        except Exception as exc:  # 回读失败只告警，不掩盖已产出的文件
            warnings.append(f"回读校验失败：{exc}")
        if boxes_reloaded is not None and boxes_reloaded != boxes_written:
            warnings.append(
                f"回读框数（{boxes_reloaded}）与写出框数（{boxes_written}）不一致，"
                "通常是缺少图像宽高导致"
            )

        art = ctx.save_artifact(
            out_base,
            kind="label_set",
            meta={
                "format": params.to_format,
                "images": len(store.images),
                "boxes": boxes_written,
                "classes": store.class_map.names,
            },
            name=f"labels_{params.to_format}",
        )

        summary = {
            "source": str(src),
            "from_format": params.from_format,
            "to_format": params.to_format,
            "output": str(out_path),
            "images": len(store.images),
            "boxes_before": boxes_before,
            "boxes_written": boxes_written,
            "boxes_reloaded": boxes_reloaded,
            "classes_before": classes_before,
            "classes_after": len(store.class_map),
            "class_names": store.class_map.names,
            "unmapped_ids": unmapped,
            "warnings": warnings,
        }
        ctx.info(f"转换 {params.from_format} → {params.to_format}：{len(store.images)} 图 / {boxes_written} 框")
        return SkillResult(
            outputs={"labels": art, "summary": summary},
            metrics={"images": float(len(store.images)), "boxes": float(boxes_written),
                     "classes": float(len(store.class_map))},
            message=f"{params.from_format}→{params.to_format}：{len(store.images)} 图 / {boxes_written} 框",
            warnings=warnings,
        )


SKILLS = [LabelConvert]
