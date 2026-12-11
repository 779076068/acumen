"""viz.overlay —— 逐图叠框，生成可直接查看的预览图目录。

本模块同时提供 ``viz.*`` 包内共用的标签读取/索引工具（``load_label_store`` /
``StemIndex`` / ``safe_stem`` / ``fit_max_side``），避免每个可视化 skill 重复实现
同一套容错逻辑；这些工具不对外暴露为 skill。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill
from ...shared.draw import draw_detections, render_overlay
from ...shared.images import open_rgb, resolve_images, save_image, thumbnail
from ...shared.labels import Detection, ImageLabels, LabelStore, load_labels

_UNSAFE_NAME = re.compile(r'[\\/:*?"<>|\s]+')


# --------------------------------------------------------------------------- #
# 包内公用工具
# --------------------------------------------------------------------------- #
def load_label_store(value: Any, *, required: bool = True, ctx=None) -> LabelStore:
    """容错加载标签集合。

    - 路径不存在：``required=True`` 抛 ``InvalidInputError``，否则按空集降级；
    - 空目录 / 无法识别的格式 / 坏文件：降级为空集并记 warning（不中断流程）。
    """
    empty = LabelStore(format="yolo")
    if value is None:
        if required:
            raise InvalidInputError("缺少必需的标签输入 labels")
        return empty
    try:
        path = as_path(value)
    except InvalidInputError:
        if required:
            raise
        return empty
    if not path.exists():
        if required:
            raise InvalidInputError(f"标签路径不存在：{path}")
        if ctx is not None:
            ctx.warn(f"标签路径不存在，按空标签处理：{path}")
        return empty
    if path.is_dir() and not any(path.glob("*.txt")) and not any(path.glob("*.json")):
        if ctx is not None:
            ctx.warn(f"标签目录中没有 .txt/.json，按空标签处理：{path}")
        return empty
    try:
        return load_labels(path)
    except Exception as exc:  # noqa: BLE001 - 任何格式问题都不应让可视化整体失败
        if required:
            raise InvalidInputError(f"标签无法解析：{path}（{exc}）") from exc
        if ctx is not None:
            ctx.warn(f"标签无法解析，按空标签处理：{path}（{exc}）")
        return empty


class StemIndex:
    """按 stem（大小写不敏感）索引 LabelStore，避免 O(n²) 的逐图线性查找。"""

    def __init__(self, store: LabelStore):
        self.store = store
        self._exact: dict[str, ImageLabels] = dict(store.images)
        self._lower: dict[str, ImageLabels] = {}
        for key in sorted(store.images):
            self._lower.setdefault(Path(key).stem.lower(), store.images[key])

    def get(self, stem: str) -> ImageLabels | None:
        item = self._exact.get(stem)
        if item is None:
            item = self._lower.get(Path(stem).stem.lower())
        return item

    def has_entry(self, stem: str) -> bool:
        return self.get(stem) is not None

    def detections(self, stem: str) -> list[Detection]:
        item = self.get(stem)
        return list(item.detections) if item is not None else []

    def count(self, stem: str) -> int:
        item = self.get(stem)
        return len(item.detections) if item is not None else 0


def mean_score(detections: list[Detection]) -> float:
    """检测框平均置信度；无分数时返回 -1.0（便于排序时垫底）。"""
    scores = [d.score for d in detections if d.score is not None]
    if not scores:
        return -1.0
    return round(sum(scores) / len(scores), 6)


def safe_stem(name: str, used: dict[str, int] | None = None) -> str:
    """把任意文件名转成安全的产物名；``used`` 用于同 stem 去重（img.jpg / img.png）。"""
    base = _UNSAFE_NAME.sub("_", Path(name).stem).strip("._")[:80] or "image"
    if used is None:
        return base
    n = used.get(base, 0) + 1
    used[base] = n
    return base if n == 1 else f"{base}-{n}"


def fit_max_side(img, max_side: int | None):
    """长边超过 max_side 时等比缩小（max_side 为 0/None 表示不缩放）。"""
    if max_side and max(img.size) > max_side:
        return thumbnail(img, int(max_side))
    return img


def resolve_image_list(value: Any) -> list[Path]:
    """解析 image_set 输入（目录/单图/路径列表/记录列表/dataset.scan 结果）。

    薄包装 ``shared.images.resolve_images``：当前实现对 ``{"images": [...]}`` 会走
    ``_from_entry(list)`` 而抛 InvalidInputError（_from_entry 未处理 list），
    这里先把这层壳摊平；shared 修好后本包装依然成立。
    """
    if isinstance(value, dict) and not any(
        value.get(key) for key in ("abs_path", "path", "file", "file_path", "image")
    ):
        if isinstance(value.get("images"), (list, tuple)):
            value = list(value["images"])
    return resolve_images(value)


def render_single(
    src: str | Path,
    detections: list[Detection],
    out_path: str | Path,
    class_map=None,
    *,
    show_score: bool = True,
    max_side: int = 1600,
    thickness: int | None = None,
) -> Path:
    """渲染一张叠框图。

    默认走 ``shared.draw.render_overlay``；仅当显式指定 ``thickness`` 时用同一套
    shared 原语（open_rgb/thumbnail/draw_detections/save_image）复刻该流程，
    因为 render_overlay 不支持自定义线宽。
    """
    if thickness is None:
        return render_overlay(
            src,
            detections,
            out_path,
            class_map,
            show_score=show_score,
            max_side=max_side or None,
        )
    img = fit_max_side(open_rgb(src), max_side)
    draw_detections(img, detections, class_map, show_score=show_score, thickness=thickness)
    return save_image(img, out_path)


# --------------------------------------------------------------------------- #
# Skill
# --------------------------------------------------------------------------- #
class OverlayParams(BaseModel):
    max_images: int = Field(200, ge=1, le=20000, description="最多渲染多少张图片")
    show_score: bool = Field(True, description="标签上是否显示置信度")
    max_side: int = Field(1600, ge=0, le=8000, description="预览图长边上限（0 表示不缩放）")
    only_with_boxes: bool = Field(False, description="只渲染有框的图片")
    sort_by: str = Field(
        "name", pattern="^(name|boxes_desc)$", description="排序方式：name（文件名）| boxes_desc（框数降序）"
    )
    thickness: int | None = Field(
        None, ge=1, le=32, description="框线宽度（None 表示按图片尺寸自适应）"
    )


class VizOverlay(Skill):
    """把每张图的标签框画出来，产出一个可直接浏览的预览目录。

    按图片 stem 匹配标签；没有标签文件的图片按"空框"处理而不是跳过，
    这样总览时不会漏掉漏标图片。单张图片解码失败只累加 failed，不中断批处理。
    """

    id = "viz.overlay"
    name = "单图叠框预览"
    category = "viz"
    summary = "逐图把标签框画到原图上，输出预览图目录与渲染统计"
    Inputs = {
        "images": PortSpec(type="image_set", required=True,
                           description="图片目录 / 图片路径列表 / dataset.scan 输出"),
        "labels": PortSpec(type="label_set", required=True,
                           description="标签目录/文件（YOLO/COCO/LabelMe/CSV，自动识别）"),
    }
    Outputs = {
        "images": PortSpec(type="image_dir", description="叠框预览图目录"),
        "summary": PortSpec(type="json", description="渲染统计（rendered/failed/boxes/...）"),
    }
    Params = OverlayParams
    Tags = ["viz", "overlay", "preview"]
    TimeoutS = 1800

    def run(self, ctx, inputs: dict[str, Any], params: OverlayParams) -> SkillResult:
        store = load_label_store(inputs.get("labels"), required=True, ctx=ctx)
        index = StemIndex(store)

        # image_set：目录 / 单图 / 路径列表 / dataset.scan 的 {"images": [...]} 都能吃
        files = resolve_image_list(inputs["images"])
        if not files:
            ctx.warn("图片输入为空，未渲染任何图片")
        counts = {p: index.count(p.stem) for p in files}
        if params.sort_by == "boxes_desc":
            files.sort(key=lambda p: (-counts[p], p.name))
        else:
            files.sort(key=lambda p: p.name)
        if params.only_with_boxes:
            files = [p for p in files if counts[p] > 0]
        if len(files) > params.max_images:
            ctx.info(f"共 {len(files)} 张图片，按 max_images={params.max_images} 截断")
            files = files[: params.max_images]

        out_dir = ctx.out_dir("overlay")
        rendered = failed = box_total = missing = 0
        failures: list[str] = []
        used: dict[str, int] = {}
        total = len(files)

        for i, src in enumerate(files, 1):
            ctx.check_cancel()
            dets = index.detections(src.stem)
            if not index.has_entry(src.stem):
                missing += 1
            target = out_dir / f"{safe_stem(src.name, used)}.jpg"
            try:
                render_single(
                    src,
                    dets,
                    target,
                    store.class_map,
                    show_score=params.show_score,
                    max_side=params.max_side,
                    thickness=params.thickness,
                )
            except Exception as exc:  # noqa: BLE001 - 单张失败不中断
                failed += 1
                failures.append(f"{src.name}: {exc}")
                ctx.warn(f"渲染失败 {src.name}：{exc}")
                try:
                    target.unlink()
                except OSError:
                    pass
            else:
                rendered += 1
                box_total += len(dets)
            if total and (i % 20 == 0 or i == total):
                ctx.progress(i, total, "叠框渲染")

        summary = {
            "rendered": rendered,
            "failed": failed,
            "boxes": box_total,
            "images_missing_labels": missing,
            "considered": total,
            "max_images": params.max_images,
            "sort_by": params.sort_by,
            "only_with_boxes": params.only_with_boxes,
        }
        art = ctx.save_artifact(out_dir, kind="image_dir",
                                meta={"rendered": rendered, "failed": failed, "boxes": box_total})
        summary_art = ctx.save_json("summary.json", summary)
        ctx.info(f"叠框完成：{rendered} 张，{box_total} 个框，失败 {failed} 张")
        return SkillResult(
            outputs={"images": art, "summary": summary},
            metrics={
                "rendered": float(rendered),
                "failed": float(failed),
                "boxes": float(box_total),
                "images_missing_labels": float(missing),
            },
            artifacts=[summary_art],
            message=f"已渲染 {rendered} 张，框 {box_total} 个，失败 {failed} 张",
            warnings=failures[:10],
        )


SKILLS = [VizOverlay]
