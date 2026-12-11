"""label.io：标签读写与格式探测（小工具）。

- `detect`：只识别格式与文件数，不解析全部内容；
- `read`：任意格式 → 统一 LabelStore → 另存为 YOLO 目录（输出 label_set 端口）；
- `write`：把内联 payload（或已有标签）写成指定格式。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill
from ...shared.labels import (
    ClassMap,
    Detection,
    LabelStore,
    attach_image_sizes,
    detect_format,
    save_labels,
)
from .convert import read_store


class IoParams(BaseModel):
    format: Literal["auto", "yolo", "coco", "labelme", "csv"] = Field(
        "auto", description="目标/源格式；auto 表示按路径特征识别"
    )
    action: Literal["read", "write", "detect"] = Field("detect", description="操作类型")
    payload: Any = Field(
        None,
        description="write 时的内联标签：list[{image,class_id|class_name,xywh|bbox}] "
                    "或 {images:[{name,detections:[...]}]}",
    )


def _count_files(p: Path) -> tuple[int, list[str]]:
    if p.is_file():
        return 1, [p.name]
    names = sorted(
        x.name for x in p.iterdir()
        if x.is_file() and x.suffix.lower() in (".txt", ".json", ".csv")
        and x.name not in ("classes.txt", "classmap.json", "data.yaml", "meta.json")
    )
    return len(names), names[:10]


def _store_from_payload(payload: Any, class_map: ClassMap) -> LabelStore:
    store = LabelStore(class_map=class_map, format="yolo")
    if isinstance(payload, dict) and "images" in payload:
        for item in payload.get("images") or []:
            name = str(item.get("name") or item.get("image") or "").strip()
            if not name:
                continue
            dets = [Detection.from_dict(d) for d in item.get("detections") or []]
            for d in dets:
                d.class_name = class_map.name_of(d.class_id)
            store.add(name, dets,
                      width=item.get("width"), height=item.get("height"),
                      file_name=item.get("file_name"))
        return store
    if isinstance(payload, list):
        for row in payload:
            if not isinstance(row, dict):
                continue
            name = str(row.get("image") or row.get("name") or "").strip()
            if not name:
                continue
            item = store.images.get(name) or store.add(name)
            det = Detection.from_dict(row)
            if row.get("class_name") and not row.get("class_id"):
                det.class_id = class_map.id_of(str(row["class_name"]), create=True)
            det.class_name = class_map.name_of(det.class_id)
            item.detections.append(det)
        return store
    raise InvalidInputError("payload 必须是 list[dict] 或 {images:[...]} 结构")


class LabelIO(Skill):
    """标签读写与格式探测：detect 只看格式，read 统一成 YOLO 输出，write 落指定格式。"""

    id = "label.io"
    name = "标签读写/探测"
    category = "label"
    summary = "探测标签格式、把任意格式读成标准 LabelStore（另存 YOLO）、按格式写出"
    Inputs = {
        "labels": PortSpec(type="label_set", required=False, description="标签路径（read/detect 用）"),
        "images": PortSpec(type="image_dir", required=False, description="图片目录（补齐尺寸用）"),
    }
    Outputs = {
        "labels": PortSpec(type="label_set", required=False, description="read/write 产出的标签集合（detect 时为 null）"),
        "info": PortSpec(type="json", description="格式、文件数、图片/框数、输出路径"),
    }
    Params = IoParams
    Tags = ["label", "io", "detect"]
    TimeoutS = 600

    def run(self, ctx, inputs: dict[str, Any], params: IoParams) -> SkillResult:  # type: ignore[override]
        labels_value = inputs.get("labels")
        images_value = inputs.get("images")
        src = as_path(labels_value) if labels_value is not None else None

        if params.action == "detect":
            if src is None:
                raise InvalidInputError("detect 需要 labels 输入")
            if not src.exists():
                raise InvalidInputError(f"标签路径不存在：{src}")
            try:
                fmt = detect_format(src)
            except Exception as exc:
                raise InvalidInputError(f"无法识别标签格式（{src}）：{exc}") from exc
            count, names = _count_files(src)
            info = {
                "action": "detect",
                "path": str(src),
                "format": fmt,
                "kind": "file" if src.is_file() else "dir",
                "files": count,
                "sample": names,
                "has_classes_txt": (src / "classes.txt").is_file() if src.is_dir() else False,
            }
            ctx.info(f"识别到 {fmt} 格式，{count} 个标签文件")
            return SkillResult(outputs={"labels": None, "info": info},
                               metrics={"files": float(count)}, message=f"{fmt} · {count} 个文件")

        if params.action == "read":
            if src is None:
                raise InvalidInputError("read 需要 labels 输入")
            store = read_store(src, params.format)
            if images_value is not None:
                img_dir = as_path(images_value)
                if not img_dir.exists():
                    raise InvalidInputError(f"图片目录不存在：{img_dir}")
                attach_image_sizes(store, img_dir)
            out_dir = ctx.out_dir("labels")
            save_labels(store, out_dir, fmt="yolo")
            art = ctx.save_artifact(
                out_dir, kind="label_set",
                meta={"source_format": params.format, "images": len(store.images),
                      "boxes": store.total_boxes()},
                name="labels_read",
            )
            info = {
                "action": "read",
                "path": str(src),
                "format": params.format,
                "images": len(store.images),
                "boxes": store.total_boxes(),
                "classes": store.class_map.names,
                "out": str(out_dir),
            }
            ctx.info(f"read：{len(store.images)} 图 / {store.total_boxes()} 框 → {out_dir}")
            return SkillResult(
                outputs={"labels": art, "info": info},
                metrics={"images": float(len(store.images)), "boxes": float(store.total_boxes())},
                message=f"读入 {len(store.images)} 图 / {store.total_boxes()} 框",
            )

        # -- write ------------------------------------------------------------
        fmt = "yolo" if params.format == "auto" else params.format
        class_map = ClassMap([])
        if params.payload is not None:
            store = _store_from_payload(params.payload, class_map)
        elif src is not None:
            store = read_store(src, params.format)
        else:
            raise InvalidInputError("write 需要 payload 或 labels 输入")

        out_base = ctx.out_dir(f"labels_{fmt}")
        out_path = save_labels(store, out_base, fmt=fmt)
        art = ctx.save_artifact(
            out_base, kind="label_set",
            meta={"format": fmt, "images": len(store.images), "boxes": store.total_boxes()},
            name=f"labels_{fmt}",
        )
        info = {
            "action": "write",
            "format": fmt,
            "images": len(store.images),
            "boxes": store.total_boxes(),
            "classes": store.class_map.names,
            "out": str(out_path),
        }
        ctx.info(f"write：{len(store.images)} 图 / {store.total_boxes()} 框 → {out_path}")
        return SkillResult(
            outputs={"labels": art, "info": info},
            metrics={"images": float(len(store.images)), "boxes": float(store.total_boxes())},
            message=f"写出 {fmt}：{len(store.images)} 图 / {store.total_boxes()} 框",
        )


SKILLS = [LabelIO]
