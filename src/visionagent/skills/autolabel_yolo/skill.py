"""autolabel.yolo：用「已有 YOLO 权重」把图片目录批量标成 YOLO 标签 + 预览 + 复核清单。

产物（全部落在 ``ctx.out_dir()`` 内）
------------------------------------
- ``labels/``     每图一个 YOLO txt + ``classes.txt`` + ``data.yaml``（label_set 产物）
- ``preview/``    叠框预览 ``<stem>_pred.jpg``（按框数降序取前 preview_limit 张，可空）
- ``summary.json``统计摘要（既是 json 端口，也是 report 文件产物）

设计要点
--------
- ``ultralytics`` 惰性导入；缺依赖抛 ``MissingDependencyError``，权重不在本地抛
  ``InvalidInputError``——**任何路径都不会触发联网下载**；
- ``backend="mock"`` 完全不依赖 ultralytics/torch，按「图片名 hash + seed」出确定性框，
  用于无权重演示与离线单测；
- 类别表以用户 ``class_names`` 为主，模型自带 names 中「实际出现的」按需追加，
  保证 class id 稳定且不因模型多出 80 类而污染用户类别表；
- 逐图处理、按批推理，长循环里上报进度并响应取消。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Sequence

from pydantic import BaseModel, Field

from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError, MissingDependencyError
from ...kernel.skill import Skill
from ...shared.draw import render_overlay
from ...shared.geometry import area, clip_xywh
from ...shared.images import image_size, iter_image_batches, resolve_images
from ...shared.labels import ClassMap, Detection, LabelStore, save_yolo
from . import detector

# 低置信度复核阈值下限（分数低于它进 low_confidence 表）
LOW_CONF_THRESHOLD = 0.5
# low_confidence 表最多返回多少条（避免万张图时输出爆炸）
LOW_CONF_OUTPUT_LIMIT = 1000
# 汇总/结果里的告警条数上限
WARNING_LIMIT = 200


# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #
class AutoLabelYoloParams(BaseModel):
    """autolabel.yolo 的参数（默认值即为推荐起手配置）。"""

    conf: float = Field(0.25, ge=0.0, le=1.0, description="置信度阈值，低于它的框直接丢弃")
    iou: float = Field(0.45, ge=0.0, le=1.0, description="NMS 的 IoU 阈值，越大保留的重叠框越多")
    imgsz: int = Field(640, ge=32, le=8192, description="推理输入尺寸（长边缩放到该值，必须是模型友好的尺寸）")
    device: str = Field("auto", description="推理设备：auto=有 CUDA 用 0 否则 cpu；也可填 cpu / 0 / cuda:1")
    max_det: int = Field(300, ge=1, le=10000, description="单张图最多输出多少个框（模型侧上限）")
    batch: int = Field(8, ge=1, le=256, description="每批送进模型的图片数，显存/内存不足时调小")
    backend: str = Field("auto", pattern="^(auto|ultralytics|mock)$",
                         description="推理后端：auto=有 ultralytics 且权重存在才真推理；mock=无权重演示/单测")
    save_preview: bool = Field(True, description="是否生成叠框预览图")
    preview_limit: int = Field(100, ge=0, le=10000, description="最多生成多少张预览图（按框数降序挑）")
    preview_max_side: int = Field(1280, ge=64, le=8192, description="预览图长边上限（像素），避免大图拖慢 UI")
    show_score: bool = Field(True, description="预览图上是否显示置信度分数")
    save_txt: bool = Field(True, description="是否写每图一个 YOLO txt；关闭时只写 classes.txt/data.yaml")
    agnostic_nms: bool = Field(False, description="是否跨类别做 NMS（类别互斥场景可开）")
    half: bool = Field(False, description="是否用 FP16 推理（仅在 GPU 上生效，CPU 会自动降级）")
    classes_filter: list[str] | None = Field(None, description="只保留这些类别名的框（按类名匹配，如 [\"person\",\"car\"]）")
    min_box_area: float = Field(0.0, ge=0.0, le=1.0, description="最小框面积（归一化 w*h），小于它的框丢弃")
    max_boxes_per_image: int = Field(300, ge=1, le=10000, description="单图框数硬上限，超出按置信度截断并告警")
    seed: int = Field(0, description="随机种子（mock 后端与可复现实验用）")
    mock_boxes_per_image: int = Field(2, ge=1, le=100, description="mock 后端每张图生成的框数")
    dry_run: bool = Field(False, description="空跑：只扫描图片与校验模型信息，不推理、不出框")
    tile: int | None = Field(None, ge=0, description="切片推理的切片边长（像素，如 640）；None 或 0 表示整图推理")
    tile_overlap: float = Field(0.2, ge=0.0, le=0.5, description="切片推理的重叠比例（0~0.5）")


# --------------------------------------------------------------------------- #
# 内部小类型
# --------------------------------------------------------------------------- #
@dataclass
class _Backend:
    """后端解析结果。"""

    name: str
    device: str
    weight: Path | None = None
    model_names: list[str] = field(default_factory=list)


class _WarningSink:
    """收集告警：同时写 ctx 日志、汇总进 summary、返回给引擎（有上限防刷屏）。"""

    def __init__(self, ctx, limit: int = WARNING_LIMIT):
        self._ctx = ctx
        self._limit = limit
        self.items: list[str] = []
        self.suppressed = 0

    def add(self, message: str) -> None:
        if len(self.items) < self._limit:
            self.items.append(message)
            self._ctx.warn(message)
        else:
            self.suppressed += 1

    def summary(self) -> list[str]:
        out = list(self.items)
        if self.suppressed:
            out.append(f"另有 {self.suppressed} 条告警未列出")
        return out


# --------------------------------------------------------------------------- #
# 输入归一化
# --------------------------------------------------------------------------- #
def _normalize_class_names(raw: Any) -> list[str]:
    """把 class_names 端口（列表 / {id: name} / {names: [...]} / 逗号串）归一成 list[str]。"""
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = [s.strip() for s in raw.replace(";", ",").split(",")]
        return [p for p in parts if p]
    if isinstance(raw, dict):
        if isinstance(raw.get("names"), (list, tuple, dict)):
            return _normalize_class_names(raw["names"])
        pairs: list[tuple[Any, str]] = []
        for k, v in raw.items():
            pairs.append((k, str(v).strip()))
        try:
            pairs.sort(key=lambda kv: int(kv[0]))
        except (TypeError, ValueError):
            pairs.sort(key=lambda kv: str(kv[0]))
        try:
            max_id = max(int(k) for k, _ in pairs)
        except (TypeError, ValueError):
            return [name for _, name in pairs if name]
        names = [f"class_{i}" for i in range(max_id + 1)]
        for k, name in pairs:
            if name:
                names[int(k)] = name
        return names
    if isinstance(raw, (list, tuple, set)):
        return [str(x).strip() for x in raw if str(x).strip()]
    raise InvalidInputError(f"class_names 类型不支持：{type(raw).__name__}（应为列表或字典）")


def _normalize_filter(raw: Any) -> set[str] | None:
    if not raw:
        return None
    if isinstance(raw, str):
        raw = [raw]
    names = {str(s).strip() for s in raw if str(s).strip()}
    return names or None


def _label_key(path: Path, used: set[str], warn: _WarningSink) -> str:
    """标签文件名去重：优先用图片 stem，重名时加后缀并告警（YOLO txt 按 stem 对应）。"""
    stem = path.stem or "image"
    key = stem
    n = 2
    while key in used:
        key = f"{stem}__{n}"
        n += 1
    if key != stem:
        warn.add(f"图片名重复：{path.name} 的标签键改为 {key}（否则 txt 会互相覆盖）")
    used.add(key)
    return key


def _missing_weight_message(model_ref: str) -> str:
    return (
        f"未找到本地权重 `{model_ref}`。离线环境不会触发 ultralytics 自动下载；"
        "请把 .pt/.onnx 放到 config.cache_dir/models 下（或传入本地路径），"
        "或使用 backend=mock 做无权重演示。"
    )


# --------------------------------------------------------------------------- #
# 后端准备 / 类别表
# --------------------------------------------------------------------------- #
def _prepare_backend(ctx, params: AutoLabelYoloParams, model_ref: str, user_names: Sequence[str]) -> _Backend:
    """决定走 ultralytics 还是 mock，并解析设备与权重路径。"""
    backend = str(params.backend or "auto").lower()
    if backend in ("auto", "ultralytics"):
        if not detector.ultralytics_available():
            raise MissingDependencyError("ultralytics", extra="yolo")
        weight = detector.resolve_weight(model_ref, ctx.config.cache_dir, ctx.config.home)
        if weight is None:
            raise InvalidInputError(_missing_weight_message(model_ref))
        device = detector.resolve_device(params.device)
        if params.half and device == "cpu":
            ctx.warn("half=True 在 CPU 上不可用，已按 half=False 执行")
        ctx.info(f"后端 ultralytics：权重 {weight.name}，device={device}")
        return _Backend(name="ultralytics", device=device, weight=weight)

    if backend == "mock":
        device = "cpu" if str(params.device or "auto").lower() == "auto" else str(params.device)
        names = list(user_names) or [detector.MOCK_DEFAULT_NAMES[0]]
        ctx.info(f"后端 mock：跳过模型加载，按图片名 hash 生成确定性框（device={device}）")
        return _Backend(name="mock", device=device, model_names=names)

    raise InvalidInputError(f"未知 backend：{params.backend!r}（可选 auto|ultralytics|mock）")


def _build_class_map(user_names: Sequence[str], model_names: Sequence[str]) -> ClassMap:
    """用户类别优先；没给用户类别时直接用模型自带类别表。"""
    if user_names:
        return ClassMap(list(user_names))
    if model_names:
        return ClassMap(list(model_names))
    return ClassMap([])


def _check_filter_names(allowed: set[str], class_map: ClassMap, model_names: Sequence[str],
                        warn: _WarningSink) -> None:
    known = set(class_map.names) | set(model_names)
    missing = sorted(n for n in allowed if n not in known)
    if missing:
        warn.add(f"classes_filter 中的 {missing} 不在类别表内，可能匹配不到任何框")


# --------------------------------------------------------------------------- #
# 逐图后处理
# --------------------------------------------------------------------------- #
def _class_name(det: Detection, model_names: Sequence[str]) -> str:
    if det.class_name:
        return det.class_name
    cid = int(det.class_id)
    if 0 <= cid < len(model_names):
        return model_names[cid]
    return f"class_{cid}"


def _finalize(
    dets: Iterable[Detection],
    class_map: ClassMap,
    model_names: Sequence[str],
    params: AutoLabelYoloParams,
    allowed: set[str] | None,
    key: str,
    warn: _WarningSink,
) -> list[Detection]:
    """过滤（置信度 / 类别 / 面积）→ 映射到最终类别表 → 按置信度截断到单图上限。"""
    out: list[Detection] = []
    for det in dets:
        name = _class_name(det, model_names)
        if det.score is not None and det.score < params.conf:
            continue
        if allowed is not None and name not in allowed:
            continue
        clipped = clip_xywh(det.xywh)
        if clipped[2] <= 1e-6 or clipped[3] <= 1e-6:
            continue
        if params.min_box_area and area(clipped) < params.min_box_area:
            continue
        cid = class_map.id_of(name, create=True)
        out.append(Detection(cid, clipped, det.score, name, dict(det.attrs)))
    out.sort(key=lambda d: (d.score if d.score is not None else -1.0), reverse=True)
    cap = max(1, int(params.max_boxes_per_image))
    if len(out) > cap:
        dropped = len(out) - cap
        out = out[:cap]
        warn.add(f"{key}: 框数超过 max_boxes_per_image={cap}，按置信度截断 {dropped} 个")
    return out


# --------------------------------------------------------------------------- #
# 预览
# --------------------------------------------------------------------------- #
def _write_previews(
    ctx,
    store: LabelStore,
    class_map: ClassMap,
    paths_by_key: dict[str, Path],
    params: AutoLabelYoloParams,
    warn: _WarningSink,
) -> int:
    """按框数降序给前 preview_limit 张非空图生成叠框图；单张失败只告警。"""
    out_dir = ctx.out_dir("preview")
    if not params.save_preview or params.preview_limit <= 0:
        return 0
    ranked = sorted(
        (item for item in store.images.values() if item.detections),
        key=lambda item: (-len(item.detections), item.name),
    )[: int(params.preview_limit)]
    made = 0
    for item in ranked:
        src = paths_by_key.get(item.name)
        if src is None:  # pragma: no cover - 防御
            continue
        out_path = out_dir / f"{item.name}_pred.jpg"
        try:
            render_overlay(
                src,
                item.detections,
                out_path,
                class_map,
                show_score=params.show_score,
                max_side=params.preview_max_side,
            )
            made += 1
        except Exception as exc:
            warn.add(f"{item.name}: 预览图生成失败（{type(exc).__name__}: {exc}）")
    return made


# --------------------------------------------------------------------------- #
# 统计
# --------------------------------------------------------------------------- #
def _score_stats(store: LabelStore) -> tuple[float, float]:
    scores = [d.score for item in store.images.values() for d in item.detections if d.score is not None]
    if not scores:
        return 0.0, 0.0
    return round(sum(scores) / len(scores), 4), round(float(median(scores)), 4)


def _count_empty(store: LabelStore) -> int:
    return sum(1 for item in store.images.values() if not item.detections)


# --------------------------------------------------------------------------- #
# Skill
# --------------------------------------------------------------------------- #
class YoloAutolabel(Skill):
    """已有 YOLO 权重 → 批量伪标签 + 叠框预览 + 低置信度复核清单。"""

    id = "autolabel.yolo"
    name = "YOLO 自动标注"
    category = "autolabel"
    version = "0.1.0"
    summary = "用已有 YOLO 权重批量出标签（YOLO txt + classes + data.yaml）、叠框预览与低置信度复核表"
    description = (
        "对图片目录按批推理，产出可直接用于训练/复核的 YOLO 标签集与预览图。"
        "离线优先：只在本地查找权重，绝不联网下载；无权重时可用 backend=mock 跑通全链路。"
    )
    Inputs = {
        "images": PortSpec(type="image_set", required=True,
                           description="待标注的图片目录、图片清单（dataset.scan 输出）或图片路径列表"),
        "model": PortSpec(type="model", required=False, default="yolo11n.pt",
                          description=".pt/.onnx 权重路径或官方模型名（离线时必须已在本地）"),
        "class_names": PortSpec(type="json", required=False, default=None,
                               description="类别名列表/字典；不传则用模型自带 names"),
    }
    Outputs = {
        "labels": PortSpec(type="label_set", description="YOLO txt 目录 + classes.txt + data.yaml"),
        "preview": PortSpec(type="image_dir", description="叠框预览图目录（按框数降序，可能为空）"),
        "summary": PortSpec(type="json", description="统计摘要（图片数/框数/类别分布/耗时等）"),
        "low_confidence": PortSpec(type="table", description="低置信度框清单，便于人工复核"),
        "report": PortSpec(type="file", description="summary 的 json 文件产物，可直接打开"),
    }
    Params = AutoLabelYoloParams
    Tags = ["autolabel", "yolo", "pretrained", "offline"]
    Needs = ["ultralytics"]
    Deterministic = True
    TimeoutS = 3600

    # -- 主流程 -----------------------------------------------------------
    def run(self, ctx, inputs: dict[str, Any], params: AutoLabelYoloParams) -> SkillResult:
        t0 = time.perf_counter()
        warn = _WarningSink(ctx)

        images = resolve_images(inputs["images"])
        if not images:
            raise InvalidInputError("输入里没有可识别的图片（支持目录、图片清单或路径列表）")
        total = len(images)
        model_ref = str(inputs.get("model") or "yolo11n.pt")
        user_names = _normalize_class_names(inputs.get("class_names"))
        source_label = images[0].parent.name if images else "输入"
        ctx.info(f"扫描到 {total} 张图片：{source_label}")
        if params.tile:
            ctx.warn(f"tile={params.tile} 是预留参数，当前版本整图推理（已忽略）")

        backend = _prepare_backend(ctx, params, model_ref, user_names)
        loaded = None
        if backend.name == "ultralytics":
            # dry_run 也要「加载模型信息」：权重已在本地校验过，这里只读 names
            loaded = detector.load_model(backend.weight, backend.device)  # type: ignore[arg-type]
            model_names = list(loaded.names)
            ctx.info(f"模型就绪：{backend.weight.name if backend.weight else model_ref}，类别数 {len(model_names)}")
        else:
            model_names = list(backend.model_names)

        class_map = _build_class_map(user_names, model_names)
        allowed = _normalize_filter(params.classes_filter)
        if allowed:
            _check_filter_names(allowed, class_map, model_names, warn)

        opts = detector.InferOptions(
            conf=params.conf,
            iou=params.iou,
            imgsz=params.imgsz,
            max_det=params.max_det,
            agnostic_nms=params.agnostic_nms,
            half=bool(params.half and backend.device != "cpu"),
            seed=params.seed,
            mock_boxes_per_image=params.mock_boxes_per_image,
        )

        # 图片尺寸 + 标签键（逐图处理，不把图片读进内存）
        sizes: dict[Path, tuple[int, int] | None] = {}
        keys: dict[Path, str] = {}
        paths_by_key: dict[str, Path] = {}
        used: set[str] = set()
        for path in images:
            key = _label_key(path, used, warn)
            keys[path] = key
            paths_by_key[key] = path
            try:
                sizes[path] = image_size(path)
            except Exception as exc:
                sizes[path] = None
                warn.add(f"{path.name}: 读取图片尺寸失败（{type(exc).__name__}），仍会写标签")

        store = LabelStore(class_map=class_map, format="yolo")
        store.meta.update({"skill": self.id, "model": model_ref, "backend": backend.name,
                           "device": backend.device, "imgsz": int(params.imgsz)})
        low_conf: list[dict[str, Any]] = []
        low_conf_total = 0
        # conf >= 0.5 时把低置信度区间上移（conf + 0.25，最高 0.95），避免低置信度表恒为空
        low_conf_threshold = (
            min(0.95, round(float(params.conf) + 0.25, 4))
            if float(params.conf) >= LOW_CONF_THRESHOLD
            else LOW_CONF_THRESHOLD
        )

        if params.dry_run:
            ctx.info("dry_run：跳过推理，只产出空标签集与摘要")
            done = 0
            for path in images:
                width, height = sizes[path] or (None, None)
                store.add(keys[path], [], width=width, height=height, file_name=path.name)
                done += 1
                ctx.progress(done, total, path.name)
                if done % 20 == 0:
                    ctx.check_cancel()
        else:
            done = 0
            mock_index = 0
            use_tile = bool(params.tile and int(params.tile) > 0)
            for batch in iter_image_batches(images, max(1, int(params.batch))):
                ctx.check_cancel()
                if use_tile:
                    raw_batch = [
                        detector.predict_tiled(
                            loaded if backend.name == "ultralytics" else None,
                            path,
                            opts,
                            tile_size=int(params.tile or 640),
                            overlap=float(params.tile_overlap),
                            mock_names=model_names,
                        )
                        for path in batch
                    ]
                elif backend.name == "ultralytics":
                    raw_batch = detector.predict(loaded, batch, opts)  # type: ignore[arg-type]
                else:
                    raw_batch = [
                        detector.mock_detections(path.stem, index=mock_index + i, names=model_names, opts=opts)
                        for i, path in enumerate(batch)
                    ]
                mock_index += len(batch)
                for path, raw_dets in zip(batch, raw_batch):
                    key = keys[path]
                    dets = _finalize(raw_dets, class_map, model_names, params, allowed, key, warn)
                    width, height = sizes[path] or (None, None)
                    store.add(key, dets, width=width, height=height, file_name=path.name)
                    for det in dets:
                        if det.score is None or det.score >= low_conf_threshold:
                            continue
                        low_conf_total += 1
                        low_conf.append({
                            "image": key,
                            "file_name": path.name,
                            "class_id": int(det.class_id),
                            "class_name": class_map.name_of(det.class_id),
                            "score": round(float(det.score), 4),
                            "xywh": [round(float(v), 6) for v in det.xywh],
                            "area": round(area(det.xywh), 6),
                        })
                    done += 1
                    ctx.progress(done, total, path.name)
                    if done % 20 == 0:
                        ctx.check_cancel()
            # 按置信度升序排序再截断，确保优先暴露最难的样本
            low_conf.sort(key=lambda r: (r["score"], r["image"]))
            low_conf = low_conf[:LOW_CONF_OUTPUT_LIMIT]

        if allowed and store.total_boxes() == 0:
            warn.add(f"classes_filter={sorted(allowed)} 过滤后没有任何框，请确认类名是否写对")

        # 产物：标签目录 / 预览目录 / 摘要文件
        labels_dir = ctx.out_dir("labels")
        if params.save_txt:
            save_yolo(store, labels_dir, write_classes=True)
        else:
            labels_dir.mkdir(parents=True, exist_ok=True)
            class_map.save(labels_dir / "classes.txt")
            class_map.save(labels_dir / "data.yaml")

        previews = _write_previews(ctx, store, class_map, paths_by_key, params, warn)
        elapsed = round(time.perf_counter() - t0, 3)

        counts = store.class_counts()
        conf_mean, conf_median = _score_stats(store)
        boxes = store.total_boxes()
        empty_images = _count_empty(store)
        summary: dict[str, Any] = {
            "skill": self.id,
            "dry_run": bool(params.dry_run),
            "backend": backend.name,
            "model": model_ref,
            "model_file": backend.weight.name if backend.weight else None,
            "device": backend.device,
            "imgsz": int(params.imgsz),
            "conf": float(params.conf),
            "iou": float(params.iou),
            "seed": int(params.seed),
            "images": total,
            "boxes": boxes,
            "empty_images": empty_images,
            "classes": {"nc": len(class_map), "names": class_map.names, "counts": counts},
            "per_class_boxes": counts,
            "conf_mean": conf_mean,
            "conf_median": conf_median,
            "low_conf_threshold": round(low_conf_threshold, 4),
            "low_conf_total": low_conf_total,
            "low_conf_boxes": low_conf[: max(int(params.preview_limit), 0)],
            "previews": previews,
            "elapsed_s": elapsed,
            "box_area_filtered": bool(params.min_box_area),
            "warnings": warn.summary(),
        }

        labels_art = ctx.save_artifact(
            labels_dir, kind="label_set",
            meta={"format": "yolo", "classes": len(class_map), "images": total, "boxes": boxes},
        )
        preview_art = ctx.save_artifact(_ensure_preview_dir(ctx), kind="image_dir", meta={"previews": previews})
        summary["artifacts"] = {"labels": labels_art.path, "preview": preview_art.path}
        report_art = ctx.save_json("summary.json", summary, kind="file")
        # 再写一次：让 summary.json 文件内也带上它自己的相对路径（内容保持一致，仅多一个字段）
        summary["artifacts"]["report"] = report_art.path
        report_art = ctx.save_json("summary.json", summary, kind="file")

        metrics = {
            "images": float(total),
            "boxes": float(boxes),
            "empty_images": float(empty_images),
            "classes": float(len(class_map)),
            "conf_mean": float(conf_mean),
            "elapsed_s": float(elapsed),
            "previews": float(previews),
            "low_conf_boxes": float(low_conf_total),
            "warnings": float(len(warn.items)),
        }
        message = (
            f"{'空跑' if params.dry_run else '已标注'} {total} 张，共 {boxes} 框，"
            f"{empty_images} 张空图（backend={backend.name}, device={backend.device}, {elapsed}s）"
        )
        if not params.dry_run:
            message += f"，预览 {previews} 张，待复核 {low_conf_total} 框"
        return SkillResult(
            outputs={
                "labels": labels_art,
                "preview": preview_art,
                "summary": summary,
                "low_confidence": low_conf,
                "report": report_art,
            },
            metrics=metrics,
            message=message,
            warnings=warn.summary(),
        )


def _ensure_preview_dir(ctx) -> Path:
    """预览目录（提前创建，保证空目录也能登记为 image_dir 产物）。"""
    return ctx.out_dir("preview")


SKILLS = [YoloAutolabel]
