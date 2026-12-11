"""eval.detect：检测评估（P/R/F1 + mAP50 + mAP50-95 + PR 曲线）。

两种用法：
1. **已有预测**：`gt` + `pred` 两个标签集合直接评估；
2. **先推理再评估**：只给 `images` + `model`，本 skill 自己跑一次最小推理
   （ultralytics 或 mock），再评估（不 import 别人的 skill，避免交叉依赖）。

指标实现全部在 `metrics.py`（纯函数），这里只负责 I/O、推理和产物落盘。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError, MissingDependencyError, VisionAgentError
from ...kernel.skill import Skill
from ...shared.chart import bar_chart, confusion_matrix, pr_curve
from ...shared.images import image_size, resolve_images
from ...shared.labels import (
    ClassMap,
    Detection,
    LabelStore,
    load_labels,
    save_labels,
)
from .metrics import confusion_matrix_from_stores, evaluate_store

SIMPLIFIED_NOTE = (
    "简化版 COCO 评估：逐图逐类贪心一对一匹配（IoU>=阈值）、101 点 AP 插值、"
    "mAP50-95 为 0.5:0.05:0.95 十阈值平均；未实现 iscrowd/ignore、"
    "small/medium/large 分段与 Hungarian 匹配。"
)


# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #
class EvalDetectParams(BaseModel):
    """评估参数。"""

    iou_threshold: float = Field(0.5, gt=0.0, le=1.0, description="匹配 IoU 阈值（用于 P/R/F1 工作点）")
    conf_threshold: float = Field(0.001, ge=0.0, le=1.0, description="低于该置信度的预测直接丢弃")
    max_dets: int = Field(100, ge=1, le=1000, description="每图最多参与评估的预测数")
    backend: Literal["auto", "ultralytics", "mock"] = Field(
        "auto", description="推理后端：已有 pred 时忽略；无 pred 时 auto→有 ultralytics 就真推理，mock 用 GT 造预测")
    class_agnostic: bool = Field(False, description="忽略类别匹配（只评估“有没有框”）")
    min_images: int = Field(1, ge=1, description="最少图片数，低于则报错（防止空评估）")
    # -- 质量门禁 -----------------------------------------------------------
    min_map50: float = Field(
        0.0, ge=0.0, le=1.0,
        description="mAP50 合格线；大于 0 时低于它就报警（0 = 不检查）")
    min_map50_95: float = Field(
        0.0, ge=0.0, le=1.0, description="mAP50-95 合格线；0 = 不检查")
    on_low_map: Literal["warn", "fail"] = Field(
        "warn",
        description="不达标时怎么办：warn=只报警、后续步骤照常；fail=本步失败，拦住导出/交付")
    # -- 模型推理配置（model 模式生效） ----------------------------------------
    imgsz: int = Field(640, ge=32, le=8192, description="model 模式推理尺寸")
    nms_iou: float = Field(0.7, gt=0.0, le=1.0, description="model 模式推理 NMS IoU 阈值")
    device: str = Field("auto", description="model 模式推理设备：auto / cpu / 0")
    # -- 可视化 -------------------------------------------------------------
    save_previews: bool = Field(
        True, description="是否输出叠框图（绿=真值，红=模型预测），方便肉眼核对")
    max_previews: int = Field(6, ge=0, le=50, description="最多出几张叠框图")


# --------------------------------------------------------------------------- #
# 推理（最小实现，不依赖其他 skill）
# --------------------------------------------------------------------------- #
def has_ultralytics() -> bool:
    try:
        import ultralytics  # noqa: F401
    except Exception:
        return False
    return True


def _predict_with_ultralytics(model_path: Path, image_paths: list[Path], *, conf: float,
                              iou: float, max_det: int, imgsz: int = 640,
                              device: str = "cpu") -> tuple[LabelStore, list[str]]:
    """用 Ultralytics 推理，返回 (预测 LabelStore, warnings)。"""
    try:
        from ultralytics import YOLO  # 惰性导入：只有真推理才需要 torch
    except Exception as exc:  # pragma: no cover - 依赖环境
        raise MissingDependencyError("ultralytics", extra="yolo") from exc

    model = YOLO(str(model_path))
    raw_names = getattr(model, "names", None) or []
    names = ClassMap(raw_names).names
    store = LabelStore(class_map=ClassMap(names), format="yolo")
    warnings: list[str] = []

    def _predict(paths: list[Path]):
        return model.predict(
            source=[str(p) for p in paths], conf=float(conf), iou=float(iou),
            max_det=int(max_det), imgsz=int(imgsz), device=device, verbose=False,
        )

    try:
        results = _predict(image_paths)
    except Exception as exc:  # noqa: BLE001 - 导出模型常见 batch=1 静态图
        # ONNX 静态 batch：一次喂多张会报 "Got: 8 Expected: 1"，退回逐张推理
        if "batch" not in str(exc).lower() and "dimension" not in str(exc).lower():
            raise
        warnings.append("模型是固定 batch 的导出格式，已改为逐张推理")
        results = []
        for one in image_paths:
            results.extend(_predict([one]))
    import numpy as np  # ultralytics 已依赖 numpy

    for path, res in zip(image_paths, results):
        dets: list[Detection] = []
        width, height = None, None
        shape = getattr(res, "orig_shape", None)
        if shape and len(shape) >= 2:
            height, width = int(shape[0]), int(shape[1])
        boxes = getattr(res, "boxes", None)
        if boxes is not None:
            try:
                xywhn = np.asarray(boxes.xywhn.cpu())
                classes = np.asarray(boxes.cls.cpu()).astype(int)
                scores = np.asarray(boxes.conf.cpu())
                for (x, y, w, h), cid, score in zip(xywhn, classes, scores):
                    cname = names[cid] if 0 <= cid < len(names) else f"class_{cid}"
                    dets.append(Detection(int(cid), (float(x), float(y), float(w), float(h)),
                                          float(score), cname))
            except Exception as exc:  # pragma: no cover - 防御性
                warnings.append(f"{path.name} 解析预测失败：{exc}")
        store.add(path.stem, dets, width=width, height=height, file_name=path.name)
    return store, warnings


def mock_predictions(gt: LabelStore) -> LabelStore:
    """确定性伪预测：复制 GT 并轻微抖动，每 10 个框固定丢 1 个（模拟漏检）。"""
    from ...shared.geometry import clip_xywh

    out = LabelStore(class_map=gt.class_map.copy(), format="yolo")
    for name, item in gt.images.items():
        dets: list[Detection] = []
        for index, det in enumerate(item.detections):
            if index % 10 == 9:
                continue
            shift = 0.002 * ((index % 3) - 1)
            box = clip_xywh((det.xywh[0] + shift, det.xywh[1], det.xywh[2], det.xywh[3]))
            dets.append(Detection(
                det.class_id,
                box,
                round(max(0.05, 0.9 - 0.01 * (index % 80)), 4),
                gt.class_map.name_of(det.class_id),
            ))
        out.add(name, dets, item.width, item.height, item.file_name)
    return out


# --------------------------------------------------------------------------- #
# 读取标签
# --------------------------------------------------------------------------- #
def _descend_dataset(path: Path, side: str) -> Path:
    """允许直接传数据集目录：自动落到 labels/（优先 val）或 images/（优先 val）。

    这样「训练 → 划分 → 评估」的管线里，评估步骤可以直接吃上一步输出的数据集路径，
    不用在表达式里拼字符串。划分过就只看 val：拿训练集评估出来的数字没有意义。
    """
    if not path.is_dir():
        return path
    split = (path / "labels" / "val").is_dir()
    if side == "labels":
        inner = path / "labels"
        # 注意：数据集根目录也有 classes.txt，别把它当成「标签就在根目录」
        flat_labels = [p for p in path.glob("*.txt") if p.name.lower() != "classes.txt"]
        if inner.is_dir() and not flat_labels:
            return inner / "val" if split else inner
        return path
    if side == "images":
        images_dir = path / "images" if (path / "images").is_dir() else path
        if split and (images_dir / "val").is_dir():
            return images_dir / "val"
        if not any(images_dir.glob("*.jpg")) and not any(images_dir.glob("*.png")):
            val = images_dir / "val"
            if val.is_dir():
                return val
        return images_dir
    return path


def _load_store(value: Any, what: str) -> LabelStore:
    path = _descend_dataset(as_path(value), "labels")
    if not path.exists():
        raise InvalidInputError(f"{what} 路径不存在：{path}")
    try:
        return load_labels(path, "auto")
    except (ValueError, FileNotFoundError, KeyError) as exc:
        raise InvalidInputError(f"读取 {what} 失败（{path}）：{exc}") from exc


def _attach_sizes(store: LabelStore, image_paths: list[Path]) -> None:
    """用解析出的图片列表补齐标签里的宽高（image_set 可能是列表/清单，不一定是目录）。"""
    by_stem: dict[str, Path] = {}
    for path in image_paths:
        by_stem.setdefault(path.stem, path)
    for name, item in store.images.items():
        if item.width and item.height:
            continue
        path = by_stem.get(name)
        if path is None and item.file_name:
            path = by_stem.get(Path(item.file_name).stem)
        if path is None:
            continue
        try:
            width, height = image_size(path)
        except Exception:
            continue
        item.width, item.height = width, height
        item.file_name = item.file_name or path.name


# --------------------------------------------------------------------------- #
# 质量门禁
# --------------------------------------------------------------------------- #
def check_map_gate(metrics: dict[str, float], *, min_map50: float = 0.0,
                   min_map50_95: float = 0.0) -> dict[str, Any]:
    """按合格线检查 mAP，返回结论（纯函数，方便单测）。

    返回 {"checked": bool, "passed": bool, "checks": [...], "message": str}
    checks 里每一项：{"name", "label", "value", "threshold", "passed", "gap"}
    """
    checks: list[dict[str, Any]] = []
    wanted = (
        ("mAP50", "mAP50", float(min_map50 or 0.0)),
        ("mAP50_95", "mAP50-95", float(min_map50_95 or 0.0)),
    )
    for key, label, threshold in wanted:
        if threshold <= 0:
            continue          # 0 表示不检查，避免默认就把所有运行判成不合格
        raw = metrics.get(key)
        if raw is None:
            continue
        value = float(raw)
        checks.append({
            "name": key, "label": label, "value": round(value, 4),
            "threshold": round(threshold, 4), "passed": value + 1e-9 >= threshold,
            "gap": round(value - threshold, 4),
        })

    if not checks:
        return {"checked": False, "passed": True, "checks": [], "message": ""}

    failed = [c for c in checks if not c["passed"]]
    if not failed:
        return {"checked": True, "passed": True, "checks": checks, "message": ""}

    parts = []
    for c in failed:
        parts.append(f"{c['label']} {c['value']:.4f} 低于合格线 {c['threshold']:.2f}"
                     f"（差 {abs(c['gap']):.4f}）")
    return {"checked": True, "passed": False, "checks": checks, "message": "；".join(parts)}


def _gate_error(message: str) -> VisionAgentError:
    """门禁不通过时抛的错：单独一类，便于上层区分"跑挂了"和"指标不达标"。"""
    err = VisionAgentError(f"质量门禁未通过：{message}")
    setattr(err, "kind", "quality_gate")
    return err


def _render_previews(
    ctx: Any,
    image_paths: list[Path],
    gt_store: LabelStore,
    pred_store: LabelStore,
    limit: int,
    min_score: float = 0.25,
    priority_names: list[str] | None = None,
) -> list[Any]:
    """出叠框图：绿=真值，红=模型预测。优先挑错误最多的难例图，每张图一条横幅写清 GT/预测框数。"""
    from PIL import Image, ImageDraw

    from ...shared.draw import get_font
    from ...shared.images import save_image

    by_stem: dict[str, Path] = {}
    for path in image_paths:
        by_stem.setdefault(path.stem, path)

    all_names = sorted(set(gt_store.images) | set(pred_store.images))
    if priority_names:
        prio = [n for n in priority_names if n in set(all_names)]
        prio_set = set(prio)
        names = prio + [n for n in all_names if n not in prio_set]
    else:
        names = all_names
    out_dir = ctx.out_dir("previews")
    made = []
    for name in names:
        if len(made) >= limit:
            break
        path = by_stem.get(Path(name).name) or by_stem.get(Path(name).stem)
        if path is None or not path.is_file():
            continue
        gt_item = gt_store.images.get(name)
        pred_item = pred_store.images.get(name)
        gt_dets = list(getattr(gt_item, "detections", []) or [])
        # 预览按 0.25 过滤：mAP 用 0.001 的低分框，全画出来就是一片红，看不出对错
        pred_dets = [d for d in (getattr(pred_item, "detections", []) or [])
                     if d.score is None or float(d.score) >= min_score]
        if not gt_dets and not pred_dets:
            continue

        try:
            img = Image.open(path).convert("RGB")
        except OSError:
            continue
        draw = ImageDraw.Draw(img)
        w, h = img.size
        thick = max(2, round(min(w, h) / 260))
        font = get_font(max(12, round(min(w, h) / 46)))

        def _box(det, color, text):
            x1, y1, x2, y2 = det.pixel_xyxy(w, h)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=thick)
            if text:
                draw.text((x1 + 3, max(0, y1 - font.size - 3)), text, fill=color, font=font)

        for det in gt_dets:
            _box(det, (60, 220, 120), "")
        for det in pred_dets:
            score = f" {det.score:.2f}" if det.score is not None else ""
            _box(det, (255, 85, 85), f"{det.class_name or det.class_id}{score}")

        banner = f"GT {len(gt_dets)} 框 · 预测 {len(pred_dets)} 框 · 绿=真值 红=预测"
        tb = draw.textbbox((0, 0), banner, font=font)
        band = tb[3] - tb[1] + 10
        draw.rectangle([0, h - band, w, h], fill=(0, 0, 0))
        draw.text((6, h - band + 4), banner, fill=(235, 235, 235), font=font)

        out_path = out_dir / f"{Path(name).stem}.jpg"
        save_image(img, out_path, quality=88)
        made.append(ctx.save_artifact(
            out_path, kind="image",
            meta={"label": f"预测对比 · {Path(name).stem}", "role": "plot"},
        ))
    return made


class EvalDetect(Skill):
    """检测评估：mAP50 / mAP50-95 / 逐类 P/R/F1 / PR 曲线。"""

    id = "eval.detect"
    name = "检测评估"
    category = "eval"
    summary = "对检测结果做 COCO 简化版评估：mAP50、mAP50-95、逐类 P/R/F1 与 PR 曲线"
    description = (
        "输入 GT 与预测标签集合（YOLO/COCO/LabelMe 自动识别），输出 metrics.json、"
        "per_class 表、pr_curve.json 与 summary.json。\n"
        "也支持 model 模式：给 images + model 时先跑一次最小推理再评估（backend=mock 用 GT 造预测）。\n"
        "评估算法为简化版 COCO：逐图逐类贪心一对一匹配 + 101 点 AP 插值，"
        "未实现 iscrowd/ignore 与 small/medium/large 分段，详见 metrics.py。"
    )
    Inputs = {
        "gt": PortSpec(type="label_set", required=True, description="真值标签集合（目录或 COCO json）"),
        "pred": PortSpec(type="label_set", required=False,
                         description="预测标签集合；不提供时用 images + model 现场推理"),
        "images": PortSpec(type="image_set", required=False,
                           description="图片集合：目录 / 图片列表 / {\"images\": [...]} 清单；用于补尺寸或推理"),
        "model": PortSpec(type="model", required=False, description="model 模式下的权重（本地文件）"),
    }
    Outputs = {
        "metrics": PortSpec(type="json", description="metrics.json：mAP/P/R/F1 与统计"),
        "per_class": PortSpec(type="table", description="逐类指标表"),
        "pr_curve": PortSpec(type="json", description="每类 recall/precision 数组（可直接画图）"),
        "summary": PortSpec(type="json", description="summary.json：评估设置与数据规模"),
    }
    Params = EvalDetectParams
    Tags = ["eval", "detect", "map", "metrics"]
    Needs = ["ultralytics"]
    Deterministic = True
    TimeoutS = 3600

    def run(self, ctx, inputs: dict[str, Any], params: EvalDetectParams) -> SkillResult:
        if inputs.get("gt") is None:
            raise InvalidInputError("eval.detect 缺少必需输入 gt（真值标签集合）")
        gt_store = _load_store(inputs["gt"], "gt")

        images_value = inputs.get("images")
        image_paths: list[Path] = []
        if images_value is not None:
            try:
                # 传数据集目录时落到 images/（有 val 就用 val），保持和 gt 同一个子集
                resolved_images = images_value
                raw_path = Path(str(images_value))
                if raw_path.is_dir() and (raw_path / "images").is_dir():
                    resolved_images = str(_descend_dataset(raw_path, "images"))
                image_paths = resolve_images(resolved_images)
            except InvalidInputError:
                raise
            except Exception as exc:
                raise InvalidInputError(f"解析 images 失败：{exc}") from exc
            if not image_paths:
                raise InvalidInputError("images 里没有解析到任何图片")
            _attach_sizes(gt_store, image_paths)

        warnings: list[str] = []
        pred_store: LabelStore | None = None
        inferred = False
        if inputs.get("pred") is not None:
            pred_store = _load_store(inputs["pred"], "pred")
            if image_paths:
                _attach_sizes(pred_store, image_paths)
        else:
            model_value = inputs.get("model")
            if model_value is None or not image_paths:
                raise InvalidInputError(
                    "eval.detect 需要 pred；或同时提供 images + model，先推理再评估"
                )
            model_path = as_path(model_value)
            if not model_path.is_file():
                raise InvalidInputError(f"model 不是可读文件：{model_path}")
            backend = params.backend
            if backend == "mock":
                pred_store = mock_predictions(gt_store)
                warnings.append("backend=mock：预测由 GT 抖动生成，仅用于演示/测试，不代表真实模型能力")
            else:
                if backend == "auto" and not has_ultralytics():
                    raise MissingDependencyError("ultralytics", extra="yolo")
                ctx.info(f"推理 {len(image_paths)} 张图片 → {model_path.name}")
                infer_device = params.device
                if infer_device == "auto":
                    try:
                        import torch

                        infer_device = "0" if torch.cuda.is_available() else "cpu"
                    except Exception:
                        infer_device = "cpu"
                pred_store, infer_warnings = _predict_with_ultralytics(
                    model_path, image_paths, conf=params.conf_threshold,
                    iou=params.nms_iou, max_det=params.max_dets,
                    imgsz=params.imgsz, device=infer_device,
                )
                warnings.extend(infer_warnings)
            inferred = True
            ctx.progress(1, 1, "推理完成，开始评估")

        assert pred_store is not None
        n_images = len(set(gt_store.images) | set(pred_store.images))
        if n_images < params.min_images:
            raise InvalidInputError(
                f"参与评估的图片只有 {n_images} 张，少于 min_images={params.min_images}；"
                "请检查 gt/pred 路径是否指对了目录"
            )

        result = evaluate_store(
            gt_store, pred_store,
            iou_threshold=params.iou_threshold,
            conf_threshold=params.conf_threshold,
            max_dets=params.max_dets,
            class_agnostic=params.class_agnostic,
        )
        warnings.extend(result.get("warnings") or [])

        # -- 质量门禁：指标不达标要当场喊出来，而不是等人翻 metrics.json ----
        gate = check_map_gate(
            {"mAP50": float(result["map50"]), "mAP50_95": float(result["map"])},
            min_map50=params.min_map50, min_map50_95=params.min_map50_95,
        )
        if gate["checked"] and not gate["passed"]:
            alert = f"⚠ 质量门禁未通过：{gate['message']}"
            warnings.append(alert)
            ctx.warn(alert, gate="failed", threshold_50=params.min_map50,
                     threshold_50_95=params.min_map50_95, on_low_map=params.on_low_map)
            if params.on_low_map == "fail":
                raise _gate_error(gate["message"])

        summary = {
            "images": result["images"],
            "gt_boxes": result["gt_boxes"],
            "pred_boxes": result["pred_boxes"],
            "class_agnostic": params.class_agnostic,
            "iou_threshold": params.iou_threshold,
            "conf_threshold": params.conf_threshold,
            "max_dets": params.max_dets,
            "inferred": inferred,
            "backend": params.backend,
            "pred_source": "inference" if inferred else "input",
            "note": SIMPLIFIED_NOTE,
            "warnings": warnings,
            "gate": {
                "checked": gate["checked"],
                "passed": gate["passed"],
                "on_low_map": params.on_low_map,
                "checks": gate["checks"],
                "message": gate["message"],
            },
        }
        metrics_doc = {
            "mAP50": result["map50"],
            "mAP50-95": result["map"],
            "precision": result["precision"],
            "recall": result["recall"],
            "f1": result["f1"],
            "scale_ap": result.get("scale_ap"),
            "error_breakdown": result.get("error_breakdown"),
            "images": result["images"],
            "gt_boxes": result["gt_boxes"],
            "pred_boxes": result["pred_boxes"],
            "per_class": result["per_class"],
            "warnings": warnings,
            "note": result.get("note") or SIMPLIFIED_NOTE,
        }
        pr_curve_doc = {
            "iou_threshold": params.iou_threshold,
            "iou_thresholds": result["iou_thresholds"],
            "classes": result["pr_curve"],
            "note": SIMPLIFIED_NOTE,
        }
        metrics_art = ctx.save_json("metrics.json", metrics_doc)
        per_class_art = ctx.save_json("per_class.json", result["per_class"], kind="table")
        pr_curve_art = ctx.save_json("pr_curve.json", pr_curve_doc)
        summary_art = ctx.save_json("summary.json", summary)

        # -- 可视化：PR 曲线 + 混淆矩阵 ---------------------------------------
        # 数字表格看趋势太费劲，直接在运行详情里看图更快定位问题类别
        plots = []
        try:
            class_names = list(gt_store.class_map.names)
            curves = {
                str(name): list(zip(curve.get("recall") or [], curve.get("precision") or []))
                for name, curve in (result["pr_curve"] or {}).items()
                if curve.get("recall") and curve.get("precision")
            }
            if curves:
                path = pr_curve(curves, ctx.out_dir() / "pr_curve.png",
                                title=f"PR 曲线（IoU≥{params.iou_threshold}）")
                plots.append(ctx.save_artifact(path, kind="image",
                                               meta={"label": "PR 曲线", "role": "plot"}))

            # 逐类 mAP50 对比：一眼看出是哪个类别拖后腿
            per_class_map = {
                str(item["class"]): float(item.get("ap50") or 0.0)
                for item in (result["per_class"] or [])
                if item.get("class")
            }
            if per_class_map:
                path = bar_chart(per_class_map, ctx.out_dir() / "per_class_map50.png",
                                 title="逐类 mAP50", max_value=1.0, warn_below=0.7)
                plots.append(ctx.save_artifact(path, kind="image",
                                               meta={"label": "逐类 mAP50", "role": "plot"}))

            cm = confusion_matrix_from_stores(
                gt_store, pred_store, class_names,
                iou_threshold=params.iou_threshold,
                conf_threshold=max(0.25, float(params.conf_threshold or 0.0)),
            )
            if cm["total"]:
                path = confusion_matrix(cm["matrix"], cm["classes"],
                                        ctx.out_dir() / "confusion_matrix.png",
                                        title=f"混淆矩阵（conf≥{cm['conf_threshold']}）")
                plots.append(ctx.save_artifact(path, kind="image",
                                               meta={"label": "混淆矩阵", "role": "plot"}))
                ctx.save_json("confusion_matrix.json", cm, kind="table")
                data_cm = cm
            else:
                data_cm = None
        except Exception as exc:  # noqa: BLE001 - 出图失败不该让评估失败
            warnings.append(f"可视化生成失败：{type(exc).__name__}: {exc}")
            data_cm = None

        # -- 叠框图：绿框是真值、红框是模型预测，肉眼核对比看数字快 ----------
        preview_count = 0
        if params.save_previews and params.max_previews > 0:
            try:
                worst = [w["image"] for w in (result.get("worst_images") or []) if w.get("image")]
                previews = _render_previews(
                    ctx, image_paths, gt_store, pred_store, params.max_previews,
                    min_score=max(0.25, float(params.conf_threshold or 0.0)),
                    priority_names=worst,
                )
                plots.extend(previews)
                preview_count = len(previews)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"叠框图生成失败：{type(exc).__name__}: {exc}")

        data: dict[str, Any] = {
            "summary": summary,
            "metrics": metrics_doc,
            "per_class": result["per_class"],
        }
        if data_cm is not None:
            data["confusion_matrix"] = data_cm
        if inferred:
            pred_dir = ctx.out_dir() / "pred"
            save_labels(pred_store, pred_dir, "yolo")
            data["pred_labels"] = ctx.save_artifact(pred_dir, kind="label_set",
                                                    meta={"source": "inference"})

        for message in warnings:
            ctx.warn(message)
        verdict = ""
        if gate["checked"]:
            verdict = " · 门禁通过" if gate["passed"] else " · ⚠ 门禁未通过"
        how = ""
        if inferred:
            how = f" · 模型推理（{Path(str(inputs.get('model'))).name}）"
        seen = f" · 预览 {preview_count} 张" if preview_count else ""
        ctx.info(f"评估完成：mAP50={result['map50']:.4f} mAP50-95={result['map']:.4f} "
                 f"P={result['precision']:.4f} R={result['recall']:.4f}{how}{seen}{verdict}")
        return SkillResult(
            outputs={"metrics": metrics_art, "per_class": result["per_class"],
                     "pr_curve": pr_curve_art, "summary": summary_art},
            metrics={
                "mAP50": float(result["map50"]),
                "mAP50_95": float(result["map"]),
                "precision": float(result["precision"]),
                "recall": float(result["recall"]),
                "f1": float(result["f1"]),
                "images": float(result["images"]),
                "gt_boxes": float(result["gt_boxes"]),
                "pred_boxes": float(result["pred_boxes"]),
            },
            data=data,
            artifacts=plots,
            warnings=warnings,
            message=(f"mAP50={result['map50']:.4f} mAP50-95={result['map']:.4f} "
                     f"P={result['precision']:.3f} R={result['recall']:.3f}"
                     f"（{result['images']} 图）{how}{seen}{verdict}"),
        )


SKILLS = [EvalDetect]
