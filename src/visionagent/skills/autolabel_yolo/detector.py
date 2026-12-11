"""autolabel.yolo 的模型后端层：权重定位、模型缓存、ultralytics 推理、mock 检测。

职责边界
--------
- 本模块只负责「权重 → 模型 → 每张图的检测框」这一段，不写任何产物、不碰 ctx；
- ``ultralytics`` 一律**惰性导入**（模块顶层绝不 import），保证无依赖环境也能导入本包；
- 权重只接受**本地已存在**的文件：先检查路径再构造 ``YOLO``，绝不让 ultralytics
  触发自动下载（离线环境的硬约束）；
- 模型实例按 ``(resolve(路径), device)`` 做模块级缓存，同进程多次调用不重复加载。

坐标约定：本模块输出的 :class:`Detection` 已归一化为 YOLO 的 ``cx cy w h``（0~1）。
"""

from __future__ import annotations

import hashlib
import importlib.util
import random
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ...kernel.errors import InvalidInputError
from ...shared.labels import Detection

ULTRALYTICS_MODULE = "ultralytics"
MOCK_DEFAULT_NAMES = ["object"]

# 权重候选扩展名（用于给不带后缀的模型名补全）
_WEIGHT_SUFFIXES = (".pt", ".onnx", ".engine", ".tflite", ".mlpackage")

_MODEL_CACHE: dict[tuple[str, str], "LoadedModel"] = {}
_CACHE_LOCK = threading.RLock()


# --------------------------------------------------------------------------- #
# 选项 / 缓存对象
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class InferOptions:
    """一次推理需要的全部参数（从 skill 的 pydantic Params 转换而来）。"""

    conf: float = 0.25
    iou: float = 0.45
    imgsz: int = 640
    max_det: int = 300
    agnostic_nms: bool = False
    half: bool = False
    seed: int = 0
    mock_boxes_per_image: int = 2


@dataclass
class LoadedModel:
    """缓存条目：权重路径 + 设备 + 类别名 + 底层 YOLO 实例。"""

    weights: Path
    device: str
    names: list[str] = field(default_factory=list)
    model: Any = None
    backend: str = "ultralytics"


# --------------------------------------------------------------------------- #
# 依赖探测（不 import）
# --------------------------------------------------------------------------- #
def ultralytics_available() -> bool:
    """检查 ultralytics 是否已安装（find_spec 不执行模块，代价极低）。"""
    try:
        return importlib.util.find_spec(ULTRALYTICS_MODULE) is not None
    except (ImportError, ValueError):  # pragma: no cover - 环境异常
        return False


def _import_ultralytics():
    """惰性导入 ultralytics。缺依赖时抛 MissingDependencyError。"""
    from ...kernel.errors import MissingDependencyError

    try:
        import ultralytics  # noqa: PLC0415 - 刻意延迟到真正需要推理时
    except ImportError as exc:  # pragma: no cover - 由 available() 先行拦截
        raise MissingDependencyError("ultralytics", extra="yolo") from exc
    return ultralytics


# --------------------------------------------------------------------------- #
# 设备
# --------------------------------------------------------------------------- #
def resolve_device(device: str | None) -> str:
    """auto → 有 CUDA 用 "0"，否则 "cpu"；显式值原样透传。"""
    raw = str(device or "auto").strip()
    if raw and raw.lower() != "auto":
        return raw
    try:  # 只有真要走 ultralytics 时才会到这里，此时导入 torch 是必要成本
        import torch

        if torch.cuda.is_available():
            return "0"
    except Exception:  # pragma: no cover - 无 torch 时按 CPU 处理
        pass
    return "cpu"


# --------------------------------------------------------------------------- #
# 权重定位
# --------------------------------------------------------------------------- #
def weight_candidates(
    model: str | Path,
    cache_dir: str | Path | None = None,
    home: str | Path | None = None,
) -> list[Path]:
    """给出权重文件的候选位置（按优先级去重，全部为本地路径）。

    顺序：传入路径（相对 cwd） → ``cache_dir/models/`` → ``home/`` 与 ``home/models/``。
    官方模型名（如 ``yolo11n.pt``）同样只在本地找，绝不联网下载。
    """
    raw = str(model).strip().strip('"').strip("'")
    if not raw:
        return []
    p = Path(raw).expanduser()
    cands: list[Path] = [p]
    if cache_dir:
        models_dir = Path(cache_dir) / "models"
        cands.append(models_dir / raw)
        if p.suffix:
            cands.append(models_dir / p.name)
        else:
            for ext in _WEIGHT_SUFFIXES:
                cands.append(models_dir / f"{raw}{ext}")
    if home:
        cands.append(Path(home) / raw)
        cands.append(Path(home) / "models" / raw)
    seen: set[str] = set()
    uniq: list[Path] = []
    for c in cands:
        key = str(c)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    return uniq


def resolve_weight(
    model: str | Path,
    cache_dir: str | Path | None = None,
    home: str | Path | None = None,
) -> Path | None:
    """返回第一个存在的本地权重文件；都不存在返回 None（调用方负责报错）。"""
    for cand in weight_candidates(model, cache_dir, home):
        try:
            if cand.is_file():
                return cand
        except OSError:  # pragma: no cover - 非法路径字符等
            continue
    return None


# --------------------------------------------------------------------------- #
# 模型加载与缓存
# --------------------------------------------------------------------------- #
def normalize_names(names: Any) -> list[str]:
    """把 ``model.names``（list 或 {id: name}）统一成有序 list[str]。"""
    if names is None:
        return []
    if isinstance(names, dict):
        if not names:
            return []
        try:
            by_id = {int(k): str(v) for k, v in names.items()}
            max_id = max(by_id)
        except (TypeError, ValueError):
            return [str(v) for _, v in sorted(names.items(), key=lambda kv: str(kv[0]))]
        return [by_id.get(i, f"class_{i}") for i in range(max_id + 1)]
    if isinstance(names, (list, tuple)):
        return [str(n) for n in names]
    if isinstance(names, str):  # pragma: no cover - 少数导出格式
        return [s.strip() for s in names.split(",") if s.strip()]
    return [str(names)]


def _cache_key(weights: Path, device: str) -> tuple[str, str]:
    try:
        resolved = str(Path(weights).resolve())
    except OSError:  # pragma: no cover
        resolved = str(weights)
    return resolved, str(device)


def load_model(weights: str | Path, device: str) -> LoadedModel:
    """加载（或复用）YOLO 模型。同一 ``(权重, 设备)`` 只加载一次。"""
    path = Path(weights)
    key = _cache_key(path, device)
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    ultra = _import_ultralytics()
    # 走到这里时权重文件已被 resolve_weight 确认存在，YOLO 不会去下载
    model = ultra.YOLO(str(path))
    loaded = LoadedModel(weights=path, device=str(device), names=normalize_names(getattr(model, "names", None)),
                         model=model, backend="ultralytics")
    with _CACHE_LOCK:
        _MODEL_CACHE[key] = loaded
    return loaded


def cached_models() -> dict[tuple[str, str], LoadedModel]:
    """当前进程内的模型缓存快照（调试/测试用）。"""
    with _CACHE_LOCK:
        return dict(_MODEL_CACHE)


def clear_model_cache() -> None:
    """清空模型缓存（测试用；不负责释放显存）。"""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


# --------------------------------------------------------------------------- #
# ultralytics 推理
# --------------------------------------------------------------------------- #
def _as_rows(tensor: Any) -> list[list[float]]:
    if tensor is None:
        return []
    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu().numpy()
    return [[float(v) for v in row] for row in tensor]


def _as_flat(tensor: Any) -> list[float]:
    if tensor is None:
        return []
    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu().numpy()
    if hasattr(tensor, "reshape"):
        tensor = tensor.reshape(-1)
    return [float(v) for v in tensor]


def _result_to_detections(result: Any, names: Sequence[str]) -> list[Detection]:
    """把单张图的 ultralytics ``Results`` 转成 Detection 列表。"""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    try:
        n = len(boxes)
    except TypeError:  # pragma: no cover - 极端导出格式
        return []
    if n == 0:
        return []
    xywhn = _as_rows(boxes.xywhn)
    confs = _as_flat(boxes.conf)
    clss = _as_flat(boxes.cls)
    dets: list[Detection] = []
    for i in range(min(n, len(xywhn))):
        row = xywhn[i]
        if len(row) < 4:
            continue
        cid = int(clss[i]) if i < len(clss) else 0
        score = float(confs[i]) if i < len(confs) else None
        name = names[cid] if 0 <= cid < len(names) else f"class_{cid}"
        dets.append(Detection(cid, (row[0], row[1], row[2], row[3]), score, name))
    return dets


def predict(loaded: LoadedModel, paths: Sequence[Path], opts: InferOptions) -> list[list[Detection]]:
    """按批推理一组图片，返回与 ``paths`` 等长的逐图检测框列表；静态 batch=1 ONNX 自动回退逐图推理。"""
    if loaded.model is None:  # pragma: no cover - 防御
        raise InvalidInputError("模型尚未加载，无法推理")

    def _run(batch_paths: Sequence[Path]) -> list[list[Detection]]:
        results = loaded.model.predict(
            source=[str(p) for p in batch_paths],
            conf=opts.conf,
            iou=opts.iou,
            imgsz=opts.imgsz,
            device=loaded.device,
            max_det=opts.max_det,
            agnostic_nms=opts.agnostic_nms,
            half=opts.half,
            verbose=False,
            save=False,
            stream=False,
        )
        if results is None:  # pragma: no cover - 防御
            results = []
        if not isinstance(results, (list, tuple)):
            results = [results]
        if len(results) != len(batch_paths):
            raise InvalidInputError(
                f"模型返回 {len(results)} 个结果，与输入 {len(batch_paths)} 张图片不一致（无法可靠对齐）"
            )
        return [_result_to_detections(res, loaded.names) for res in results]

    try:
        return _run(paths)
    except Exception as exc:
        if len(paths) > 1 and any(k in str(exc).lower() for k in ("batch", "shape", "dimension", "expected")):
            return [_run([p])[0] for p in paths]
        raise


def predict_tiled(
    loaded: LoadedModel | None,
    path: Path,
    opts: InferOptions,
    *,
    tile_size: int = 640,
    overlap: float = 0.2,
    mock_names: Sequence[str] | None = None,
) -> list[Detection]:
    """重叠切片推理（SAHI 思想）：大图切块 → 逐块推理 → 反投影回整图 → WBF 融合。"""
    from PIL import Image
    from ...shared.geometry import clip_xywh, weighted_boxes_fusion

    tile = max(64, int(tile_size))
    step = max(32, int(round(tile * (1.0 - max(0.0, min(0.5, float(overlap)))))))
    with Image.open(path) as im:
        im = im.convert("RGB")
        W, H = im.size
        if W <= tile and H <= tile:
            if loaded is not None:
                return predict(loaded, [path], opts)[0]
            return mock_detections(path.stem, index=0, names=list(mock_names or ["object"]), opts=opts)

        xs = list(range(0, max(1, W - tile + 1), step))
        if xs[-1] + tile < W:
            xs.append(max(0, W - tile))
        ys = list(range(0, max(1, H - tile + 1), step))
        if ys[-1] + tile < H:
            ys.append(max(0, H - tile))

        tile_sources: list[list[tuple[int, tuple[float, float, float, float], float]]] = []
        names_ref = loaded.names if loaded is not None else list(mock_names or ["object"])
        idx = 0
        for ty in ys:
            for tx in xs:
                tw = min(tile, W - tx)
                th = min(tile, H - ty)
                crop = im.crop((tx, ty, tx + tw, ty + th))
                if loaded is not None:
                    res = loaded.model.predict(
                        source=crop,
                        conf=opts.conf,
                        iou=opts.iou,
                        imgsz=opts.imgsz,
                        device=loaded.device,
                        max_det=opts.max_det,
                        agnostic_nms=opts.agnostic_nms,
                        half=opts.half,
                        verbose=False,
                        save=False,
                        stream=False,
                    )
                    res_list = res if isinstance(res, (list, tuple)) else [res]
                    dets = _result_to_detections(res_list[0], names_ref) if res_list else []
                else:
                    dets = mock_detections(f"{path.stem}_t{idx}", index=idx, names=names_ref, opts=opts)
                idx += 1
                mapped: list[tuple[int, tuple[float, float, float, float], float]] = []
                for d in dets:
                    cx, cy, bw, bh = d.xywh
                    gx = (tx + cx * tw) / float(W)
                    gy = (ty + cy * th) / float(H)
                    gw = (bw * tw) / float(W)
                    gh = (bh * th) / float(H)
                    mapped.append((int(d.class_id), clip_xywh((gx, gy, gw, gh)), float(d.score if d.score is not None else 1.0)))
                if mapped:
                    tile_sources.append(mapped)

    if not tile_sources:
        return []
    # 所有切片合并到单一来源池做 WBF（避免 support 除以切片数稀释分数）
    flat = [item for src in tile_sources for item in src]
    fused = weighted_boxes_fusion([flat], iou_threshold=max(0.45, float(opts.iou)))
    out: list[Detection] = []
    for cid, box, score, _sup in fused:
        cname = names_ref[cid] if 0 <= cid < len(names_ref) else f"class_{cid}"
        out.append(Detection(cid, box, score, cname))
    return out


# --------------------------------------------------------------------------- #
# mock 检测（无权重演示 / 离线单测）
# --------------------------------------------------------------------------- #
def mock_detections(
    image_name: str,
    *,
    index: int,
    names: Sequence[str],
    opts: InferOptions,
) -> list[Detection]:
    """按「图片名 hash + seed」生成确定性检测框，完全不依赖 ultralytics/torch。

    - 框数 = ``mock_boxes_per_image``；
    - 类别在 ``names`` 上轮转（``names`` 为空时用 ``["object"]``）；
    - 中心点在 [0.25, 0.75]，宽高在 [0.08, 0.22]，并夹紧到安全范围；
    - 分数在 [0.30, 0.95]。
    """
    digest = hashlib.sha256(f"{int(opts.seed)}:{image_name}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    pool = list(names) or list(MOCK_DEFAULT_NAMES)
    count = max(1, int(opts.mock_boxes_per_image))
    dets: list[Detection] = []
    for i in range(count):
        cname = pool[(index + i) % len(pool)]
        cid = pool.index(cname)
        w = round(rng.uniform(0.08, 0.22), 4)
        h = round(rng.uniform(0.08, 0.22), 4)
        cx = rng.uniform(0.25, 0.75)
        cy = rng.uniform(0.25, 0.75)
        # 夹紧：保证整个框留在 [0.01, 0.99] 内，避免写出越界标签
        cx = min(0.99 - w / 2.0, max(0.01 + w / 2.0, cx))
        cy = min(0.99 - h / 2.0, max(0.01 + h / 2.0, cy))
        score = round(rng.uniform(0.30, 0.95), 4)
        dets.append(Detection(cid, (round(cx, 4), round(cy, 4), w, h), score, cname))
    return dets
