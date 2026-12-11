"""模型导出技能：`export.onnx`（ONNX / TorchScript / OpenVINO）。

模块级函数 `export_model()` 被 `convert.model` 复用，保持“一个导出实现，两个入口”。
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path, human_size, sha256_file
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import (
    ExternalServiceError,
    InvalidInputError,
    MissingDependencyError,
    VisionAgentError,
)
from ...kernel.skill import Skill
from ...shared.weights import resolve_weight, search_dirs as weight_dirs

# 目标格式 → 产物后缀（openvino 是目录）
FORMAT_SUFFIX = {"onnx": ".onnx", "torchscript": ".torchscript", "openvino": "_openvino_model"}
FORMAT_CHOICES = tuple(FORMAT_SUFFIX)


# --------------------------------------------------------------------------- #
# 后端与权重解析
# --------------------------------------------------------------------------- #
def ultralytics_module():
    """惰性 import ultralytics；缺失抛 MissingDependencyError。"""
    try:
        import ultralytics  # noqa: F401
    except Exception as exc:  # pragma: no cover - 依赖环境
        raise MissingDependencyError("ultralytics", extra="yolo") from exc
    import sys

    return sys.modules["ultralytics"]


def has_ultralytics() -> bool:
    try:
        import ultralytics  # noqa: F401
    except Exception:
        return False
    return True


def resolve_existing_model(value: Any, cache_dir: Path | None = None,
                           search_dirs: list[Path] | None = None) -> Path:
    """解析已存在的模型文件（绝不允许"官方名自动下载"）。"""
    try:
        p = as_path(value)
    except InvalidInputError:
        raise
    p = p.expanduser()
    if p.is_file():
        return p.resolve()
    candidates = [p]
    if cache_dir is not None:
        candidates += [cache_dir / p.name, cache_dir / str(value)]
    for cand in candidates:
        try:
            if cand.is_file():
                return cand.resolve()
        except OSError:
            continue
    # 再按「资产名」在模型库 / 项目模型里找（mask-demo-pt → .../mask-demo-pt/best.pt）
    found = resolve_weight(value, dirs=search_dirs or [])
    if found is not None:
        return found
    hint = cache_dir if cache_dir is not None else Path(".cache/visionagent/models")
    raise InvalidInputError(
        f"模型文件不存在：{p}。离线环境不会自动下载权重；"
        f"请把权重放到 `{hint / p.name}` 或传绝对路径。"
    )


def read_model_meta(path: Path) -> dict[str, Any]:
    """尽力读取模型元信息（类别名/输入尺寸）；失败则降级为文件信息。"""
    info: dict[str, Any] = {"readable": False, "classes": [], "imgsz": None, "task": None}
    try:
        ultralytics = ultralytics_module()
        model = ultralytics.YOLO(str(path))
        names = getattr(model, "names", None)
        if isinstance(names, dict):
            info["classes"] = [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
        elif isinstance(names, (list, tuple)):
            info["classes"] = [str(n) for n in names]
        info["task"] = getattr(model, "task", None)
        info["readable"] = True
    except VisionAgentError:
        raise
    except Exception as exc:  # 读不出来不算失败：降级为文件信息
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


# --------------------------------------------------------------------------- #
# 导出实现（export.onnx 与 convert.model 共用）
# --------------------------------------------------------------------------- #
def _placeholder(out_dir: Path, fmt: str, meta: dict[str, Any]) -> Path:
    """mock/dry_run 用的占位产物（不是合法模型文件，仅用于打通流程与测试）。"""
    payload = b"VISIONAGENT-PLACEHOLDER-EXPORT\n" + json.dumps(
        meta, ensure_ascii=False, sort_keys=True).encode("utf-8")
    if fmt == "openvino":
        target = out_dir / "model_openvino_model"
        target.mkdir(parents=True, exist_ok=True)
        (target / "model.xml").write_bytes(payload)
        (target / "metadata.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return target
    target = out_dir / f"model{FORMAT_SUFFIX[fmt]}"
    target.write_bytes(payload)
    return target


def _copy_product(produced: Path, out_dir: Path) -> Path:
    """把 Ultralytics 的导出产物搬进 out_dir（它可能写在源权重旁边）。"""
    if not produced.exists():
        raise ExternalServiceError(f"导出结束但找不到产物：{produced}", retryable=False)
    target = out_dir / produced.name
    if produced.is_dir():
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(produced, target)
    else:
        shutil.copy2(produced, target)
    return target


def export_model(
    *,
    model_value: Any,
    fmt: str,
    imgsz: int,
    opset: int,
    dynamic: bool,
    half: bool,
    simplify: bool,
    device: str,
    out_dir: Path,
    work_dir: Path,
    cache_dir: Path | None,
    backend: str = "auto",
    dry_run: bool = False,
    search_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    """执行一次导出，返回 `{path, summary, meta}`。

    - `backend="mock"` 或 `dry_run=True`：不 import ultralytics，写占位产物；
    - `backend="auto"`：有 ultralytics 用真导出，否则 MissingDependencyError；
    - 真导出前先把源权重复制到 work_dir，避免 Ultralytics 把产物写到用户目录。
    """
    if fmt not in FORMAT_SUFFIX:
        raise InvalidInputError(f"不支持的导出格式 {fmt!r}，可选：{', '.join(FORMAT_SUFFIX)}")
    src = resolve_existing_model(model_value, cache_dir, search_dirs=search_dirs)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    if dry_run or backend == "mock":
        meta = {
            "mock": backend == "mock", "dry_run": bool(dry_run), "format": fmt,
            "source_model": str(src), "imgsz": imgsz, "opset": opset,
            "dynamic": dynamic, "half": half, "simplify": simplify,
        }
        product = _placeholder(out_dir, fmt, meta)
        size = _tree_size(product)
        summary = {
            "format": fmt, "file": product.name, "path": str(product),
            "size": size, "size_human": human_size(size),
            "sha256": _digest(product), "duration_s": round(time.perf_counter() - started, 3),
            "imgsz": imgsz, "opset": opset, "dynamic": dynamic, "half": half,
            "simplify": simplify, "device": device, "backend": "mock" if not dry_run else "dry_run",
            "mock": backend == "mock", "dry_run": bool(dry_run),
            "source_model": str(src),
            "note": "占位产物，不是可加载的真实模型（mock/dry_run）。",
        }
        return {"path": product, "summary": summary, "meta": meta}

    if backend not in ("auto", "ultralytics"):
        raise InvalidInputError(f"未知 backend {backend!r}，可选：auto / ultralytics / mock")
    ultralytics = ultralytics_module()

    work = work_dir / "export"
    work.mkdir(parents=True, exist_ok=True)
    local_model = work / src.name
    shutil.copy2(src, local_model)

    kwargs: dict[str, Any] = {"format": fmt, "imgsz": int(imgsz), "device": device}
    if fmt == "onnx":
        kwargs.update(opset=int(opset), dynamic=bool(dynamic), half=bool(half), simplify=bool(simplify))
    elif fmt == "torchscript":
        kwargs.update(half=bool(half), dynamic=bool(dynamic), optimize=False)
    else:  # openvino
        kwargs.update(half=bool(half), dynamic=bool(dynamic))

    model_obj = ultralytics.YOLO(str(local_model))
    names = getattr(model_obj, "names", None)
    classes = ([str(names[k]) for k in sorted(names, key=lambda x: int(x))]
               if isinstance(names, dict) else [str(n) for n in (names or [])])
    try:
        produced_raw = model_obj.export(**kwargs)
    except ImportError as exc:
        package = "onnx" if fmt == "onnx" else ("openvino" if fmt == "openvino" else "torch")
        raise MissingDependencyError(package, extra="onnx" if fmt == "onnx" else "") from exc
    except VisionAgentError:
        raise
    except Exception as exc:
        raise ExternalServiceError(
            f"导出失败（format={fmt}）：{type(exc).__name__}: {exc}", retryable=False) from exc

    product = _copy_product(Path(str(produced_raw)), out_dir)
    size = _tree_size(product)
    summary = {
        "format": fmt, "file": product.name, "path": str(product),
        "size": size, "size_human": human_size(size), "sha256": _digest(product),
        "duration_s": round(time.perf_counter() - started, 3),
        "imgsz": int(imgsz), "opset": int(opset), "dynamic": bool(dynamic),
        "half": bool(half), "simplify": bool(simplify), "device": device,
        "backend": "ultralytics", "mock": False, "dry_run": False,
        "source_model": str(src), "classes": classes,
        "ultralytics_export_kwargs": {k: v for k, v in kwargs.items()},
    }
    return {"path": product, "summary": summary,
            "meta": {"readable": True, "classes": classes, "task": getattr(model_obj, "task", None)}}


def _tree_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _digest(path: Path) -> str:
    """文件 sha256；目录用“相对路径+文件哈希”的树摘要。"""
    if path.is_file():
        return sha256_file(path)
    from ...kernel.artifacts import tree_digest

    return tree_digest(path)[0]


# --------------------------------------------------------------------------- #
# Skill
# --------------------------------------------------------------------------- #
class ExportOnnxParams(BaseModel):
    """导出参数。"""

    format: str = Field("onnx", description="目标格式：onnx / torchscript / openvino")
    imgsz: int = Field(640, ge=32, le=8192, description="导出输入尺寸")
    opset: int = Field(12, ge=7, le=20, description="ONNX opset（仅 onnx 有效）")
    dynamic: bool = Field(False, description="动态 batch/尺寸")
    half: bool = Field(False, description="FP16（CPU 上通常不可用，保持 false）")
    simplify: bool = Field(True, description="是否用 onnxslim 简化图")
    device: str = Field("cpu", description="导出设备")
    backend: Literal["auto", "ultralytics", "mock"] = Field(
        "auto", description="后端：auto→有 ultralytics 真导出；mock 写占位产物用于离线测试")
    dry_run: bool = Field(False, description="只校验输入并写占位产物，不真正导出")


class ExportOnnx(Skill):
    """把 YOLO 权重导出为 ONNX / TorchScript / OpenVINO。"""

    id = "export.onnx"
    name = "导出 ONNX"
    category = "export"
    summary = "把 YOLO 权重导出为 ONNX/TorchScript/OpenVINO，复制进产物目录并记录大小与 sha256"
    description = (
        "调用 `ultralytics.YOLO(model).export(...)` 导出。源权重会先复制到步骤临时目录再导出，"
        "避免 Ultralytics 把产物写到用户目录；产物统一复制到步骤 out/ 并登记 Artifact。\n"
        "backend=mock 或 dry_run 时不 import ultralytics，写占位文件，summary 标 mock/dry_run。\n"
        "缺少 onnx 依赖时抛 MissingDependencyError('onnx')。"
    )
    Inputs = {
        "model": PortSpec(type="model", required=True, description="源权重（.pt），必须是本地已有文件"),
    }
    Outputs = {
        "model": PortSpec(type="model", description="导出产物（.onnx/.torchscript/openvino 目录）"),
        "summary": PortSpec(type="json", description="summary.json：格式/大小/sha256/耗时/后端"),
    }
    Params = ExportOnnxParams
    Tags = ["export", "onnx", "deploy"]
    Needs = ["ultralytics"]
    Deterministic = True
    TimeoutS = 1800

    def run(self, ctx, inputs: dict[str, Any], params: ExportOnnxParams) -> SkillResult:
        if inputs.get("model") is None:
            raise InvalidInputError("export.onnx 缺少必需输入 model（本地权重路径）")
        if params.format not in FORMAT_SUFFIX:
            raise InvalidInputError(
                f"不支持的导出格式 {params.format!r}，可选：{', '.join(FORMAT_SUFFIX)}")
        cache_dir = Path(ctx.config.cache_dir) / "models" if ctx.config.cache_dir else None
        result = export_model(
            model_value=inputs["model"], fmt=params.format, imgsz=params.imgsz,
            opset=params.opset, dynamic=params.dynamic, half=params.half,
            simplify=params.simplify, device=params.device,
            out_dir=ctx.out_dir(), work_dir=ctx.workdir(), cache_dir=cache_dir,
            backend=params.backend, dry_run=params.dry_run,
            search_dirs=weight_dirs(ctx),
        )
        path: Path = result["path"]
        summary_art = ctx.save_json("summary.json", result["summary"])
        model_art = ctx.save_artifact(
            path, kind="model",
            meta={"format": params.format, "mock": result["summary"].get("mock", False),
                  "sha256": result["summary"].get("sha256")},
        )
        summary = result["summary"]
        ctx.info(f"导出完成：{summary['format']} → {path.name}（{summary['size_human']}）",
                 mock=summary.get("mock", False))
        return SkillResult(
            outputs={"model": model_art, "summary": summary_art},
            metrics={
                "size_bytes": float(summary.get("size") or 0),
                "duration_s": float(summary.get("duration_s") or 0),
                "mock": 1.0 if summary.get("mock") else 0.0,
            },
            data={"summary": summary},
            message=f"已导出 {params.format}（{'mock' if summary.get('mock') else 'ultralytics'}）",
        )


SKILLS = [ExportOnnx]
