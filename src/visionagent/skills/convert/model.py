"""convert.model：模型格式转换 + 元信息抽取。

本质是复用 `export.onnx` 的导出实现（单一实现，两个入口），额外把“这个模型是什么”
（类别名、输入尺寸、文件大小、sha256）写成 info.json；读不出元信息时降级为纯文件信息。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ...kernel.artifacts import human_size, sha256_file
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill
from ...shared.weights import search_dirs as weight_dirs
from ..export.onnx import export_model, read_model_meta


class ConvertModelParams(BaseModel):
    """模型转换参数。"""

    to: Literal["onnx", "torchscript"] = Field("onnx", description="目标格式：onnx / torchscript")
    imgsz: int = Field(640, ge=32, le=8192, description="导出输入尺寸")
    opset: int = Field(12, ge=7, le=20, description="ONNX opset（仅 onnx 有效）")
    half: bool = Field(False, description="FP16（CPU 不可用，保持 false）")
    dynamic: bool = Field(False, description="动态 batch/尺寸")
    backend: Literal["auto", "ultralytics", "mock"] = Field(
        "auto", description="后端：auto→真导出；mock→写占位产物（离线测试/演示）")


class ConvertModel(Skill):
    """模型格式转换（ONNX / TorchScript），并抽取类别名与输入尺寸。"""

    id = "convert.model"
    name = "模型格式转换"
    category = "convert"
    summary = "把 YOLO 权重转成 ONNX/TorchScript，并输出类别名、输入尺寸、大小与 sha256"
    description = (
        "内部复用 export.onnx 的导出逻辑，产物复制进本步骤 out/ 并登记；"
        "额外读取模型元信息（类别名/输入尺寸）写入 info.json，"
        "读取失败时降级为文件信息（size/sha256/format）。"
    )
    Inputs = {
        "model": PortSpec(type="model", required=True, description="源权重（本地 .pt 文件）"),
    }
    Outputs = {
        "model": PortSpec(type="model", description="转换后的模型文件"),
        "info": PortSpec(type="json", description="info.json：格式/类别/尺寸/大小/sha256"),
    }
    Params = ConvertModelParams
    Tags = ["convert", "model", "onnx", "deploy"]
    Deterministic = True
    TimeoutS = 1800

    def run(self, ctx, inputs: dict[str, Any], params: ConvertModelParams) -> SkillResult:
        if inputs.get("model") is None:
            raise InvalidInputError("convert.model 缺少必需输入 model（本地权重路径）")
        cache_dir = Path(ctx.config.cache_dir) / "models" if ctx.config.cache_dir else None
        result = export_model(
            model_value=inputs["model"], fmt=params.to, imgsz=params.imgsz,
            opset=params.opset, dynamic=params.dynamic, half=params.half, simplify=True,
            device="cpu", out_dir=ctx.out_dir(), work_dir=ctx.workdir(),
            cache_dir=cache_dir, backend=params.backend, dry_run=False,
            search_dirs=weight_dirs(ctx),
        )
        product: Path = result["path"]
        summary: dict[str, Any] = result["summary"]

        meta = result.get("meta") or {}
        if not meta.get("readable") and summary.get("backend") == "ultralytics":
            meta = read_model_meta(product)
        info = {
            "source": summary.get("source_model"),
            "output": str(product),
            "format": params.to,
            "size": summary.get("size"),
            "size_human": summary.get("size_human") or human_size(summary.get("size") or 0),
            "sha256": summary.get("sha256") or (sha256_file(product) if product.is_file() else ""),
            "classes": list(meta.get("classes") or summary.get("classes") or []),
            "imgsz": params.imgsz,
            "opset": params.opset,
            "half": params.half,
            "dynamic": params.dynamic,
            "mock": bool(summary.get("mock") or summary.get("dry_run")),
            "readable": bool(meta.get("readable")),
            "readable_error": meta.get("error"),
            "note": ("占位产物（mock 后端），没有可读取的模型元信息"
                     if summary.get("mock") else
                     ("元信息读取失败，已降级为文件信息" if not meta.get("readable") else "ok")),
        }
        info_art = ctx.save_json("info.json", info)
        model_art = ctx.save_artifact(
            product, kind="model",
            meta={"format": params.to, "mock": info["mock"], "sha256": info["sha256"]},
        )
        ctx.info(f"模型转换完成：{params.to} → {product.name}（{info['size_human']}）")
        return SkillResult(
            outputs={"model": model_art, "info": info_art},
            metrics={
                "size_bytes": float(info.get("size") or 0),
                "classes": float(len(info["classes"])),
                "duration_s": float(summary.get("duration_s") or 0),
                "mock": 1.0 if info["mock"] else 0.0,
            },
            data={"info": info},
            message=f"已转换 {params.to}（{info['size_human']}，{len(info['classes'])} 类）",
        )


SKILLS = [ConvertModel]
