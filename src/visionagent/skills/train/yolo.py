"""train.yolo：Ultralytics YOLO 训练（CPU 可跑，子进程隔离，支持 mock/dry_run）。

设计要点
--------
- **真实训练走子进程**：入口在 `_runner.py`，父进程只负责写配置、轮询
  `status.json` / `results.csv`、超时 kill、收集产物。这样训练崩溃或占用显存
  不会拖垮工作流引擎。
- **mock 后端**：不 import ultralytics，生成确定性的假曲线 + 占位权重，
  用于离线单测与演示；`metrics.json` 与 `SkillResult.data["summary"]` 都标 `mock=True`。
- **dry_run**：只做数据集/权重校验并写训练计划，绝不产出假指标。
- **离线保护**：基础权重只接受本地已有文件（含模型缓存目录），绝不触发
  Ultralytics 的官方权重自动下载。
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path, human_size, sha256_file
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import (
    CancelledError,
    ExternalServiceError,
    InvalidInputError,
    MissingDependencyError,
    SkillTimeoutError,
)
from ...kernel.skill import Skill
from ...shared.yolo_pack import ensure_data_yaml
from ...shared.chart import line_chart
from .plots import register_plots

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".ppm"}
SPLIT_KEYS = ("train", "val", "test", "valid")
LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #
class TrainYoloParams(BaseModel):
    """训练参数（与 Ultralytics `model.train()` 参数对齐）。"""

    epochs: int = Field(50, ge=1, le=10000, description="训练轮数")
    imgsz: int = Field(640, ge=32, le=8192, description="输入尺寸（正方形边长）")
    batch: int = Field(8, ge=-1, le=1024, description="batch size；-1 表示自动")
    device: str = Field("auto", description="设备：auto→有 CUDA 用 0，否则 cpu；也可填 cpu / 0 / 0,1")
    workers: int = Field(0, ge=0, le=64, description="DataLoader 进程数（Windows 建议 0）")
    seed: int = Field(0, description="随机种子")
    patience: int = Field(20, ge=0, description="早停轮数（0 关闭）")
    optimizer: str = Field("auto", description="优化器：auto / SGD / AdamW ...")
    lr0: float = Field(0.01, gt=0, le=10, description="初始学习率")
    project_name: str | None = Field(None, description="Ultralytics 项目名（默认写到 out/runs）")
    name: str = Field("train", description="本次运行名（决定 out/runs/<name>）")
    exist_ok: bool = Field(False, description="允许复用同名目录")
    resume: bool = Field(False, description="从 last.pt 续训")
    amp: bool = Field(False, description="混合精度（CPU 上无效，默认关闭）")
    cache_imgs: bool = Field(False, description="是否把图片缓存进内存/磁盘（对应 Ultralytics cache）")
    backend: Literal["auto", "ultralytics", "mock"] = Field(
        "auto", description="后端：auto→有 ultralytics 用真训，否则报缺失依赖；mock 仅用于离线测试"
    )
    dry_run: bool = Field(False, description="只校验数据集/权重并写训练计划，不真正训练")
    timeout_s: int = Field(0, ge=0, le=7 * 24 * 3600, description="训练超时秒数；0 表示不限")
    extra_args: dict[str, Any] | None = Field(
        None, description="额外透传给 Ultralytics train() 的参数（覆盖同名参数）"
    )


# --------------------------------------------------------------------------- #
# 环境与路径
# --------------------------------------------------------------------------- #
def ultralytics_module():
    """惰性 import ultralytics；缺失时抛统一异常。"""
    try:
        import ultralytics  # noqa: F401
    except Exception as exc:  # pragma: no cover - 依赖环境
        raise MissingDependencyError("ultralytics", extra="yolo") from exc
    return sys.modules["ultralytics"]


def has_ultralytics() -> bool:
    try:
        import ultralytics  # noqa: F401
    except Exception:
        return False
    return True


def _resolve_base_model(value: str, cache_dir: Path | None) -> Path:
    """解析基础权重：只认本地文件，绝不触发在线下载。"""
    raw = str(value or "").strip()
    if not raw:
        raise InvalidInputError("base_model 为空：请传本地权重路径，或把官方权重预下载到模型缓存目录")
    p = Path(raw).expanduser()
    if p.is_file():
        return p.resolve()
    candidates: list[Path] = [p]
    if cache_dir is not None:
        candidates += [cache_dir / raw, cache_dir / p.name]
    for cand in candidates:
        try:
            if cand.is_file():
                return cand.resolve()
        except OSError:
            continue
    hint = cache_dir if cache_dir is not None else Path(".cache/visionagent/models")
    raise InvalidInputError(
        f"找不到基础权重 `{raw}`。当前按离线处理，不会自动下载官方权重；"
        f"请把权重文件放到 `{hint / p.name}`，或用绝对路径传入 base_model。"
    )


def _resolve_device(device: str) -> str:
    """auto → 有 CUDA 用 '0'，否则 'cpu'。"""
    value = (device or "auto").strip()
    if value.lower() != "auto":
        return value
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover - 没有 torch 时按 CPU
        return "cpu"


# --------------------------------------------------------------------------- #
# 数据集校验
# --------------------------------------------------------------------------- #
def _save_epoch_curve(ctx, metrics: dict[str, Any]):
    """按 per_epoch 画训练曲线（mAP 与 loss 各一张）。

    真实训练的 results.png 是 Ultralytics 的多子图；这里补一张只关心
    mAP / loss 的紧凑版本，mock 后端也能看到走势。
    """
    rows = metrics.get("per_epoch") or []
    if not rows:
        return None

    def series(*keys: str) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for key in keys:
            values = []
            for row in rows:
                raw = row.get(key)
                try:
                    values.append(float(raw))
                except (TypeError, ValueError):
                    values.append(None)  # type: ignore[arg-type]
            if any(v is not None for v in values):
                out[key] = values
        return out

    metric_series = series("mAP50", "mAP50_95")
    if not metric_series:
        # 兼容不同列名
        metric_series = series("map50", "map")
    if not metric_series:
        return None

    path = line_chart(metric_series, ctx.out_dir() / "training_curves.png",
                      title="训练曲线（mAP）")
    return ctx.save_artifact(path, kind="image",
                             meta={"label": "训练曲线", "role": "plot"})


def _read_data_yaml(dataset: Path) -> tuple[Path, dict[str, Any]]:
    for name in ("data.yaml", "data.yml"):
        candidate = dataset / name
        if candidate.is_file():
            try:
                data = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
            except yaml.YAMLError as exc:
                raise InvalidInputError(f"data.yaml 解析失败（{candidate}）：{exc}") from exc
            if not isinstance(data, dict):
                raise InvalidInputError(f"data.yaml 顶层必须是 mapping：{candidate}")
            return candidate, data

    # 项目里的数据集是扁平结构（images/ + labels/ + classes.txt），没有 data.yaml。
    # 这里按实际结构补一份，让「选个数据集直接训练」能走通，而不是逼用户先手工写 YAML。
    try:
        path, payload, notes = ensure_data_yaml(dataset)
    except ValueError as exc:
        raise InvalidInputError(
            f"数据集缺少 data.yaml，且无法自动生成：{exc}。\n"
            "要么补一个 data.yaml（names + train/val），要么先跑「划分数据集」"
        ) from exc
    for note in notes:
        LOGGER.warning("train.yolo：%s", note)
    return path, payload


def _parse_names(data: dict[str, Any]) -> list[str]:
    names = data.get("names")
    if names is None:
        nc = data.get("nc")
        if isinstance(nc, int) and nc > 0:
            return [f"class_{i}" for i in range(nc)]
        raise InvalidInputError("data.yaml 缺少 `names`（类别名列表或 {id: name} 映射）")
    if isinstance(names, dict):
        try:
            ordered = sorted(names, key=lambda k: int(k))
        except (TypeError, ValueError):
            ordered = sorted(names)
        names = [names[k] for k in ordered]
    if not isinstance(names, (list, tuple)) or not names:
        raise InvalidInputError(f"data.yaml 的 `names` 非法：{names!r}（应为非空列表）")
    return [str(n) for n in names]


def _split_dirs(base: Path, key: str, value: Any) -> tuple[list[Path], int | None]:
    """把 data.yaml 的 split 值解析成图片目录列表（支持 list / 单个路径 / 图片列表 txt）。"""
    items = value if isinstance(value, (list, tuple)) else [value]
    dirs: list[Path] = []
    listed: int | None = None
    for item in items:
        p = Path(str(item)).expanduser()
        if not p.is_absolute():
            p = (base / p).resolve()
        if p.is_file() and p.suffix.lower() == ".txt":
            # Ultralytics 支持用 txt 列出图片路径
            try:
                entries = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()]
            except OSError as exc:
                raise InvalidInputError(f"读取 {key} 列表文件失败：{p}：{exc}") from exc
            entries = [e for e in entries if e]
            listed = (listed or 0) + len(entries)
            for entry in entries:
                ep = Path(entry)
                ep = ep if ep.is_absolute() else (p.parent / ep)
                dirs.append(ep.parent)
            continue
        if not p.exists():
            raise InvalidInputError(f"data.yaml 中 `{key}` 指向的路径不存在：{p}")
        if not p.is_dir():
            raise InvalidInputError(f"data.yaml 中 `{key}` 应为图片目录或图片列表 txt：{p}")
        dirs.append(p)
    # 去重保序
    unique: list[Path] = []
    for d in dirs:
        if d not in unique:
            unique.append(d)
    return unique, listed


def _guess_labels_dir(image_dir: Path, dataset: Path, split: str) -> Path | None:
    """按 YOLO 约定从 images 目录推 labels 目录（任意层级 images→labels）。"""
    parts = list(image_dir.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        candidate = Path(*parts[:idx], "labels", *parts[idx + 1:])
        if candidate.is_dir():
            return candidate
    for candidate in (dataset / "labels" / split, dataset / "labels"):
        if candidate.is_dir() and any(candidate.glob("*.txt")):
            return candidate
    return None


def inspect_dataset(dataset: Path) -> dict[str, Any]:
    """校验 YOLO 数据集结构，返回可直接写进 metrics 的摘要。"""
    if not dataset.exists():
        raise InvalidInputError(f"数据集目录不存在：{dataset}")
    if not dataset.is_dir():
        raise InvalidInputError(f"dataset 输入应为目录（内含 data.yaml），收到文件：{dataset}")

    yaml_path, data = _read_data_yaml(dataset)
    names = _parse_names(data)

    base = dataset
    raw_path = data.get("path")
    if isinstance(raw_path, str) and raw_path.strip():
        candidate = Path(raw_path).expanduser()
        base = candidate if candidate.is_absolute() else (dataset / candidate)
        base = base.resolve()

    splits: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    for key in SPLIT_KEYS:
        if key not in data or data[key] in (None, "", []):
            continue
        dirs, listed = _split_dirs(base, key, data[key])
        images = 0
        labels_total = 0
        label_dirs: list[str] = []
        missing_labels: list[str] = []
        for image_dir in dirs:
            if image_dir.is_dir():
                found = [p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
                images += len(found)
            label_dir = _guess_labels_dir(image_dir, dataset, key)
            if label_dir is None:
                missing_labels.append(str(image_dir))
                continue
            label_dirs.append(str(label_dir))
            labels_total += sum(
                1 for p in label_dir.rglob("*.txt")
                if p.name not in ("classes.txt", "train.txt", "val.txt", "test.txt")
            )
        if listed is not None:
            images = listed
        if not dirs:
            raise InvalidInputError(f"data.yaml 中 `{key}` 没有可用的图片目录")
        if missing_labels:
            raise InvalidInputError(
                f"数据集 `{key}` 缺少标签目录：图片目录 {missing_labels[0]} 同级找不到 labels/。"
                "YOLO 数据集应为 images/<split>/ 与 labels/<split>/ 平行结构，"
                "或把标签放在 <dataset>/labels/<split>/ 下。"
            )
        if images == 0:
            raise InvalidInputError(f"数据集 `{key}` 的图片目录里没有图片：{dirs[0]}")
        if labels_total == 0:
            warnings.append(f"`{key}` 的标签目录为空（{label_dirs[0]}），训练可能没有正样本")
        splits[key] = {
            "images_dir": str(dirs[0]),
            "images_dirs": [str(d) for d in dirs],
            "labels_dir": label_dirs[0] if label_dirs else None,
            "images": images,
            "labels": labels_total,
        }

    if "train" not in splits:
        raise InvalidInputError(
            f"data.yaml 缺少 `train` 划分（{yaml_path}）；至少需要 train，建议同时提供 val。"
        )
    if "val" not in splits and "valid" not in splits:
        warnings.append("data.yaml 没有 val/valid 划分：训练期指标只能看训练集")
    if not any(s["labels"] for s in splits.values()):
        raise InvalidInputError("所有 split 的标签都是空的：请检查 labels 目录是否放对了位置")

    return {
        "dataset": str(dataset.resolve()),
        "data_yaml": str(yaml_path.resolve()),
        "nc": len(names),
        "names": names,
        "splits": splits,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# 训练计划 / 命令行
# --------------------------------------------------------------------------- #
def build_train_kwargs(
    *,
    data_yaml: Path,
    base_model: Path,
    runs_dir: Path,
    params: TrainYoloParams,
    device: str,
) -> dict[str, Any]:
    """组装传给 Ultralytics `model.train(**kwargs)` 的参数字典。"""
    kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": int(params.epochs),
        "imgsz": int(params.imgsz),
        "batch": int(params.batch),
        "device": device,
        "workers": int(params.workers),
        "seed": int(params.seed),
        "patience": int(params.patience),
        "optimizer": params.optimizer,
        "lr0": float(params.lr0),
        "project": str(runs_dir),
        "name": params.name,
        "exist_ok": bool(params.exist_ok),
        "resume": bool(params.resume),
        "amp": bool(params.amp),
        "cache": bool(params.cache_imgs),
        "plots": False,
        "verbose": True,
    }
    if params.extra_args:
        kwargs.update(params.extra_args)
    return kwargs


def _argv(kwargs: dict[str, Any]) -> list[str]:
    """人类可读的“等效命令行”，写进 metrics.json 便于复现。"""
    argv = ["yolo", "train"]
    for key, value in kwargs.items():
        text = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
        argv.append(f"{key}={text}")
    return argv


def _tail_lines(path: Path, limit: int = 200) -> str:
    if not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    lines = text.splitlines()
    return "\n".join(lines[-limit:])


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _locate_run_dir(runs_dir: Path, name: str) -> Path | None:
    """找到 Ultralytics 真正写入的输出目录。

    它会因为同名目录已存在而自动改名（train → train-2），所以不能死认 `runs/<name>`。
    优先用同名目录（且已有 results.csv），否则取最新一个带 results.csv 的目录。
    """
    exact = runs_dir / name
    if (exact / "results.csv").is_file():
        return exact
    candidates = [p for p in runs_dir.iterdir() if p.is_dir() and (p / "results.csv").is_file()] \
        if runs_dir.is_dir() else []
    if not candidates:
        return None
    candidates.sort(key=lambda p: (p / "results.csv").stat().st_mtime, reverse=True)
    return candidates[0]


def _parse_results_csv(path: Path) -> list[dict[str, float]]:
    """解析 Ultralytics 的 results.csv（列名可能带 (B) 后缀）。"""
    if not path.is_file():
        return []
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh)
            raw_rows = list(reader)
    except OSError:
        return []

    def pick(row: dict[str, str], *names: str) -> float | None:
        for key, value in row.items():
            if key is None:
                continue
            normalized = key.strip()
            if normalized in names:
                try:
                    val = float(str(value).strip())
                    return val if math.isfinite(val) else None
                except (TypeError, ValueError):
                    return None
        return None

    rows: list[dict[str, float]] = []
    for index, row in enumerate(raw_rows, start=1):
        if not row:
            continue
        epoch = pick(row, "epoch")
        entry = {
            "epoch": int(epoch) if epoch is not None else index,
            "mAP50": pick(row, "metrics/mAP50(B)", "metrics/mAP50", "mAP50") or 0.0,
            "mAP50_95": pick(row, "metrics/mAP50-95(B)", "metrics/mAP50-95", "mAP50-95") or 0.0,
            "precision": pick(row, "metrics/precision(B)", "metrics/precision") or 0.0,
            "recall": pick(row, "metrics/recall(B)", "metrics/recall") or 0.0,
            # 训练损失与学习率：判断「学没学会」比 mAP 更早给信号
            "box_loss": pick(row, "train/box_loss") or 0.0,
            "cls_loss": pick(row, "train/cls_loss") or 0.0,
            # 检测头回归损失：新版本叫 dfl_loss，老版本还是 l1_loss
            "dfl_loss": pick(row, "train/dfl_loss") or pick(row, "train/l1_loss") or 0.0,
            "val_box_loss": pick(row, "val/box_loss") or 0.0,
            "val_cls_loss": pick(row, "val/cls_loss") or 0.0,
            "val_dfl_loss": pick(row, "val/dfl_loss") or pick(row, "val/l1_loss") or 0.0,
            "lr": pick(row, "lr/pg0") or 0.0,
            "time_s": pick(row, "time") or 0.0,
        }
        rows.append(entry)
    return rows


def _epoch_line(row: dict[str, float], total_epochs: int) -> str:
    """每个 epoch 一行的训练日志，跟命令行里看到的那张表一个信息量。"""
    epoch = int(row.get("epoch", 0))
    parts = [
        f"epoch {epoch}/{total_epochs}",
        f"box_loss={row.get('box_loss', 0.0):.4f}",
        f"cls_loss={row.get('cls_loss', 0.0):.4f}",
        f"dfl_loss={row.get('dfl_loss', 0.0):.4f}",
        f"P={row.get('precision', 0.0):.3f}",
        f"R={row.get('recall', 0.0):.3f}",
        f"mAP50={row.get('mAP50', 0.0):.4f}",
        f"mAP50-95={row.get('mAP50_95', 0.0):.4f}",
        f"lr={row.get('lr', 0.0):.5f}",
    ]
    if row.get("time_s"):
        parts.append(f"累计 {row['time_s']:.1f}s")
    return "  ".join(parts)


# --------------------------------------------------------------------------- #
# mock 后端
# --------------------------------------------------------------------------- #
def _mock_curve(epochs: int, seed: int) -> list[dict[str, float]]:
    """确定性假曲线：先陡后缓地逼近 0.9，加一点种子相关抖动。"""
    rnd = random.Random(seed)
    rows: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        t = epoch / float(epochs)
        map50 = 0.25 + 0.63 * (1.0 - math.exp(-2.6 * max(t, 1e-6)))
        map50_95 = map50 * 0.74
        precision = min(0.99, map50 + 0.02)
        recall = max(0.05, map50 - 0.03)
        jitter = rnd.uniform(-0.008, 0.008)
        rows.append({
            "epoch": epoch,
            "mAP50": round(max(0.0, min(0.99, map50 + jitter)), 6),
            "mAP50_95": round(max(0.0, min(0.99, map50_95 + jitter * 0.5)), 6),
            "precision": round(max(0.0, min(0.99, precision + jitter)), 6),
            "recall": round(max(0.0, min(0.99, recall + jitter)), 6),
        })
    return rows


def _write_mock_results_csv(path: Path, rows: list[dict[str, float]]) -> None:
    header = ["epoch", "time", "train/box_loss", "metrics/precision(B)", "metrics/recall(B)",
              "metrics/mAP50(B)", "metrics/mAP50-95(B)"]
    lines = [",".join(header)]
    for i, row in enumerate(rows):
        lines.append(",".join([
            str(int(row["epoch"])),
            f"{1.5 + i * 1.25:.2f}",
            f"{max(0.4, 2.2 - i * 0.05):.5f}",
            f"{row['precision']:.6f}",
            f"{row['recall']:.6f}",
            f"{row['mAP50']:.6f}",
            f"{row['mAP50_95']:.6f}",
        ]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _best_row(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {"epoch": 0, "mAP50": 0.0, "mAP50_95": 0.0, "precision": 0.0, "recall": 0.0}
    # 对齐 Ultralytics best.pt fitness 权重：0.1 * mAP50 + 0.9 * mAP50-95
    return max(
        rows,
        key=lambda r: (
            0.1 * float(r.get("mAP50", 0.0)) + 0.9 * float(r.get("mAP50_95", 0.0)),
            float(r.get("mAP50_95", 0.0)),
        ),
    )


# --------------------------------------------------------------------------- #
# 子进程执行
# --------------------------------------------------------------------------- #
def _kill_tree(proc: subprocess.Popen) -> None:
    """跨平台杀掉训练进程（Windows 需要连子进程一起杀）。"""
    try:
        if os.name == "nt":  # pragma: no cover - Windows 专属
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True, timeout=15, check=False,
            )
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=15)
    except Exception:
        pass


def _src_root() -> Path:
    """src 目录（用于给子进程注入 PYTHONPATH，保证 `-m visionagent...` 可解析）。"""
    return Path(__file__).resolve().parents[3]


class TrainYolo(Skill):
    """Ultralytics YOLO 训练（子进程 + 指标落盘，CPU 可跑）。"""

    id = "train.yolo"
    name = "YOLO 训练"
    category = "train"
    summary = "用 Ultralytics 训练 YOLO 检测模型：子进程隔离、逐 epoch 指标落盘、超时可 kill、支持 mock/离线"
    description = (
        "输入 YOLO 数据集目录（含 data.yaml），输出 best.pt、逐 epoch 指标、run 目录与日志。\n"
        "真实训练在子进程中执行（`python -m visionagent.skills.train._runner`），父进程轮询 "
        "results.csv/status.json 提供进度，超时会 kill 整棵进程树。\n"
        "backend=mock 时完全离线（不 import ultralytics），生成确定性假指标用于测试演示。\n"
        "离线环境不会自动下载官方权重：base_model 必须是本地文件或模型缓存目录里的文件。"
    )
    Inputs = {
        "dataset": PortSpec(type="dataset", required=True, description="YOLO 数据集目录（内含 data.yaml）"),
        "base_model": PortSpec(type="model", required=False, default="yolo11n.pt",
                               description="基础权重（本地路径；默认 yolo11n.pt 需预置在模型缓存目录）"),
    }
    Outputs = {
        "model": PortSpec(type="model", description="最优权重 best.pt（缺失时回退 last.pt）"),
        "metrics": PortSpec(type="json", description="metrics.json：mAP/耗时/逐 epoch 曲线"),
        "run_dir": PortSpec(type="dir", description="Ultralytics run 目录（含 results.csv、weights/）"),
        "log": PortSpec(type="file", description="log.txt：训练输出尾部 200 行"),
    }
    Params = TrainYoloParams
    Tags = ["train", "yolo", "ultralytics", "cpu"]
    Needs = ["ultralytics"]
    GPU = False
    Deterministic = False
    TimeoutS = 24 * 3600
    UI = {"icon": "train", "order": 10}

    # -- 入口 -------------------------------------------------------------
    def run(self, ctx, inputs: dict[str, Any], params: TrainYoloParams) -> SkillResult:
        dataset_value = inputs.get("dataset")
        if dataset_value is None:
            raise InvalidInputError("train.yolo 缺少必需输入 dataset（YOLO 数据集目录，含 data.yaml）")
        dataset = as_path(dataset_value)
        info = inspect_dataset(dataset)
        for message in info["warnings"]:
            ctx.warn(message)

        base_model_value = str(inputs.get("base_model") or "yolo11n.pt")
        cache_dir = Path(ctx.config.cache_dir) / "models" if ctx.config.cache_dir else None
        try:
            base_model = _resolve_base_model(base_model_value, cache_dir)
        except InvalidInputError:
            # mock 后端不会真的加载权重，允许缺文件（仅记录路径）；真实训练/dry_run 必须报错
            if params.backend == "mock" and not params.dry_run:
                ctx.warn(f"mock 后端：基础权重 `{base_model_value}` 不存在，本次不会使用它")
                base_model = Path(base_model_value)
            else:
                raise
        ctx.info(f"数据集校验通过：{info['nc']} 类 / {len(info['splits'])} 个 split",
                 data_yaml=info["data_yaml"])
        ctx.info(f"基础权重：{base_model}")

        if params.dry_run:
            return self._dry_run(ctx, info, base_model, params)
        if params.backend == "mock":
            return self._run_mock(ctx, info, base_model, params, device="cpu")
        if params.backend == "ultralytics":
            ultralytics_module()  # 显式确认依赖存在（缺失即 MissingDependencyError）
            device = _resolve_device(params.device)
            return self._run_real(ctx, info, base_model, params, device)
        # auto
        if not has_ultralytics():
            raise MissingDependencyError("ultralytics", extra="yolo")
        device = _resolve_device(params.device)
        return self._run_real(ctx, info, base_model, params, device)

    # -- dry_run ----------------------------------------------------------
    def _dry_run(self, ctx, info: dict[str, Any], base_model: Path, params: TrainYoloParams) -> SkillResult:
        out = ctx.out_dir()
        runs_dir = out / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        kwargs = build_train_kwargs(
            data_yaml=Path(info["data_yaml"]), base_model=base_model,
            runs_dir=runs_dir, params=params, device=str(params.device),
        )
        plan = {
            "dry_run": True,
            "mock": False,
            "skill": self.id,
            "dataset": info["dataset"],
            "data_yaml": info["data_yaml"],
            "base_model": str(base_model),
            "argv": _argv(kwargs),
            "train_kwargs": kwargs,
            "splits": info["splits"],
            "note": "dry_run：只校验数据集与权重，未启动训练，因此没有任何训练指标。",
        }
        metrics_art = ctx.save_json("metrics.json", plan)
        log_text = "\n".join([
            "train.yolo dry_run",
            f"dataset   : {info['dataset']}",
            f"data.yaml : {info['data_yaml']}",
            f"base_model: {base_model}",
            "未启动训练（dry_run=True），未生成 best.pt 与训练指标。",
        ])
        log_art = ctx.save_text("log.txt", log_text, kind="text")
        (runs_dir / params.name).mkdir(parents=True, exist_ok=True)
        run_art = ctx.save_artifact(runs_dir, kind="dir")
        ctx.info("dry_run：已写出训练计划，未启动训练")
        return SkillResult(
            outputs={"model": None, "metrics": metrics_art, "run_dir": run_art, "log": log_art},
            metrics={},
            data={"summary": {"dry_run": True, "mock": False, "backend": "dry_run",
                              "dataset": info["dataset"], "base_model": str(base_model)},
                  "summary_dry_run": True,
                  "treated_as_dry_run": True},
            message="dry_run：数据集与权重校验通过，未启动训练",
        )

    # -- mock -------------------------------------------------------------
    def _run_mock(self, ctx, info: dict[str, Any], base_model: Path, params: TrainYoloParams,
                  device: str) -> SkillResult:
        started = time.perf_counter()
        out = ctx.out_dir()
        runs_dir = out / "runs"
        run_dir = runs_dir / params.name
        weights_dir = run_dir / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)

        curve = _mock_curve(int(params.epochs), int(params.seed))
        _write_mock_results_csv(run_dir / "results.csv", curve)
        best = _best_row(curve)

        # 占位权重：内容确定（含 seed/epochs），便于测试断言
        placeholder = {
            "mock": True, "skill": self.id, "seed": params.seed, "epochs": params.epochs,
            "imgsz": params.imgsz, "classes": info["names"],
        }
        weight_bytes = b"VISIONAGENT-MOCK-WEIGHTS\n" + json.dumps(
            placeholder, ensure_ascii=False, sort_keys=True).encode("utf-8")
        best_path = weights_dir / "best.pt"
        best_path.write_bytes(weight_bytes)
        (weights_dir / "last.pt").write_bytes(weight_bytes)

        kwargs = build_train_kwargs(
            data_yaml=Path(info["data_yaml"]), base_model=base_model,
            runs_dir=runs_dir, params=params, device=device,
        )
        _write_status(run_dir / "status.json", {"state": "done", "mock": True, "epoch": params.epochs,
                                                "epochs": params.epochs})

        duration = round(time.perf_counter() - started, 3)
        metrics = {
            "mock": True,
            "backend": "mock",
            "dry_run": False,
            "skill": self.id,
            "dataset": info["dataset"],
            "data_yaml": info["data_yaml"],
            "base_model": str(base_model),
            "epochs": int(params.epochs),
            "epochs_done": int(params.epochs),
            "imgsz": int(params.imgsz),
            "batch": int(params.batch),
            "device": device,
            "workers": int(params.workers),
            "seed": int(params.seed),
            "duration_s": duration,
            "num_classes": int(info["nc"]),
            "mAP50": float(best["mAP50"]),
            "mAP50_95": float(best["mAP50_95"]),
            "precision": float(best["precision"]),
            "recall": float(best["recall"]),
            "best_epoch": int(best["epoch"]),
            "argv": _argv(kwargs),
            "per_epoch": curve,
            "splits": info["splits"],
            "note": "mock 后端：未执行真实训练，指标为确定性模拟值。",
        }
        ctx.save_json("metrics.json", metrics)

        log_text = "\n".join([
            "train.yolo mock backend（未启动真实训练）",
            f"dataset  : {info['dataset']}",
            f"base     : {base_model}",
            f"epochs   : {params.epochs}  imgsz={params.imgsz} batch={params.batch} device={device}",
            f"best@ep  : {best['epoch']}  mAP50={best['mAP50']:.4f}  mAP50-95={best['mAP50_95']:.4f}",
            f"权重占位  : {best_path.name}（{len(weight_bytes)} bytes，非真实权重）",
        ])
        ctx.save_text("log.txt", log_text, kind="text")
        return self._finalize_metrics(ctx, metrics, run_dir, runs_dir)

    # 收尾：把 best.pt / metrics.json / log.txt / runs 目录登记为产物
    def _finalize_metrics(self, ctx, metrics: dict[str, Any], run_dir: Path,
                          runs_dir: Path) -> SkillResult:
        out = ctx.out_dir()
        model_src = run_dir / "weights" / "best.pt"
        model_dst = out / "best.pt"
        shutil.copy2(model_src, model_dst)
        model_art = ctx.save_artifact(
            model_dst, kind="model",
            meta={"source": "best.pt", "mock": bool(metrics.get("mock")),
                  "sha256": sha256_file(model_dst), "classes": metrics.get("num_classes")},
        )
        metrics_path = out / "metrics.json"
        metrics_art = ctx.save_artifact(metrics_path, kind="json")
        log_path = out / "log.txt"
        log_art = ctx.save_artifact(log_path, kind="text")
        run_art = ctx.save_artifact(runs_dir, kind="dir", meta={"name": run_dir.name})
        # 把 results.png / 混淆矩阵 / 验证集样例图挑出来单独登记，
        # 否则界面上只能看到一个「浏览目录」，训练曲线白生成了
        plots = register_plots(ctx, run_dir, prefix="train")
        # 兜底：按 per_epoch 画一张曲线，保证 mock 后端与缺失 results.png 时也有图看
        try:
            curve_art = _save_epoch_curve(ctx, metrics)
            if curve_art is not None:
                plots.insert(0, curve_art)
        except Exception as exc:  # noqa: BLE001 - 画图失败不该让训练算失败
            ctx.warn(f"训练曲线绘制失败：{type(exc).__name__}: {exc}")

        summary = {
            "mock": bool(metrics.get("mock")),
            "dry_run": bool(metrics.get("dry_run")),
            "backend": metrics.get("backend"),
            "device": metrics.get("device"),
            "epochs": metrics.get("epochs"),
            "mAP50": metrics.get("mAP50"),
            "mAP50_95": metrics.get("mAP50_95"),
            "model": str(model_art.path),
            "run_dir": str(run_art.path),
            "plots": len(plots),
        }
        ctx.info(f"训练完成（backend={metrics.get('backend')}）："
                 f"mAP50={metrics.get('mAP50'):.4f} mAP50-95={metrics.get('mAP50_95'):.4f}")
        return SkillResult(
            outputs={"model": model_art, "metrics": metrics_art,
                     "run_dir": run_art, "log": log_art},
            metrics={
                "mAP50": float(metrics.get("mAP50") or 0.0),
                "mAP50_95": float(metrics.get("mAP50_95") or 0.0),
                "precision": float(metrics.get("precision") or 0.0),
                "recall": float(metrics.get("recall") or 0.0),
                "epochs": float(metrics.get("epochs") or 0),
                "duration_s": float(metrics.get("duration_s") or 0.0),
                "mock": 1.0 if metrics.get("mock") else 0.0,
            },
            artifacts=plots,
            data={"summary": summary, "mock": bool(metrics.get("mock")),
                  "train_kwargs": metrics.get("train_kwargs") or {},
                  "argv": metrics.get("argv") or []},
            message=(f"训练完成（mock）mAP50={metrics.get('mAP50', 0):.4f}"
                     if metrics.get("mock") else
                     f"训练完成 mAP50={metrics.get('mAP50', 0):.4f}"),
        )

    # -- 真实训练 ---------------------------------------------------------
    def _run_real(self, ctx, info: dict[str, Any], base_model: Path,
                  params: TrainYoloParams, device: str) -> SkillResult:
        out = ctx.out_dir()
        work = ctx.workdir()
        runs_dir = out / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        run_dir = runs_dir / params.name
        # status.json 放在 out/ 根下（与 _runner 里的约定一致）：
        # - 子进程自己算的是 out_dir/status.json，放 run_dir 会让父进程读不到进度
        # - 提前建 runs/<name> 会让 Ultralytics 认为目录已存在，自动改名成 <name>-2
        status_path = out / "status.json"

        kwargs = build_train_kwargs(
            data_yaml=Path(info["data_yaml"]), base_model=base_model,
            runs_dir=runs_dir, params=params, device=device,
        )
        config = {
            "out_dir": str(out),
            "runs_dir": str(runs_dir),
            "base_model": str(base_model),
            "train_kwargs": kwargs,
            "params": {"epochs": int(params.epochs)},
        }
        config_path = work / "train_config.json"
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = [sys.executable, "-m", "visionagent.skills.train._runner", "--config", str(config_path)]
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        src_root = str(_src_root())
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = src_root if not existing else (src_root + os.pathsep + existing)
        creationflags = 0
        if os.name == "nt":  # pragma: no cover - Windows 专属
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        raw_log = work / "train_raw.log"
        timeout = int(params.timeout_s or 0)
        started = time.perf_counter()
        last_epoch = -1
        ctx.info(f"启动训练子进程：{' '.join(cmd)}")
        # 开跑前把关键配置摊开，跟命令行里看到的表头一致，方便对照
        splits = info.get("splits") or {}
        split_desc = "  ".join(
            f"{key}={item.get('images', '?')}图/{item.get('labels', '?')}标签"
            for key, item in splits.items() if isinstance(item, dict)
        )
        ctx.info(
            "训练配置："
            f"model={base_model.name}  task=detect  epochs={params.epochs}  "
            f"imgsz={kwargs.get('imgsz', params.imgsz)}  batch={kwargs.get('batch', params.batch)}  "
            f"device={device}  optimizer={kwargs.get('optimizer', 'auto')}  "
            f"classes={info.get('nc')}  {split_desc}"
        )
        with open(raw_log, "wb") as fh:
            proc = subprocess.Popen(
                cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                cwd=str(out), env=env, creationflags=creationflags,
            )
            try:
                while True:
                    rc = proc.poll()
                    status = _read_json(status_path)
                    active_dir = _locate_run_dir(runs_dir, params.name) or run_dir
                    rows = _parse_results_csv(active_dir / "results.csv")
                    if rows:
                        epoch = int(rows[-1].get("epoch", 0))
                        if epoch != last_epoch:
                            last_epoch = epoch
                            # 每个 epoch 打一行完整指标：损失、P/R、mAP、学习率。
                            # 只有进度条的话，mAP 上不去也看不出是拟合不动还是过拟合。
                            ctx.info(_epoch_line(rows[-1], int(params.epochs)))
                            ctx.progress(min(epoch, int(params.epochs)), int(params.epochs),
                                         f"epoch {epoch}/{params.epochs}")
                    elapsed = time.perf_counter() - started
                    if timeout and elapsed > timeout:
                        _kill_tree(proc)
                        tail = _tail_lines(raw_log)
                        raise SkillTimeoutError(
                            f"训练超时（>{timeout}s），已终止子进程。最后输出：\n{tail[-2000:]}"
                        )
                    ctx.check_cancel()
                    if rc is not None:
                        break
                    time.sleep(1.0)
            except CancelledError:
                _kill_tree(proc)
                raise
            finally:
                if proc.poll() is None:
                    _kill_tree(proc)

        duration = round(time.perf_counter() - started, 3)
        raw_tail = _tail_lines(raw_log, 200)
        status = _read_json(status_path) or {}
        # Ultralytics 在目录已存在时会自动改名（<name>-2），所以以磁盘上真实产物为准
        run_dir = _locate_run_dir(runs_dir, params.name) or run_dir
        rows = _parse_results_csv(run_dir / "results.csv")
        if proc.returncode not in (0, None) or status.get("state") == "error":
            reason = status.get("error") or f"子进程退出码 {proc.returncode}"
            raise ExternalServiceError(
                f"训练失败：{reason}\n--- 训练输出（尾部）---\n{raw_tail[-4000:]}",
                retryable=False,
            )
        if not rows:
            raise ExternalServiceError(
                "训练子进程结束但 results.csv 不存在或为空，无法解析指标。"
                f"\n--- 训练输出（尾部）---\n{raw_tail[-4000:]}", retryable=False,
            )

        best = _best_row(rows)
        weight_src = self._locate_weight(runs_dir, params.name, run_dir=run_dir)
        if weight_src is None:
            raise ExternalServiceError(
                f"训练结束但找不到 best.pt / last.pt（runs 目录：{runs_dir}）", retryable=False,
            )

        metrics = {
            "mock": False,
            "backend": "ultralytics",
            "dry_run": False,
            "skill": self.id,
            "dataset": info["dataset"],
            "data_yaml": info["data_yaml"],
            "base_model": str(base_model),
            "epochs": int(params.epochs),
            "epochs_done": len(rows),
            "imgsz": int(params.imgsz),
            "batch": int(params.batch),
            "device": device,
            "workers": int(params.workers),
            "seed": int(params.seed),
            "duration_s": duration,
            "num_classes": int(info["nc"]),
            "mAP50": float(best["mAP50"]),
            "mAP50_95": float(best["mAP50_95"]),
            "precision": float(best["precision"]),
            "recall": float(best["recall"]),
            "best_epoch": int(best["epoch"]),
            "argv": _argv(kwargs),
            "per_epoch": rows,
            "splits": info["splits"],
            "weight": str(weight_src),
            "log_tail": raw_tail,
        }
        ctx.save_json("metrics.json", metrics)
        log_text = "\n".join([
            f"train.yolo（backend=ultralytics，{duration:.1f}s，device={device}）",
            raw_tail or "（子进程无输出）",
        ])
        ctx.save_text("log.txt", log_text, kind="text")

        # 真实训练可能产生 best.pt 或只有 last.pt，复制进 out/ 并登记
        model_dst = out / "best.pt"
        shutil.copy2(weight_src, model_dst)
        model_art = ctx.save_artifact(
            model_dst, kind="model",
            meta={"source": weight_src.name, "mock": False,
                  "sha256": sha256_file(model_dst), "size": model_dst.stat().st_size},
        )
        metrics_art = ctx.save_artifact(out / "metrics.json", kind="json")
        log_art = ctx.save_artifact(out / "log.txt", kind="text")
        run_art = ctx.save_artifact(runs_dir, kind="dir", meta={"name": run_dir.name})
        plots = register_plots(ctx, run_dir, prefix="train")
        if not plots:
            curve_art = _save_epoch_curve(ctx, metrics)
            if curve_art is not None:
                plots.append(curve_art)

        summary = {
            "mock": False, "dry_run": False, "backend": "ultralytics", "device": device,
            "epochs": int(params.epochs), "epochs_done": len(rows),
            "mAP50": float(best["mAP50"]), "mAP50_95": float(best["mAP50_95"]),
            "model": str(model_art.path), "run_dir": str(run_art.path),
            "plots": len(plots),
        }
        ctx.info(f"训练完成：mAP50={best['mAP50']:.4f} mAP50-95={best['mAP50_95']:.4f}，"
                 f"权重 {weight_src.name}（{human_size(model_dst.stat().st_size)}）")
        return SkillResult(
            outputs={"model": model_art, "metrics": metrics_art,
                     "run_dir": run_art, "log": log_art},
            metrics={
                "mAP50": float(best["mAP50"]),
                "mAP50_95": float(best["mAP50_95"]),
                "precision": float(best["precision"]),
                "recall": float(best["recall"]),
                "epochs": float(len(rows)),
                "duration_s": float(duration),
                "mock": 0.0,
            },
            data={"summary": summary, "mock": False, "argv": _argv(kwargs)},
            artifacts=plots,
            message=f"训练完成：{len(rows)} epochs，mAP50={best['mAP50']:.4f}",
        )

    @staticmethod
    def _locate_weight(runs_dir: Path, name: str, *, run_dir: Path | None = None) -> Path | None:
        dirs: list[Path] = []
        if run_dir is not None:
            dirs.append(run_dir / "weights")
        dirs.append(runs_dir / name / "weights")
        for direct in dirs:
            for filename in ("best.pt", "last.pt"):
                candidate = direct / filename
                if candidate.is_file():
                    return candidate
        for pattern in ("**/weights/best.pt", "**/weights/last.pt"):
            found = [p for p in runs_dir.glob(pattern) if p.is_file()]
            if found:
                found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                return found[0]
        return None


def _write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


SKILLS = [TrainYolo]
