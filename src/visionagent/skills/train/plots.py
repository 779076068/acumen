"""把训练/评估目录里的可视化图登记成产物，让运行监控页能直接看到。

Ultralytics 会在 `<run_dir>` 里写 `results.png`、`confusion_matrix.png`、
`val_batch0_pred.jpg` 这类图，但它们埋在目录产物里，界面上只显示「浏览目录」。
这里把它们挑出来单独登记，并给一个中文友好名。
"""

from __future__ import annotations

from pathlib import Path

# Ultralytics 常见输出图 → 展示名
KNOWN_PLOTS: dict[str, str] = {
    "results.png": "训练曲线",
    "results.svg": "训练曲线",
    "confusion_matrix.png": "混淆矩阵",
    "confusion_matrix_normalized.png": "混淆矩阵（归一化）",
    "PR_curve.png": "PR 曲线",
    "P_curve.png": "精确率曲线",
    "R_curve.png": "召回率曲线",
    "F1_curve.png": "F1 曲线",
    "labels.png": "标签分布",
    "labels_correlogram.png": "标签相关性",
    "val_batch0_labels.jpg": "验证集标注样例",
    "val_batch0_pred.jpg": "验证集预测样例",
    "val_batch1_labels.jpg": "验证集标注样例 2",
    "val_batch1_pred.jpg": "验证集预测样例 2",
    "val_batch2_labels.jpg": "验证集标注样例 3",
    "val_batch2_pred.jpg": "验证集预测样例 3",
    "train_batch0.jpg": "训练批次样例",
}

PLOT_SUFFIXES = {".png", ".jpg", ".jpeg", ".svg", ".webp"}


def find_plots(root: Path, limit: int = 24) -> list[tuple[str, Path]]:
    """在目录里找出可视化图，返回 [(友好名, 路径)]，按已知顺序优先、其余按文件名。"""
    if not root.is_dir():
        return []
    found: list[tuple[str, Path]] = []
    seen: set[Path] = set()

    # 1) 先按已知清单找（含下一层，Ultralytics 有时写在子目录）
    for name, label in KNOWN_PLOTS.items():
        for path in sorted(root.rglob(name)):
            if path.is_file() and path not in seen:
                seen.add(path)
                found.append((label, path))

    # 2) 再收集其它图片（跳过 val_batch 之外的杂图）
    for path in sorted(root.rglob("*")):
        if len(found) >= limit:
            break
        if not path.is_file() or path in seen:
            continue
        if path.suffix.lower() not in PLOT_SUFFIXES:
            continue
        # 跳过权重目录里的预览、以及数据集图片副本
        parts = {p.lower() for p in path.relative_to(root).parts}
        if parts & {"weights", "datasets", "images", "labels"}:
            continue
        seen.add(path)
        found.append((path.stem, path))

    return found[:limit]


def register_plots(ctx, root: Path, *, prefix: str = "plot", limit: int = 24) -> list:
    """把图登记成 artifact；返回登记成功的 artifact 列表。"""
    from ...kernel.errors import ArtifactError

    artifacts = []
    for label, path in find_plots(root, limit=limit):
        try:
            art = ctx.save_artifact(
                path,
                kind="image",
                meta={"label": label, "role": "plot"},
                name=f"{prefix}-{path.stem}{path.suffix}",
            )
            artifacts.append(art)
        except (ArtifactError, OSError):
            continue
    return artifacts
