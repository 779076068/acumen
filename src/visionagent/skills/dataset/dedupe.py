"""dataset.dedupe：基于感知哈希（dHash）的近重复图像检测与去重聚类。

零外部重依赖（仅使用 Pillow + 标准库），适用于：
- 发现视频抽帧连拍、重压缩 JPEG、轻微裁剪/亮度变化导致的近重复图；
- 输出去重后的图片清单与重复簇，防止同一场景同时落入训练集与验证集造成 mAP 虚高。
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill
from ...shared.images import resolve_images


def compute_dhash(path: Path, hash_size: int = 8) -> int:
    """计算 64 位（8x8）梯度差异感知哈希（dHash）。"""
    from PIL import Image

    with Image.open(path) as im:
        gray = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        pixels = list(gray.getdata())
    bits = 0
    row_w = hash_size + 1
    for r in range(hash_size):
        offset = r * row_w
        for c in range(hash_size):
            bits = (bits << 1) | (1 if pixels[offset + c] > pixels[offset + c + 1] else 0)
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def cluster_near_duplicates(
    items: list[tuple[Path, int]],
    *,
    max_hamming: int = 6,
) -> list[list[Path]]:
    """把汉明距离 <= max_hamming 的图片聚为同一近重复簇（按输入顺序保留首图作代表）。"""
    reps: list[tuple[int, list[Path]]] = []
    for path, h in items:
        matched = False
        for rep_hash, members in reps:
            if hamming_distance(h, rep_hash) <= max_hamming:
                members.append(path)
                matched = True
                break
        if not matched:
            reps.append((h, [path]))
    return [members for _, members in reps]


class DedupeParams(BaseModel):
    max_hamming: int = Field(6, ge=0, le=32, description="dHash 最大汉明距离（0=几乎完全相同，6~10=连拍/重压缩相似）")
    hash_size: int = Field(8, ge=4, le=16, description="感知哈希网格边长（默认 8 → 64 bit）")
    copy_unique: bool = Field(False, description="是否把去重后的代表图片导出到输出目录")


class DatasetDedupe(Skill):
    """基于感知哈希（dHash）检测近重复图片并产出聚类清单与去重列表。"""

    id = "dataset.dedupe"
    name = "近重复图像去重"
    category = "dataset"
    summary = "使用 dHash 感知哈希识别连拍/重压缩近重复图，输出重复簇与去重图片列表"
    Inputs = {
        "images": PortSpec(type="image_set", required=True, description="待检测的图片目录、清单或路径列表"),
    }
    Outputs = {
        "unique_images": PortSpec(type="json", description="去重后的代表图片路径列表"),
        "clusters": PortSpec(type="json", description="近重复聚类清单（每组 >=2 张相似图）"),
        "summary": PortSpec(type="json", description="去重统计摘要"),
    }
    Params = DedupeParams
    Tags = ["dataset", "dedupe", "phash", "quality"]
    TimeoutS = 1800

    def run(self, ctx, inputs: dict[str, Any], params: DedupeParams) -> SkillResult:  # type: ignore[override]
        files = resolve_images(inputs["images"])
        if not files:
            raise InvalidInputError(f"未在输入中找到任何图片：{as_path(inputs['images'])}")

        hashed: list[tuple[Path, int]] = []
        unreadable: list[str] = []
        total = len(files)
        for idx, path in enumerate(files, 1):
            if idx % 20 == 0:
                ctx.check_cancel()
            try:
                hashed.append((path, compute_dhash(path, hash_size=params.hash_size)))
            except Exception as exc:  # noqa: BLE001
                unreadable.append(f"{path.name}: {type(exc).__name__}")
            if idx % 50 == 0 or idx == total:
                ctx.progress(idx, total, f"计算感知哈希 {idx}/{total}")

        all_clusters = cluster_near_duplicates(hashed, max_hamming=params.max_hamming)
        unique_paths = [grp[0] for grp in all_clusters]
        dup_clusters = [
            {
                "representative": str(grp[0]),
                "duplicates": [str(p) for p in grp[1:]],
                "size": len(grp),
            }
            for grp in all_clusters
            if len(grp) > 1
        ]
        dup_count = sum(c["size"] - 1 for c in dup_clusters)

        artifacts = []
        out_dir_path = None
        if params.copy_unique:
            out_dir = ctx.out_dir("unique_images")
            used_names: set[str] = set()
            for p in unique_paths:
                name = p.name
                n = 2
                while name in used_names:
                    name = f"{p.stem}_{n}{p.suffix}"
                    n += 1
                used_names.add(name)
                shutil.copy2(p, out_dir / name)
            art = ctx.save_artifact(out_dir, kind="image_dir", meta={"images": len(unique_paths)})
            artifacts.append(art)
            out_dir_path = art.path

        summary = {
            "total_images": total,
            "readable_images": len(hashed),
            "unique_images": len(unique_paths),
            "duplicate_images": dup_count,
            "duplicate_clusters": len(dup_clusters),
            "duplicate_ratio": round(dup_count / max(1, len(hashed)), 4),
            "max_hamming": params.max_hamming,
            "unreadable": unreadable[:20],
            "unique_dir": out_dir_path,
        }
        ctx.save_json("clusters.json", dup_clusters)
        ctx.save_json("summary.json", summary)
        ctx.info(
            f"近重复检测完成：共 {len(hashed)} 张，唯一 {len(unique_paths)} 张，"
            f"发现 {len(dup_clusters)} 组共 {dup_count} 张近重复图（汉明距离≤{params.max_hamming}）"
        )
        return SkillResult(
            outputs={
                "unique_images": [str(p) for p in unique_paths],
                "clusters": dup_clusters,
                "summary": summary,
            },
            metrics={
                "total_images": float(len(hashed)),
                "unique_images": float(len(unique_paths)),
                "duplicate_images": float(dup_count),
                "duplicate_clusters": float(len(dup_clusters)),
            },
            artifacts=artifacts,
            message=f"{len(hashed)} 张图中发现 {dup_count} 张近重复（保留 {len(unique_paths)} 张唯一图）",
        )


SKILLS = [DatasetDedupe]
