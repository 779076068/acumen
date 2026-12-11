"""dataset.scan：扫描素材目录，产出图片清单与摘要。

纯只读：不移动、不修改、不删除任何源文件；只在步骤产物目录里写一份索引 JSON。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill
from ...shared.images import image_sha256, image_size, list_images, resolve_images

CANCEL_EVERY = 50


class ScanParams(BaseModel):
    recursive: bool = Field(True, description="是否递归扫描子目录")
    dedupe: bool = Field(True, description="按 sha256 去重：同一内容只保留第一张（其余记入 summary.duplicates）")
    exts: list[str] | None = Field(
        None, description="限定扩展名，如 ['jpg','png']（带不带点都行）；None 表示常见图片格式"
    )
    limit: int = Field(0, ge=0, description="最多扫描多少张，0 表示不限")
    shuffle: bool = Field(
        False,
        description="先打乱再取前 limit 张（随机抽样）；limit=0 时无意义",
    )
    seed: int = Field(42, description="打乱用的随机种子，固定种子保证抽样可复现")
    compute_hash: bool = Field(True, description="是否计算 sha256（dedupe=true 时强制计算）")
    min_size: int = Field(0, ge=0, description="最小文件字节数，小于该值的文件被跳过（过滤占位/损坏文件）")


def _hist(values: list[int]) -> dict[str, int]:
    """{像素值: 张数}，键按数值排序，便于阅读与 diff。"""
    counts: dict[int, int] = {}
    for v in values:
        counts[int(v)] = counts.get(int(v), 0) + 1
    return {str(k): counts[k] for k in sorted(counts)}


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:  # 单个文件输入时 root 是文件本身
        return path.name


def resolve_image_inputs(value: Any, limit: int | None = None) -> list[Path]:
    """把 image_set 输入解析成图片路径列表（目录 / 单图 / 记录列表 / 清单 JSON）。

    先摊平 `{"images": [...]}` 与清单 JSON：`shared.images.resolve_images` 对嵌套
    list 目前只展开一层（顶层 list 可以），这里做一层防御性归一。
    """
    if isinstance(value, dict) and isinstance(value.get("images"), list):
        value = value["images"]
    elif isinstance(value, (str, Path)) and str(value).lower().endswith(".json"):
        try:
            data = json.loads(Path(value).read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("images"), list):
                value = data["images"]
        except (OSError, ValueError):
            pass
    return resolve_images(value, recursive=True, limit=limit)


class DatasetScan(Skill):
    """遍历图片目录，产出宽高/字节/哈希清单与尺寸分布摘要。"""

    id = "dataset.scan"
    name = "扫描素材"
    category = "dataset"
    summary = "扫描图片目录：宽高、字节数、sha256 去重、尺寸分布，生成可复用的图片索引"
    Inputs = {
        "source": PortSpec(type="image_dir", required=True, description="待扫描的图片目录（或单张图片）"),
    }
    Outputs = {
        "images": PortSpec(
            type="image_set",
            description="图片记录清单 [{name,path,rel,width,height,size,sha256,duplicate_of}]"
                        "（image_set：下游可用 resolve_images 直接消费）",
        ),
        "summary": PortSpec(type="json", description="摘要 {count,total_bytes,width_hist,height_hist,duplicates,...}"),
        "index_file": PortSpec(type="file", description="落盘的索引 JSON（完整清单 + 摘要 + 参数）"),
    }
    Params = ScanParams
    Tags = ["dataset", "scan", "dedupe"]
    TimeoutS = 1800

    def run(self, ctx, inputs: dict[str, Any], params: ScanParams) -> SkillResult:  # type: ignore[override]
        src = as_path(inputs["source"])
        if not src.exists():
            raise InvalidInputError(f"扫描目录不存在：{src}")

        # 随机抽样：先拿到全部（不设 limit），打乱后再截断，
        # 否则 limit 会固定取目录里排在前面的那几张，每次「抽样」都是同一批。
        take = params.limit or None
        files = list_images(
            src,
            recursive=params.recursive,
            exts=params.exts,
            limit=None if params.shuffle else take,
        )
        if params.shuffle:
            import random

            random.Random(params.seed).shuffle(files)
            if take:
                files = files[:take]
        if not files:
            raise InvalidInputError(
                f"{src} 下没有找到图片（recursive={params.recursive}, exts={params.exts or '默认'}）"
            )

        need_hash = bool(params.compute_hash or params.dedupe)
        if params.dedupe and not params.compute_hash:
            ctx.warn("dedupe=true 需要内容哈希，已自动开启 sha256 计算")

        root = src if src.is_dir() else src.parent
        images: list[dict[str, Any]] = []
        duplicates: list[dict[str, Any]] = []
        widths: list[int] = []
        heights: list[int] = []
        seen: dict[str, str] = {}  # sha256 -> 首次出现的 name
        skipped_small = 0
        unreadable: list[str] = []
        total_bytes = 0
        warnings: list[str] = []

        total = len(files)
        ctx.progress(0, total, "开始扫描")
        for idx, p in enumerate(files, start=1):
            if idx % CANCEL_EVERY == 0:
                ctx.check_cancel()
                ctx.progress(idx, total, "扫描中")
            try:
                size = p.stat().st_size
            except OSError as exc:
                unreadable.append(p.name)
                warnings.append(f"无法读取文件信息：{p.name}（{exc}）")
                continue
            if params.min_size and size < params.min_size:
                skipped_small += 1
                continue
            try:
                width, height = image_size(p)
            except Exception as exc:  # PIL 打不开：损坏/非图片
                unreadable.append(p.name)
                warnings.append(f"图片无法解码，已跳过：{p.name}（{exc}）")
                continue

            digest = image_sha256(p) if need_hash else ""
            duplicate_of: str | None = None
            if digest:
                first = seen.get(digest)
                if first is None:
                    seen[digest] = p.name
                else:
                    duplicate_of = first
                    duplicates.append(
                        {"name": p.name, "path": str(p), "sha256": digest,
                         "duplicate_of": first, "size": size}
                    )
            record = {
                "name": p.name,
                "path": str(p),
                "rel": _rel(p, root),
                "width": width,
                "height": height,
                "size": size,
                "sha256": digest,
                "duplicate_of": duplicate_of,
            }
            if duplicate_of and params.dedupe:
                continue  # 去重：清单里只保留首张，副本记在 summary.duplicates
            images.append(record)
            widths.append(width)
            heights.append(height)
            total_bytes += size

        if not images:
            raise InvalidInputError(
                f"{src} 下没有可用图片（共扫描 {total} 个文件，跳过 {skipped_small} 个小文件、"
                f"{len(unreadable)} 个无法解码）"
            )

        summary: dict[str, Any] = {
            "source": str(src),
            "count": len(images),
            "total_bytes": total_bytes,
            "width_hist": _hist(widths),
            "height_hist": _hist(heights),
            "duplicates": duplicates,
            "duplicate_count": len(duplicates),
            "scanned": total,
            "skipped_small": skipped_small,
            "unreadable": len(unreadable),
            "recursive": params.recursive,
            "dedupe": params.dedupe,
            "compute_hash": need_hash,
            "exts": params.exts,
        }

        index = ctx.save_json(
            "scan_index.json",
            {"source": str(src), "params": params.model_dump(), "summary": summary, "images": images},
            kind="json",
        )

        if duplicates:
            ctx.warn(f"发现 {len(duplicates)} 个重复图片（sha256 相同），已去重")
        if unreadable:
            ctx.warn(f"{len(unreadable)} 个文件无法解码，已跳过")
        ctx.info(f"扫描完成：{len(images)} 张可用图片（共 {total} 个候选文件）")
        ctx.progress(total, total, "扫描完成")

        return SkillResult(
            outputs={"images": images, "summary": summary, "index_file": index},
            metrics={
                "images": float(len(images)),
                "bytes": float(total_bytes),
                "duplicates": float(len(duplicates)),
                "unreadable": float(len(unreadable)),
            },
            message=f"扫描到 {len(images)} 张图片，共 {len(duplicates)} 个重复",
            warnings=warnings,
        )


SKILLS = [DatasetScan]
