"""label.statistics：标签统计（逐类框数/图片数/面积/置信度 + CSV）。"""

from __future__ import annotations

import csv
from typing import Any

from ...kernel.artifacts import as_path
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.skill import Skill
from ...shared.geometry import area
from ...shared.labels import LabelStore
from .convert import read_store

CSV_HEADER = ["class", "boxes", "images", "ratio", "avg_area", "avg_score"]


def _per_class_rows(store: LabelStore) -> list[dict[str, Any]]:
    boxes: dict[str, int] = {}
    images: dict[str, int] = {}
    area_sum: dict[str, float] = {}
    scores: dict[str, list[float]] = {}
    for item in store.images.values():
        seen: set[str] = set()
        for d in item.detections:
            cname = store.class_map.name_of(d.class_id)
            boxes[cname] = boxes.get(cname, 0) + 1
            area_sum[cname] = area_sum.get(cname, 0.0) + area(d.xywh)
            if d.score is not None:
                scores.setdefault(cname, []).append(float(d.score))
            if cname not in seen:
                images[cname] = images.get(cname, 0) + 1
                seen.add(cname)
    total = sum(boxes.values())
    rows = []
    for cname, n in sorted(boxes.items(), key=lambda kv: (-kv[1], kv[0])):
        sc = scores.get(cname, [])
        rows.append({
            "class": cname,
            "boxes": n,
            "images": images.get(cname, 0),
            "ratio": round(n / total, 4) if total else 0.0,
            "avg_area": round(area_sum.get(cname, 0.0) / n, 6) if n else 0.0,
            "avg_score": round(sum(sc) / len(sc), 4) if sc else None,
        })
    return rows


class LabelStatistics(Skill):
    """标签集合统计：规模、空图、类别分布、逐类面积/置信度，并导出 class_csv。"""

    id = "label.statistics"
    name = "标签统计"
    category = "label"
    summary = "统计标签规模与类别分布，输出逐类框数/图片数/平均面积/平均置信度与 CSV"
    Inputs = {
        "labels": PortSpec(type="label_set", required=True, description="标签集合"),
    }
    Outputs = {
        "stats": PortSpec(type="json", description="统计结果（含 per_class 明细）"),
        "table": PortSpec(type="table", description="逐类表格 [{class,boxes,images,ratio,avg_area,avg_score}]"),
        "class_csv": PortSpec(type="file", description="逐类统计 CSV 产物"),
    }
    Tags = ["label", "stats"]
    TimeoutS = 1200

    def run(self, ctx, inputs: dict[str, Any], params) -> SkillResult:  # type: ignore[override]
        src = as_path(inputs["labels"])
        # 还没标过的数据集也允许统计：给出「0 框」的结论并报警，而不是整步失败
        store = read_store(src, allow_empty=True)
        warn_list = []
        if not store.images:
            warn_list.append(f"{src} 里没有任何标签文件：这是一个还没标注的数据集")
        stats = store.statistics()
        rows = _per_class_rows(store)

        csv_path = ctx.out_dir() / "class_stats.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k) for k in CSV_HEADER})
        csv_art = ctx.save_artifact(csv_path, kind="file", meta={"rows": len(rows)})

        stats = {
            **stats,
            "source": str(src),
            "classes": len(store.class_map),
            "per_class": rows,
            "total_boxes": store.total_boxes(),
        }
        ctx.info(f"统计完成：{len(store.images)} 图 / {store.total_boxes()} 框 / {len(rows)} 类")
        for msg in warn_list:
            ctx.warn(msg)
        return SkillResult(
            outputs={"stats": stats, "table": rows, "class_csv": csv_art},
            metrics={
                "images": float(len(store.images)),
                "boxes": float(store.total_boxes()),
                "classes": float(len(rows)),
                "empty_images": float(stats.get("empty_images", 0)),
            },
            warnings=warn_list,
            message=f"{len(store.images)} 图 / {store.total_boxes()} 框 / {len(rows)} 类",
        )


SKILLS = [LabelStatistics]
