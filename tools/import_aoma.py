"""D:\demo / D:\demo_hbb 数据集导入平台：两个项目 + 分层抽样。

数据事实（已探查）：
    D:\demo\testdata\images\test    254 张示例工件表面图（2448x2048）
    D:\demo\testdata\labels\test    184 个 YOLO txt（类别索引 0/1/2，无 classes.txt）
    D:\demo_hbb\20260911\hbb\d1     3000 张整板图（5120x5120）
    D:\demo_hbb\20260911\hbb\d1_crop        33940 张切块 + d1_crop_labels（scratch/stain/bubble）
    D:\demo_hbb\20260911\hbb\d2_crop        37617 张切块 + d2_crop_labels（同上 3 类）
    D:\demo_hbb\20260910_cap_quadrants      1668 张四等分切块（螺钉帽）
    D:\demo_hbb\20260910_cap_quadrants_labels  1668 个单类标签（索引 0，每张约 1 框）

导入策略：
    示例工件缺陷检测 ← hbb-d1（d1_crop 分层抽样）+ hbb-d2（d2_crop 分层抽样）+ demo-dataset（全量）
    底脚螺钉检测   ← cap-quadrants（全量 1668）

用法：
    python tools/import_demo.py --dry-run     # 只统计，不复制
    python tools/import_demo.py               # 真导入
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import httpx

BASE = "http://127.0.0.1:8771"
ROOT = Path(__file__).resolve().parents[1]
PWD = re.search(r"密码：(.+)", (ROOT / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")).group(1).strip()

AOMA = Path(r"D:\demo\testdata")
HBB = Path(r"D:\demo_hbb")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 每个数据集最多取多少张（0 = 全量）
MAX_PER_DATASET = 3000
HBB_CLASSES = ["scratch", "stain", "bubble"]
CAP_CLASSES = ["cap_screw"]


# --------------------------------------------------------------------------- #
# 数据准备
# --------------------------------------------------------------------------- #
def _read_yolo(path: Path) -> list[tuple[int, list[float]]]:
    rows: list[tuple[int, list[float]]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                rows.append((int(float(parts[0])), [float(x) for x in parts[1:5]]))
            except ValueError:
                continue
    except OSError:
        pass
    return rows


def stratified(images: list[Path], labels_dir: Path, *, max_total: int, min_per_class: int = 0) -> list[Path]:
    """按主类别分层抽样，尽量覆盖所有类别。"""
    if max_total <= 0 or len(images) <= max_total:
        return images
    buckets: dict[int, list[Path]] = defaultdict(list)
    for img in images:
        rows = _read_yolo(labels_dir / f"{img.stem}.txt")
        key = rows[0][0] if rows else -1
        buckets[key].append(img)
    classes = sorted(k for k in buckets if k >= 0)
    picked: list[Path] = []
    if classes:
        # 均匀分配名额，剩余给样本多的类
        quota = max(min_per_class, max_total // len(classes))
        for cls in classes:
            picked.extend(buckets[cls][:quota])
        rest = [p for cls in classes for p in buckets[cls][quota:]]
        picked.extend(rest[: max(0, max_total - len(picked))])
    else:
        picked = images[:max_total]
    return picked[:max_total]


def plan_dataset(name: str, images_dir: Path, labels_dir: Path, classes: list[str],
                 *, max_total: int, label_suffix_pairs: bool = False) -> dict:
    images = [p for p in sorted(images_dir.iterdir()) if p.suffix.lower() in IMG_EXT] if images_dir.is_dir() else []
    picked = stratified(images, labels_dir, max_total=max_total)
    boxes: dict[int, int] = defaultdict(int)
    labeled = 0
    for img in picked:
        rows = _read_yolo(labels_dir / f"{img.stem}.txt")
        if rows:
            labeled += 1
        for cls, _ in rows:
            boxes[cls] += 1
    return {
        "name": name,
        "images_dir": str(images_dir),
        "labels_dir": str(labels_dir),
        "classes": classes,
        "available": len(images),
        "picked": picked,
        "labeled": labeled,
        "boxes": dict(sorted(boxes.items())),
    }


def build_plan(max_total: int) -> list[dict]:
    hbb_project = [
        plan_dataset("hbb-d1", HBB / "20260911/hbb/d1_crop", HBB / "20260911/hbb/d1_crop_labels",
                     HBB_CLASSES, max_total=max_total),
        plan_dataset("hbb-d2", HBB / "20260911/hbb/d2_crop", HBB / "20260911/hbb/d2_crop_labels",
                     HBB_CLASSES, max_total=max_total),
        plan_dataset("demo-dataset", AOMA / "images/test", AOMA / "labels/test",
                     HBB_CLASSES, max_total=0),
    ]
    cap_project = [
        plan_dataset("cap-quadrants", HBB / "20260910_cap_quadrants", HBB / "20260910_cap_quadrants_labels",
                     CAP_CLASSES, max_total=0),
    ]
    return {
        "projects": [
            {"name": "示例工件缺陷检测", "description": "demo冰箱示例工件表面缺陷：划痕 / 脏污 / 漏泡", "datasets": hbb_project},
            {"name": "底脚螺钉检测", "description": "示例工件底脚螺钉帽检测（四等分切块，单类）", "datasets": cap_project},
        ]
    }


# --------------------------------------------------------------------------- #
# 导入
# --------------------------------------------------------------------------- #
def ensure_project(c: httpx.Client, name: str, description: str) -> dict:
    for p in c.get(f"{BASE}/api/projects").json()["projects"]:
        if p["name"] == name:
            print(f"  复用项目 {name}（{p['id']}）")
            return p
    r = c.post(f"{BASE}/api/projects", json={"name": name, "description": description})
    r.raise_for_status()
    p = r.json()["project"]
    print(f"  新建项目 {name}（{p['id']}）")
    return p


def ensure_dataset(c: httpx.Client, pid: str, name: str, classes: list[str]) -> Path:
    base = f"{BASE}/api/projects/{pid}/datasets"
    r = c.post(base, json={"name": name})
    if r.status_code == 409:
        print(f"    数据集 {name} 已存在，清空后重导")
        c.delete(f"{base}/{name}")
        r = c.post(base, json={"name": name})
    r.raise_for_status()
    c.put(f"{base}/{name}/classes", json={"classes": classes}).raise_for_status()
    info = c.get(f"{base}/{name}").json()
    return Path(info["path"])


def copy_dataset(c: httpx.Client, pid: str, item: dict) -> dict:
    target = ensure_dataset(c, pid, item["name"], item["classes"])
    images_out = target / "images"
    labels_out = target / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    copied_imgs = 0
    copied_lbls = 0
    for img in item["picked"]:
        dst = images_out / img.name
        if not dst.exists():
            try:
                shutil.copy2(img, dst)
                copied_imgs += 1
            except OSError as exc:
                print(f"      ! 复制失败 {img.name}: {exc}")
                continue
        src_lbl = Path(item["labels_dir"]) / f"{img.stem}.txt"
        if src_lbl.is_file():
            shutil.copy2(src_lbl, labels_out / src_lbl.name)
            if src_lbl.stat().st_size > 0:
                copied_lbls += 1

    info = c.get(f"{BASE}/api/projects/{pid}/datasets/{item['name']}").json()
    return {
        "name": item["name"],
        "images": info["images"],
        "labeled": info["labeled"],
        "boxes": info["boxes"],
        "classes": info["classes"],
        "copied_images": copied_imgs,
        "copied_labeled": copied_lbls,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max", type=int, default=MAX_PER_DATASET, help="每个切块数据集最多取多少张")
    args = ap.parse_args()

    plan = build_plan(args.max)
    print("=== 计划 ===")
    for proj in plan["projects"]:
        print(f"\n[项目] {proj['name']} — {proj['description']}")
        for ds in proj["datasets"]:
            print(f"  · {ds['name']}: 可选 {ds['available']} 张 → 取 {len(ds['picked'])} 张，"
                  f"已标注 {ds['labeled']}，类别 {ds['classes']}")
            print(f"      框数分布: {ds['boxes']}")

    total = sum(len(d["picked"]) for p in plan["projects"] for d in p["datasets"])
    print(f"\n合计 {total} 张图")
    if args.dry_run:
        print("（dry-run，不写入）")
        return 0

    with httpx.Client(timeout=300) as c:
        c.post(f"{BASE}/api/auth/login", json={"username": "admin", "password": PWD}).raise_for_status()
        report = []
        for proj in plan["projects"]:
            p = ensure_project(c, proj["name"], proj["description"])
            for ds in proj["datasets"]:
                print(f"\n[导入] {proj['name']} / {ds['name']} …")
                out = copy_dataset(c, p["id"], ds)
                print(f"  → {out['images']} 图 / {out['labeled']} 已标注 / {out['boxes']} 框")
                report.append({"project": proj["name"], "pid": p["id"], **out})

    out_file = ROOT / "runs" / "_import_demo_report.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完成，报告：{out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
