"""生成演示数据集：纯色背景 + 几何形状，附 YOLO 真值标签。

用法：
    python tools/make_demo_dataset.py --out data/demo --images 24 --classes 3

输出：
    data/demo/images/*.jpg
    data/demo/labels/*.txt      (YOLO 归一化)
    data/demo/classes.txt
    data/demo/gt.json           (便于评测的真值摘要)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def make_image(width: int, height: int, rng: random.Random):
    from PIL import Image, ImageDraw

    bg = tuple(rng.randint(20, 90) for _ in range(3))
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    classes = [
        ("circle", (230, 70, 60)),
        ("rect", (60, 200, 120)),
        ("triangle", (70, 140, 240)),
    ]
    detections = []
    for shape_name, color in classes:
        if rng.random() < 0.55:
            continue
        w = rng.randint(width // 8, width // 3)
        h = rng.randint(height // 8, height // 3)
        x = rng.randint(0, width - w - 1)
        y = rng.randint(0, height - h - 1)
        if shape_name == "circle":
            draw.ellipse([x, y, x + w, y + h], fill=color, outline=(255, 255, 255))
        elif shape_name == "rect":
            draw.rectangle([x, y, x + w, y + h], fill=color, outline=(255, 255, 255))
        else:
            draw.polygon([(x + w // 2, y), (x, y + h), (x + w, y + h)], fill=color)
        cx, cy = (x + w / 2) / width, (y + h / 2) / height
        detections.append((shape_name, cx, cy, w / width, h / height))
    return img, detections


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--images", type=int, default=24)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--blank-ratio", type=float, default=0.15, help="负样本比例（无目标）")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    classes = ["circle", "rect", "triangle"]

    summary = []
    for i in range(args.images):
        img, dets = make_image(args.width, args.height, rng)
        if rng.random() < args.blank_ratio:
            dets = []
        name = f"demo_{i:04d}"
        img.save(out / "images" / f"{name}.jpg", quality=90)
        lines = []
        for shape, cx, cy, w, h in dets:
            lines.append(f"{classes.index(shape)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (out / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                    encoding="utf-8")
        summary.append({"image": f"{name}.jpg", "boxes": len(dets),
                        "classes": sorted({d[0] for d in dets})})

    (out / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    (out / "gt.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已生成 {args.images} 张演示图片 → {out}")
    print(f"  图片: {out / 'images'}")
    print(f"  标签: {out / 'labels'}")
    print(f"  类别: {classes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
