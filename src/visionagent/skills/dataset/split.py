"""dataset.split：把数据集划分为 train/val/test。

- 按图片名 stem 与标签配对；
- `stratified` 按"主类别"（该图框数最多的类，空图单独一组）分层，并尽量保证每个类别在 val 中出现；
- 重复执行时清空并重建 `images/{train,val,test}` 与 `labels/{train,val,test}`（只动数据集目录内部）。
"""

from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from ...kernel.artifacts import as_path
from ...kernel.contracts import PortSpec, SkillResult, utcnow
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill
from ...shared.images import IMAGE_EXTS
from ...server.dataset_files import iter_images, root_duplicates
from ...shared.labels import ClassMap
from ...shared.yolo_pack import build_bundle
from .ingest import CANCEL_EVERY, unique_name, write_data_yaml

SPLITS = ("train", "val", "test")
EMPTY_GROUP = "__empty__"


class SplitParams(BaseModel):
    val_ratio: float = Field(0.2, ge=0.0, le=0.9, description="验证集比例")
    test_ratio: float = Field(0.0, ge=0.0, le=0.9, description="测试集比例，0 表示不划分 test")
    seed: int = Field(42, description="随机种子（同输入同参数必得同划分）")
    strategy: Literal["random", "stratified"] = Field(
        "random", description="random=整体随机；stratified=按主类别分层"
    )
    copy_mode: Literal["copy", "move"] = Field(
        "move",
        description="move 把原图移进 split 子目录（默认，每张图只占一份）；"
                    "copy 在 images/ 根下另留一份原图（会占双份路径，统计与下游需注意去重）",
    )
    make_bundle: bool = Field(
        False,
        description="额外打一个可直接训练的 zip。默认关闭：数据集大时 zip 很占空间，"
                    "需要时在数据集卡片点「训练包」按需导出即可",
    )

    @model_validator(mode="after")
    def _check_ratios(self) -> "SplitParams":
        if self.val_ratio + self.test_ratio >= 1.0:
            raise ValueError("val_ratio + test_ratio 必须 < 1.0（要给 train 留样本）")
        return self


# --------------------------------------------------------------------------- #
# 数据集扫描
# --------------------------------------------------------------------------- #
def _images_root(ds: Path) -> Path:
    cand = ds / "images"
    if cand.is_dir():
        return cand
    if ds.is_dir() and any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in ds.iterdir()):
        return ds
    raise InvalidInputError(f"{ds} 下没有 images/ 目录，也不是图片目录（不是 dataset.ingest 产物？）")


def _labels_root(ds: Path, images_root: Path) -> Path:
    cand = ds / "labels"
    return cand if cand.is_dir() else images_root


def _class_ids(label_path: Path) -> list[int]:
    if not label_path.is_file():
        return []
    ids: list[int] = []
    for line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            ids.append(int(float(parts[0])))
        except ValueError:
            continue
    return ids


def _order_key(name: str) -> tuple[str, str]:
    """划分顺序只取决于文件名，不受图片当前所在子目录影响。

    否则「先划分一次，再划分一次」时，第二轮的图片已经在 train/、val/ 里，
    排序一变，同样的 seed 会得到不同结果——划分就不再可复现。
    """
    return (Path(name).name.lower(), name)


def _primary_class(ids: list[int]) -> int | None:
    """主类别 = 框数最多的类；平票取 id 小的，保证确定性。"""
    if not ids:
        return None
    counts: dict[int, int] = {}
    for i in ids:
        counts[i] = counts.get(i, 0) + 1
    return min(counts, key=lambda k: (-counts[k], k))


def _link_or_copy(src: Path, dst: Path) -> None:
    """copy 模式下优先硬链接：原图保留，但和划分副本共用同一份数据，不额外占磁盘。

    跨盘或文件系统不支持硬链接时回退真实复制，行为不失败。
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if dst.exists():
            dst.unlink()
        os.link(src, dst)
        return
    except OSError:
        pass
    shutil.copy2(src, dst)


def _load_class_map(ds: Path) -> ClassMap:
    try:
        return ClassMap.load(ds)
    except Exception:
        return ClassMap([])


def _counts_for(n: int, val_ratio: float, test_ratio: float) -> tuple[int, int]:
    """给定分组样本量，返回 (n_val, n_test)，并保证 n>1 时 train 至少 1 张。"""
    n_val = max(1, int(round(n * val_ratio))) if (val_ratio > 0 and n >= 2) else 0
    n_test = max(1, int(round(n * test_ratio))) if (test_ratio > 0 and n >= 2) else 0
    while n > 1 and n_val + n_test >= n:
        if n_test > 0:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            break
    return n_val, n_test


def _random_assign(names: list[str], rng: random.Random, val_ratio: float,
                   test_ratio: float) -> dict[str, str]:
    shuffled = list(names)
    rng.shuffle(shuffled)
    n_val, n_test = _counts_for(len(shuffled), val_ratio, test_ratio)
    out: dict[str, str] = {}
    for i, nm in enumerate(shuffled):
        out[nm] = "val" if i < n_val else ("test" if i < n_val + n_test else "train")
    return out


def _stratified_assign(info: dict[str, dict[str, Any]], rng: random.Random, val_ratio: float,
                       test_ratio: float, warnings: list[str]) -> dict[str, str]:
    groups: dict[str, list[str]] = {}
    for name in sorted(info, key=_order_key):
        groups.setdefault(info[name]["group"], []).append(name)
    out: dict[str, str] = {}
    for group in sorted(groups):
        names = groups[group]
        rng.shuffle(names)
        n_val, n_test = _counts_for(len(names), val_ratio, test_ratio)
        if len(names) == 1:
            warnings.append(
                f"分层组 {group} 只有 1 张图，只能进 train（该类在 val 的覆盖由后续补充逻辑处理）"
            )
        for i, nm in enumerate(names):
            out[nm] = "val" if i < n_val else ("test" if i < n_val + n_test else "train")
    return out


def _ensure_val_coverage(assign: dict[str, str], info: dict[str, dict[str, Any]],
                         class_map: ClassMap, warnings: list[str]) -> list[dict[str, Any]]:
    """每个类别尽量在 val 里至少出现 1 次（样本足够时）。"""
    fixed: list[dict[str, Any]] = []
    all_ids = sorted({cid for item in info.values() for cid in item["ids"]})
    for cid in all_ids:
        covered = any(assign[nm] == "val" and cid in info[nm]["ids"] for nm in assign)
        if covered:
            continue
        candidates = [nm for nm in assign if assign[nm] == "train" and cid in info[nm]["ids"]]
        moved: str | None = None
        for nm in candidates:
            group = info[nm]["group"]
            group_train = sum(1 for k in assign if assign[k] == "train" and info[k]["group"] == group)
            if group_train < 2:
                continue
            # 保护多标签共现类：挪走该图不能让任意其他共现类在 train 里归零
            safe = True
            for other_cid in set(info[nm]["ids"]):
                other_train = sum(
                    1 for k in assign if assign[k] == "train" and k != nm and other_cid in info[k]["ids"]
                )
                if other_train == 0:
                    safe = False
                    break
            if safe:
                moved = nm
                break
        if moved:
            assign[moved] = "val"
            fixed.append({"class": class_map.name_of(cid), "class_id": cid, "moved": moved})
        else:
            warnings.append(
                f"类别 {class_map.name_of(cid)}(id={cid}) 在 val 中缺失，且没有可安全移动的 train 图"
            )
    return fixed


# --------------------------------------------------------------------------- #
# Skill
# --------------------------------------------------------------------------- #
class DatasetSplit(Skill):
    """按随机或分层策略划分 train/val/test，并重写 data.yaml。"""

    id = "dataset.split"
    name = "划分数据集"
    category = "dataset"
    summary = "把数据集按比例（可分层）划分为 train/val/test，重写 data.yaml 并输出 split.json"
    Inputs = {
        "dataset": PortSpec(type="dataset", required=True, description="dataset.ingest 产出的数据集目录"),
    }
    Outputs = {
        "dataset": PortSpec(type="dataset", description="同一数据集目录（已生成 split 子目录）"),
        "split": PortSpec(type="json", description="划分结果：每张图去向、各 split 统计、seed"),
        # 只有 make_bundle=true 才会有这个产物，所以标成非必填，
        # 否则每次都会报「缺少声明的输出 ['train_bundle']」。
        "train_bundle": PortSpec(type="file", required=False,
                                 description="可直接训练的 zip（需 make_bundle=true；否则用数据集卡片「训练包」按需导出）"),
    }
    Params = SplitParams
    Tags = ["dataset", "split", "train"]
    TimeoutS = 3600

    @staticmethod
    def _resolve_dataset(ctx, value: Any) -> Path:
        """数据集路径统一解析成绝对路径。

        输入可能是 `projects/<id>/datasets/<name>` 这种相对工作区的路径。
        不转绝对的话，后面 `ctx.save_artifact(ds)` 会把它拼到步骤目录下，
        报出「产物不存在：runs/<run>/steps/split/projects/...」这种看不懂的错。
        """
        p = as_path(value)
        if p.is_absolute():
            return p.resolve()
        for base in (Path(ctx.config.home), Path(ctx.config.data_dir), Path.cwd()):
            candidate = (base / p)
            if candidate.exists():
                return candidate.resolve()
        return (Path(ctx.config.home) / p).resolve()

    def run(self, ctx, inputs: dict[str, Any], params: SplitParams) -> SkillResult:  # type: ignore[override]
        ds = self._resolve_dataset(ctx, inputs["dataset"])
        if not ds.exists():
            raise InvalidInputError(f"数据集目录不存在：{ds}")
        if not ds.is_dir():
            raise InvalidInputError(f"dataset 端口需要目录，收到文件：{ds}")

        images_root = _images_root(ds)
        labels_root = _labels_root(ds, images_root)
        # 递归收集：已经划分过的数据集，图片在 images/train、images/val 里。
        # 这样「再分一次」是把所有图重新打散，而不是只看根目录那几张。
        found = sorted(iter_images(images_root), key=lambda item: item[0].as_posix())
        # copy 模式会在根目录留一份原图，同时 split 子目录里也有一份。
        # 这些根目录副本是冗余的：统计时按「子目录里的那份」为准，
        # 否则再划分一次会把同一张图当成两张。
        dup_rel = set(root_duplicates(images_root))
        if dup_rel:
            found = [(rel, p) for rel, p in found if rel not in dup_rel]
        if not found:
            raise InvalidInputError(f"{images_root} 下没有图片，无法划分")
        # 只是 root 一层时保持原来的「扁平命名」，有子目录时用相对路径做唯一键
        nested = any(len(rel.parts) > 1 for rel, _ in found)
        images = [p for _rel, p in found]
        rel_of = {p: rel for rel, p in found}

        class_map = _load_class_map(ds)
        warnings: list[str] = []
        info: dict[str, dict[str, Any]] = {}
        missing_labels = 0
        for idx, p in enumerate(images, start=1):
            if idx % CANCEL_EVERY == 0:
                ctx.check_cancel()
            # 标签按相对路径找（划分过的数据是 labels/train/x.txt）
            rel = rel_of[p]
            label = labels_root / rel.with_suffix(".txt")
            if not label.is_file():
                label = labels_root / f"{p.stem}.txt"
            ids = _class_ids(label)
            if not ids:
                missing_labels += 1
            primary = _primary_class(ids)
            # 键用相对路径的 posix 形式，保证 train/x 与 val/x 不冲突
            info[rel.as_posix()] = {
                "ids": ids,
                "primary": primary,
                "group": class_map.name_of(primary) if primary is not None else EMPTY_GROUP,
                "boxes": len(ids),
            }
        if missing_labels == len(images):
            warnings.append("所有图片都没有标签：将退化为按空图划分（stratified 会把它们归为一组）")
        elif missing_labels:
            warnings.append(f"{missing_labels} 张图片没有标签，按空图处理")
        if params.copy_mode == "copy":
            warnings.append(
                "copy 模式会在 images/ 根下保留原图，数据集里的图片文件数会是两份；"
                "统计和下游导入都按文件数算，想避免翻倍请用 copy_mode=move（默认）"
            )

        rng = random.Random(params.seed)
        names = sorted(info, key=_order_key)
        if params.strategy == "stratified":
            assign = _stratified_assign(info, rng, params.val_ratio, params.test_ratio, warnings)
            fixed = (
                _ensure_val_coverage(assign, info, class_map, warnings)
                if params.val_ratio > 0
                else []
            )
            if fixed:
                ctx.info(f"为保证类别覆盖，额外移动 {len(fixed)} 张图到 val")
        else:
            assign = _random_assign(names, rng, params.val_ratio, params.test_ratio)
            fixed = []
            if len(names) < 2:
                warnings.append("样本少于 2 张，只能全部进 train")

        # 防止内容完全相同的重复图跨 train/val/test 泄露：按文件 SHA-256 对齐到同一 split
        import hashlib

        by_digest: dict[str, list[str]] = {}
        for rel_name in names:
            img_path = images_root / Path(rel_name)
            if img_path.is_file():
                try:
                    digest = hashlib.sha256(img_path.read_bytes()).hexdigest()
                    by_digest.setdefault(digest, []).append(rel_name)
                except OSError:
                    continue
        leak_fixed = 0
        for grp in by_digest.values():
            if len(grp) <= 1:
                continue
            splits_in_grp = {assign[m] for m in grp if m in assign}
            if len(splits_in_grp) > 1:
                target_split = "train" if "train" in splits_in_grp else assign[grp[0]]
                for m in grp:
                    if assign.get(m) != target_split:
                        assign[m] = target_split
                        leak_fixed += 1
        if leak_fixed:
            warnings.append(f"检测到完全重复图片，已将 {leak_fixed} 张副本对齐到同一划分以防止数据泄露")

        # -- 先暂存所有图片/标签 ----------------------------------------------
        # 再划分时源文件可能正躺在 images/train 里；直接清空目录会把源删掉。
        # 所以先把它们挪进隐藏暂存区，清空 split 目录后再从暂存区分发。
        staging = ds / ".split-staging"
        if staging.exists():
            shutil.rmtree(staging)
        staged: dict[str, Path] = {}          # 原始相对路径 -> 暂存文件
        staged_labels: dict[str, Path] = {}
        for name in sorted(assign, key=_order_key):
            rel_src = Path(name)
            src = images_root / rel_src
            if not src.is_file():
                continue
            dst = staging / "images" / rel_src
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            staged[name] = dst
            label_candidates = [labels_root / rel_src.with_suffix(".txt"),
                                labels_root / f"{Path(name).stem}.txt"]
            for lc in label_candidates:
                if lc.is_file():
                    ldst = staging / "labels" / rel_src.with_suffix(".txt")
                    ldst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(lc), str(ldst))
                    staged_labels[name] = ldst
                    break

        # -- 清空旧的 split 目录（只动数据集内部） ----------------------------
        for split in SPLITS:
            for base in {images_root, labels_root}:
                target = base / split
                if target.is_dir():
                    shutil.rmtree(target)
                elif target.exists():
                    target.unlink()

        # -- 移动/复制 --------------------------------------------------------
        rel_prefix = ""
        try:
            rel_prefix = images_root.relative_to(ds).as_posix()
        except ValueError:
            rel_prefix = images_root.name
        if rel_prefix == ".":
            rel_prefix = ""

        counts = {s: 0 for s in SPLITS}
        boxes = {s: 0 for s in SPLITS}
        class_boxes: dict[str, dict[str, int]] = {s: {} for s in SPLITS}
        used_by_split: dict[str, set[str]] = {s: set() for s in SPLITS}
        total = len(assign)
        for idx, (name, split) in enumerate(sorted(assign.items()), start=1):
            if idx % CANCEL_EVERY == 0:
                ctx.check_cancel()
                ctx.progress(idx, total, f"写入 {split}")
            img_src = staged.get(name) or (images_root / Path(name))
            if not img_src.is_file():
                warnings.append(f"划分时找不到源图片，已跳过：{name}")
                continue
            img_dir = images_root / split
            img_dir.mkdir(parents=True, exist_ok=True)
            # 目标名用「文件名」扁平化：split 目录内部不再保留原来的子目录层级
            dst_name = unique_name(img_src.name, used_by_split[split])
            img_dst = img_dir / dst_name
            if params.copy_mode == "move":
                shutil.move(str(img_src), str(img_dst))
            else:
                _link_or_copy(img_src, img_dst)

            label_src = staged_labels.get(name)
            if label_src is not None and label_src.is_file():
                label_dir = labels_root / split
                label_dir.mkdir(parents=True, exist_ok=True)
                label_dst = label_dir / f"{Path(dst_name).stem}.txt"
                if params.copy_mode == "move":
                    shutil.move(str(label_src), str(label_dst))
                else:
                    shutil.copy2(label_src, label_dst)

            counts[split] += 1
            boxes[split] += len(info[name]["ids"])
            for cid in info[name]["ids"]:
                cname = class_map.name_of(cid)
                class_boxes[split][cname] = class_boxes[split].get(cname, 0) + 1

        # copy 模式：暂存区里剩下的原图放回 images/ 根下（扁平），
        # 保持「原图留在根目录、split 里是副本」的语义；放回原子目录会和副本重复。
        if params.copy_mode == "copy":
            for _name, src in staged.items():
                if not src.is_file():
                    continue
                back = images_root / src.name
                back.parent.mkdir(parents=True, exist_ok=True)
                if back.exists():
                    back.unlink()
                shutil.move(str(src), str(back))
            for _name, src in staged_labels.items():
                if not src.is_file():
                    continue
                back = labels_root / f"{src.stem}.txt"
                back.parent.mkdir(parents=True, exist_ok=True)
                if back.exists():
                    back.unlink()
                shutil.move(str(src), str(back))
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

        # 收尾：把可能残留的空子目录清掉（划分后图片都进了 split 目录）
        if params.copy_mode == "move":
            for sub in sorted(images_root.rglob("*"), reverse=True):
                if sub.is_dir() and sub.name not in SPLITS and not any(sub.iterdir()):
                    try:
                        sub.rmdir()
                    except OSError:
                        pass

        # -- 重写 data.yaml ---------------------------------------------------
        train_rel = f"{rel_prefix}/train" if rel_prefix else "train"
        val_rel = f"{rel_prefix}/val" if rel_prefix else "val"
        test_rel = f"{rel_prefix}/test" if rel_prefix else "test"
        write_data_yaml(
            ds,
            class_map.names,
            train=train_rel,
            val=val_rel,
            test=test_rel if counts["test"] else None,
        )
        if not counts["train"]:
            warnings.append("train 为空：请检查 val_ratio/test_ratio")
        if not counts["val"]:
            warnings.append("val 为空：data.yaml 指向不存在的 val 目录，训练前请调整比例")

        split_doc: dict[str, Any] = {
            "dataset": ds.name,
            "created_at": utcnow(),
            "seed": params.seed,
            "strategy": params.strategy,
            "val_ratio": params.val_ratio,
            "test_ratio": params.test_ratio,
            "copy_mode": params.copy_mode,
            "counts": counts,
            "stats": {
                s: {
                    "images": counts[s],
                    "boxes": boxes[s],
                    "classes": dict(sorted(class_boxes[s].items(), key=lambda kv: (-kv[1], kv[0]))),
                }
                for s in SPLITS
            },
            "coverage_fixes": fixed,
            "assignments": [
                {
                    # name 用文件名（用户看的是图名）；path 是它在数据集里的相对位置，
                    # 再划分时源图可能已经在 train/ 里，光看 name 分不清来源
                    "name": Path(name).name,
                    "path": name,
                    "split": split,
                    "primary_class": (
                        class_map.name_of(info[name]["primary"])
                        if info[name]["primary"] is not None
                        else None
                    ),
                    "boxes": info[name]["boxes"],
                }
                for name, split in sorted(assign.items())
            ],
            "warnings": warnings,
        }
        split_path = ds / "split.json"
        content = json.dumps(split_doc, ensure_ascii=False, indent=2)
        split_path.write_text(content, encoding="utf-8")
        # 步骤产物目录里留一份：数据集在运行目录之外时也能登记产物
        step_split = ctx.out_dir() / "split.json"
        step_split.write_text(content, encoding="utf-8")
        split_art = ctx.save_artifact(step_split, kind="json", meta={"seed": params.seed,
                                                                    "dataset": str(ds)})

        run_root = Path(ctx.run_dir).resolve()
        if ds.is_relative_to(run_root):
            dataset_out: Any = ctx.save_artifact(
                ds,
                kind="dataset",
                meta={"counts": counts, "strategy": params.strategy, "seed": params.seed},
                name=ds.name,
            )
        else:
            # 数据集在项目目录里（就地划分），不复制进运行目录：
            # 登记产物只允许指向 run 内，这里直接给路径，不报错也不算异常。
            warnings.append(
                f"数据集是就地划分的（{ds}），不复制进本次运行目录，"
                "目录产物未单独登记；划分结果见 split.json。"
            )
            dataset_out = str(ds)
        ctx.info(f"划分完成：train={counts['train']} val={counts['val']} test={counts['test']}")
        ctx.progress(total, total, "划分完成")

        # -- 打训练包 ---------------------------------------------------------
        outputs: dict[str, Any] = {"dataset": dataset_out, "split": split_doc}
        artifacts = [split_art]
        metrics: dict[str, float] = {
            "train": float(counts["train"]),
            "val": float(counts["val"]),
            "test": float(counts["test"]),
            "boxes": float(sum(boxes.values())),
        }
        if params.make_bundle:
            try:
                bundle_info = build_bundle(
                    ds, ctx.out_dir() / f"{ds.name}-train.zip", name=ds.name
                )
                # 记录到 split.json，运行详情里能直接看到包信息
                split_doc["train_bundle"] = {
                    "path": bundle_info["path"],
                    "size": bundle_info["size"],
                    "files": bundle_info["files"],
                    "splits": bundle_info["splits"],
                    "classes": bundle_info["classes"],
                }
                split_path.write_text(
                    json.dumps(split_doc, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                step_split.write_text(
                    json.dumps(split_doc, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                bundle_art = ctx.save_artifact(
                    Path(bundle_info["path"]), kind="archive",
                    meta={"files": bundle_info["files"], "classes": bundle_info["classes"]},
                )
                artifacts.append(bundle_art)
                outputs["train_bundle"] = ctx.save_artifact(
                    Path(bundle_info["path"]), kind="archive", name=f"{ds.name}-train.zip"
                )
                metrics["bundle_mb"] = round(bundle_info["size"] / 1024 / 1024, 2)
                ctx.info(
                    f"训练包已生成：{Path(bundle_info['path']).name}"
                    f"（{bundle_info['files']} 个文件，{bundle_info['size'] / 1024 / 1024:.1f} MB）"
                )
            except Exception as exc:  # noqa: BLE001 - 打包失败不该让划分白做
                warnings.append(f"训练包生成失败（划分本身已完成）：{type(exc).__name__}: {exc}")

        return SkillResult(
            outputs=outputs,
            metrics=metrics,
            artifacts=artifacts,
            message=f"train={counts['train']} / val={counts['val']} / test={counts['test']}（{params.strategy}, seed={params.seed}）",
            warnings=warnings,
        )


SKILLS = [DatasetSplit]
