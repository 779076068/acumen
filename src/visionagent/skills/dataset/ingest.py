"""dataset.ingest：把散落的图片 + 标签固化成自包含的数据集版本目录。

产物布局（与 Ultralytics / YOLO 习惯一致）::

    <step>/out/datasets/<name>/
    ├─ images/            # 扁平化的图片（重名自动加后缀）
    ├─ labels/            # 与 images 同名的 YOLO txt
    ├─ classes.txt        # 类别名，一行一个
    ├─ data.yaml          # path/train/val/nc/names，split 时被重写
    └─ meta.json          # 来源、参数、统计、时间、sha256 汇总
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import warnings
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path
from ...kernel.contracts import PortSpec, SkillResult, utcnow
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill
from ...shared.images import image_sha256
from ...shared.labels import ClassMap, ImageLabels, LabelStore, load_labels, save_yolo
from .scan import resolve_image_inputs

CANCEL_EVERY = 50
_BAD_NAME_CHARS = re.compile(r'[<>:"|?*\x00-\x1f]')
LINK_MODES = ("copy", "hardlink", "symlink")


# --------------------------------------------------------------------------- #
# 公共小工具（split 也复用）
# --------------------------------------------------------------------------- #
def write_data_yaml(
    dataset_dir: str | Path,
    class_names: list[str],
    train: str = "images/train",
    val: str = "images/val",
    test: str | None = None,
    path: str = "",
) -> Path:
    """写 YOLO data.yaml。

    `path` 默认写数据集目录的**绝对路径**：Ultralytics 解析相对 path 时是按当前工作目录，
    而训练子进程的 cwd 在 run 的 out/ 下，写 `.` 会导致 images not found。
    需要可移植（打训练包）时显式传 path="."。
    """
    ds = Path(dataset_dir)
    ds.mkdir(parents=True, exist_ok=True)
    if not str(path).strip():
        try:
            path = ds.resolve().as_posix()
        except OSError:  # pragma: no cover
            path = "."
    payload: dict[str, Any] = {
        "path": path,
        "train": train,
        "val": val,
    }
    if test:
        payload["test"] = test
    payload["nc"] = len(class_names)
    payload["names"] = list(class_names)
    p = ds / "data.yaml"
    p.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def write_classes_txt(dataset_dir: str | Path, class_names: list[str]) -> Path:
    p = Path(dataset_dir) / "classes.txt"
    p.write_text("\n".join(class_names) + ("\n" if class_names else ""), encoding="utf-8")
    return p


def safe_dir_name(name: str) -> str:
    """校验版本目录名：拒绝路径穿越，替换 Windows 非法字符。"""
    raw = str(name or "").strip()
    if not raw:
        raise InvalidInputError("数据集名称不能为空")
    if raw in (".", "..") or "/" in raw or "\\" in raw or ".." in raw:
        raise InvalidInputError(f"数据集名称非法（不允许路径分隔符/..）：{name!r}")
    cleaned = _BAD_NAME_CHARS.sub("_", raw).strip(" .")
    if not cleaned:
        raise InvalidInputError(f"数据集名称非法：{name!r}")
    return cleaned[:80]


def version_dir(parent: Path, name: str) -> Path:
    """同名目录已存在时追加 -v2/-v3…，绝不覆盖已有版本。"""
    parent.mkdir(parents=True, exist_ok=True)
    cand = parent / name
    if not cand.exists():
        return cand
    i = 2
    while (parent / f"{name}-v{i}").exists():
        i += 1
    return parent / f"{name}-v{i}"


def unique_name(name: str, used: set[str]) -> str:
    """扁平化时的重名处理：a.jpg / a.jpg → a.jpg / a_2.jpg（大小写不敏感）。"""
    p = Path(name)
    stem, suffix = p.stem, p.suffix
    cand = name
    i = 1
    while cand.casefold() in used:
        i += 1
        cand = f"{stem}_{i}{suffix}"
    used.add(cand.casefold())
    return cand


def _place(src: Path, dst: Path, mode: str) -> tuple[str, str | None]:
    """按 link_mode 落盘，失败自动回退 copy。返回 (实际模式, 回退原因)。"""
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return "hardlink", None
        except OSError as exc:
            shutil.copy2(src, dst)
            return "copy", f"hardlink 失败（{exc}）"
    if mode == "symlink":
        try:
            os.symlink(src, dst)
            return "symlink", None
        except OSError as exc:
            shutil.copy2(src, dst)
            return "copy", f"symlink 失败（{exc}）"
    shutil.copy2(src, dst)
    return "copy", None


def _guess_labels_dir(images_src: Path) -> Path | None:
    """从图片目录推断标签目录：标准 YOLO 布局里 labels/ 与 images/ 同级。

    依次尝试：
      1. `<dir>/labels`            目录里直接带标签
      2. `<dir 的父级>/labels`      dir 本身就叫 images
      3. `<dir>/labels/train` 等   划分过的结构（有子目录时取父级 labels）
    """
    root = images_src if images_src.is_dir() else images_src.parent

    def has_txt(p: Path) -> bool:
        """目录里有标签 txt 就算（含子目录：划分过的数据标签在 labels/train 里）。"""
        if not p.is_dir():
            return False
        skip = {"classes.txt", "train.txt", "val.txt", "test.txt"}
        for t in p.rglob("*.txt"):
            if t.name not in skip:
                return True
        return False

    candidates = [root / "labels"]
    if root.name.lower() in ("images", "imgs", "jpegimages"):
        candidates.append(root.parent / "labels")
    candidates.append(root.parent / "labels")
    for cand in candidates:
        if has_txt(cand):
            return cand
    return None


def _read_class_names(path: Path) -> list[str]:
    """从 classes.txt / data.yaml / classmap.json 里读类别名。"""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return []
    suffix = Path(path).suffix.lower()
    if suffix in (".yaml", ".yml"):
        import yaml

        try:
            data = yaml.safe_load(text) or {}
        except Exception:  # noqa: BLE001
            return []
        names = data.get("names")
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
        if isinstance(names, list):
            return [str(x) for x in names]
        return []
    if suffix == ".json":
        import json

        try:
            data = json.loads(text)
        except ValueError:
            return []
        if isinstance(data, dict):
            data = data.get("names") or data.get("classes") or []
        if isinstance(data, dict):
            return [str(data[k]) for k in sorted(data, key=lambda x: int(x))]
        return [str(x) for x in data] if isinstance(data, list) else []
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _guess_classes_file(*dirs: Path | None) -> Path | None:
    """类别表可能在 labels/、图片目录、或它们的父目录里。

    传进来的目录可能是 None（比如 images 给的是一串文件而不是目录），跳过即可。
    """
    for d in dirs:
        if d is None:
            continue
        for cand in ("classes.txt", "classmap.json", "data.yaml"):
            p = Path(d) / cand
            if p.is_file():
                return p
    return None


# --------------------------------------------------------------------------- #
# Skill
# --------------------------------------------------------------------------- #
# pydantic 会警告"字段名 copy 遮蔽了 BaseModel.copy"；对外参数名由 Skill 契约固定为 copy
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=r'Field name "copy".*', category=UserWarning)

    class IngestParams(BaseModel):
        name: str = Field("dataset", description="版本目录名；同名已存在时自动加 -v2/-v3，不覆盖")
        copy: bool = Field(
            True, description="是否把图片复制/链接进数据集；false 时只写元数据并引用源目录"
        )
        link_mode: Literal["copy", "hardlink", "symlink"] = Field(
            "copy", description="图片落盘方式；hardlink/symlink 失败自动回退 copy 并告警"
        )
        class_names: list[str] | None = Field(None, description="显式类别表；None 时从标签目录推断")
        include_empty: bool = Field(True, description="是否包含「标注过但没有框」的图片（负样本）")
        include_unlabeled: bool = Field(
            False,
            description="是否包含「完全没有标签文件」的图片；默认排除，避免把没跑过的图混进数据集",
        )
        limit: int = Field(0, ge=0, description="最多导入多少张图，0 表示不限")
        dedupe: bool = Field(
            True,
            description="按内容去重：同一张图在源目录里出现多次（比如 images/ 根目录留了一份、"
                        "images/train 里又有一份）只收一次，避免数据集凭空翻倍",
        )


class DatasetIngest(Skill):
    """建立自包含的数据集版本目录（images/ + labels/ + classes.txt + data.yaml + meta.json）。"""

    id = "dataset.ingest"
    name = "建立数据集版本"
    category = "dataset"
    summary = "把图片与标签导入为数据集版本：扁平化、重名改名、YOLO 标签、data.yaml、meta.json"
    Inputs = {
        "images": PortSpec(type="image_set", required=True,
                           description="原始图片：目录 / 单图 / dataset.scan 的图片记录列表 / 清单 JSON"),
        "labels": PortSpec(type="label_set", required=False,
                           description="标签集合；留空时自动识别同级 labels/（标准 YOLO 布局）"),
    }
    Outputs = {
        "dataset": PortSpec(type="dataset", description="数据集版本目录（images/ labels/ classes.txt data.yaml meta.json）"),
        "summary": PortSpec(type="json", description="导入摘要：图片/标签/框数、链接方式、告警"),
    }
    Params = IngestParams
    Tags = ["dataset", "ingest", "yolo"]
    TimeoutS = 3600

    def run(self, ctx, inputs: dict[str, Any], params: IngestParams) -> SkillResult:  # type: ignore[override]
        images_value = inputs["images"]
        # image_set：目录 / Artifact / 单图 / dataset.scan 的记录列表 / 清单 JSON 都能接
        images_src: Path | None = None
        if isinstance(images_value, (str, Path)) or hasattr(images_value, "abs_path"):
            images_src = as_path(images_value)
            if not images_src.exists():
                raise InvalidInputError(f"图片路径不存在：{images_src}")
            ref_dir: Path | None = images_src if images_src.is_dir() else images_src.parent
        else:
            ref_dir = None
        if not params.copy and ref_dir is None:
            raise InvalidInputError(
                "copy=false 需要 images 是目录/清单文件路径（内联图片列表无法被 data.yaml 引用）"
            )

        name = safe_dir_name(params.name)
        ds_dir = version_dir(ctx.out_dir("datasets"), name)
        images_dir = ds_dir / "images"
        labels_dir = ds_dir / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        warnings: list[str] = []

        # -- 读标签 -----------------------------------------------------------
        labels_value = inputs.get("labels")
        labels_src: Path | None = None
        store: LabelStore | None = None
        labels_empty = False
        auto_labels = False
        if labels_value is not None:
            labels_src = as_path(labels_value)
            if not labels_src.exists():
                raise InvalidInputError(f"标签路径不存在：{labels_src}")
            preset = ClassMap(params.class_names) if params.class_names else None
            try:
                # 数据集可能压根还没标过：这时候应该是「导进去 + 报警」，不是整步失败
                store = load_labels(labels_src, class_map=preset, allow_empty=True)
                if not store.images:
                    labels_empty = True
                    warnings.append(
                        f"标签目录 {labels_src} 里没有任何标签文件，按未标注图片导入"
                    )
            except Exception as exc:
                raise InvalidInputError(f"读取标签失败（{labels_src}）：{exc}") from exc
        elif ref_dir is not None:
            # 没填 labels 时自动从图片目录找：标准 YOLO 布局 labels/ 与 images/ 同级。
            # 这样「指向一个目录就把图和标签都收进来」，不用手填两个输入。
            guessed = _guess_labels_dir(ref_dir)
            if guessed is not None:
                preset = ClassMap(params.class_names) if params.class_names else None
                try:
                    store = load_labels(guessed, class_map=preset)
                    labels_src = guessed
                    auto_labels = True
                except Exception as exc:  # noqa: BLE001 - 自动识别失败不该中断导入
                    warnings.append(f"自动识别到标签目录 {guessed}，但读取失败：{exc}")
        if store is None:
            warnings.append("未提供标签：仅导入图片，labels/ 为空目录（后续可再 merge/convert）")
        elif auto_labels:
            warnings.append(f"未指定 labels，已自动识别标签目录：{labels_src}")
        elif params.class_names:
            missing = [n for n in params.class_names if n not in store.class_map.names]
            if missing:
                warnings.append(f"class_names 中这些类别在标签里没有出现：{', '.join(missing[:10])}")

        # 类别表：没显式给时，从标签目录/图片目录/它们的父目录里找 classes.txt
        if not params.class_names and store is not None and not store.class_map.names:
            cand = _guess_classes_file(labels_src, ref_dir, ref_dir.parent if ref_dir else Path("."))
            if cand is not None:
                try:
                    store.class_map = ClassMap.load(cand)
                except Exception:  # noqa: BLE001
                    pass

        class_map = store.class_map.copy() if store is not None else ClassMap([])
        if params.class_names:
            # 以显式类别表为准（顺序稳定），标签里多出来的类别追加在末尾，避免 id 错位
            merged = ClassMap(params.class_names)
            merged.extend([n for n in class_map.names if n not in merged])
            class_map = merged

        # -- 收集图片 ---------------------------------------------------------
        try:
            files = resolve_image_inputs(images_value, limit=params.limit or None)
        except InvalidInputError:
            raise
        except Exception as exc:
            raise InvalidInputError(f"解析图片输入失败：{exc}") from exc
        if not files:
            raise InvalidInputError(f"{images_src or '图片输入'} 下没有图片可导入")

        used: set[str] = set()
        src_stems: dict[str, Path] = {}
        modes: dict[str, int] = {m: 0 for m in LINK_MODES}
        fallback_reason: str | None = None
        copied: list[Path] = []
        copied_bytes = 0
        skipped_empty = 0
        skipped_unlabeled = 0
        skipped_duplicate = 0
        seen_content: dict[tuple[int, str], Path] = {}
        total = len(files)
        # 用列表而不是 stem 字典：划分后的数据 train/x.jpg 与 val/x.jpg 主干相同，
        # 用 stem 做键会互相覆盖，最后只剩一张的标签。
        pairs: list[tuple[ImageLabels, str]] = []

        ctx.progress(0, total, "开始导入")
        for idx, p in enumerate(files, start=1):
            if idx % CANCEL_EVERY == 0:
                ctx.check_cancel()
                ctx.progress(idx, total, "导入中")
            # 内容去重：划分过的数据集里，同一张图可能在根目录和 split 子目录各有一份，
            # 只按文件名去重是不够的（名字不同、内容相同），必须比内容。
            if params.dedupe:
                try:
                    size = p.stat().st_size
                    digest = image_sha256(p)
                except OSError:
                    size, digest = -1, ""
                if digest:
                    key = (size, digest)
                    first = seen_content.get(key)
                    if first is not None:
                        skipped_duplicate += 1
                        continue
                    seen_content[key] = p
            # 标签按 stem 匹配；划分过的数据标签键可能是 "train/stem"，
            # 所以再按图片所在的子目录名试一次。
            item = None
            if store is not None:
                item = store.images.get(p.stem)
                if item is None and ref_dir is not None:
                    try:
                        sub = p.parent.relative_to(ref_dir).as_posix()
                    except ValueError:
                        sub = ""
                    if sub and sub != ".":
                        item = store.images.get(f"{sub.split('/')[0]}/{p.stem}")
            if store is not None:
                # 「完全没标注过」和「标注过但没框」是两回事：前者不该进数据集。
                # 但如果整个标签集就是空的（这数据集还没标），那就当未标注图片收进来，
                # 让「抽样另存一份数据集」这种流程能跑通——只是要报警。
                if item is None and not params.include_unlabeled and not labels_empty:
                    skipped_unlabeled += 1
                    continue
                if item is not None and not item.detections and not params.include_empty:
                    skipped_empty += 1
                    continue
            prev = src_stems.get(p.stem)
            if prev is not None and prev.suffix.lower() != p.suffix.lower():
                # 只有扩展名不同才是真歧义（a.jpg 与 a.png）；
                # 划分后同一张图在根目录和 split 子目录各有一份，扩展名相同，不算问题
                warnings.append(f"存在同名不同扩展名的图片（stem={p.stem}），标签可能歧义：{p.name}")
            final = unique_name(p.name, used)
            target = images_dir / final
            if params.copy:
                mode, reason = _place(p, target, params.link_mode)
                modes[mode] += 1
                if reason and fallback_reason is None:
                    fallback_reason = reason
                copied.append(target)
            if item is not None:
                pairs.append((item, Path(final).stem))
            src_stems.setdefault(p.stem, p)
            if target.exists():
                try:
                    copied_bytes += target.stat().st_size
                except OSError:
                    pass

        if not src_stems:
            raise InvalidInputError(
                "没有任何图片被导入："
                f"{skipped_unlabeled} 张没有标签文件、{skipped_empty} 张是空标注。"
                "如需连未标注的图片一起打包，把 include_unlabeled 设为 true。"
            )

        if params.copy and modes["copy"] and params.link_mode != "copy" and fallback_reason:
            warnings.append(
                f"{params.link_mode} 不可用，{modes['copy']} 张图片已回退为 copy：{fallback_reason}"
            )
        if skipped_duplicate:
            warnings.append(
                f"已跳过 {skipped_duplicate} 张重复图片（内容与已导入的完全相同），"
                "避免数据集里出现同一张图的两份副本"
            )
        if not params.copy:
            warnings.append("copy=false：图片未落入数据集目录，dataset.split 需要 copy=true 的数据集")

        # -- 写标签（若 params.class_names 重排了类别顺序，按类名重映射 class_id） -----
        out_store = LabelStore(class_map=class_map, format="yolo")
        src_cm = store.class_map if store is not None else None
        need_remap = (
            src_cm is not None
            and bool(src_cm.names)
            and bool(class_map.names)
            and list(src_cm.names) != list(class_map.names)
        )
        matched = 0
        for item, final_stem in pairs:
            dets = item.detections
            if need_remap and src_cm is not None:
                remapped = []
                for d in dets:
                    cname = d.class_name or src_cm.name_of(d.class_id)
                    new_cid = class_map.id_of(cname, create=True)
                    remapped.append(
                        type(d)(new_cid, d.xywh, d.score, cname, dict(d.attrs))
                    )
                dets = remapped
            out_store.add(final_stem, dets, item.width, item.height,
                          file_name=item.file_name)
            matched += 1
        boxes = out_store.total_boxes()
        save_yolo(out_store, labels_dir, write_classes=False)
        # 标签目录自带一份类别表，单独拷走 labels/ 也能用。
        # 一张标签都没有时（还没标的图），类别表仍然要落盘——否则下游 VLM 标注
        # 拿不到零样本类别，会直接拒绝执行。
        if not class_map.names:
            guess = _guess_classes_file(
                labels_src,
                labels_src.parent if labels_src else None,   # 数据集根目录的 classes.txt
                ref_dir,
                ref_dir.parent if ref_dir else None,
            )
            if guess is not None:
                names = _read_class_names(guess)
                if names:
                    class_map = ClassMap(names)
                    out_store.class_map = class_map
                    warnings.append(f"数据集没有任何标签，类别表沿用 {guess.name}：{', '.join(names)}")
        if class_map.names:
            write_classes_txt(labels_dir, class_map.names)
            write_classes_txt(ds_dir, class_map.names)
        if params.copy:
            data_path = ""          # 交给 write_data_yaml 填绝对路径
            train = val = "images"
        else:
            assert ref_dir is not None  # 上面已校验 copy=false 必须有可引用目录
            data_path = str(ref_dir)
            train = val = str(ref_dir)
        write_data_yaml(ds_dir, class_map.names, train=train, val=val, path=data_path)

        if store is not None and not labels_empty and matched < len(src_stems):
            warnings.append(
                f"{len(src_stems) - matched} 张图片没有对应标签（按图片名 stem 配对）"
            )

        # -- sha256 汇总 ------------------------------------------------------
        digest = hashlib.sha256()
        hashed = 0
        for p in sorted(copied):
            ctx.check_cancel()
            try:
                digest.update(p.name.encode("utf-8"))
                digest.update(image_sha256(p).encode("utf-8"))
                hashed += 1
            except OSError:
                continue

        meta = {
            "name": ds_dir.name,
            "created_at": utcnow(),
            "source": {
                "images": str(images_src) if images_src is not None else None,
                "inline_images": None if images_src is not None else len(files),
                "labels": str(labels_src) if labels_src else None,
            },
            "params": params.model_dump(),
            "layout": {
                "images": "images/",
                "labels": "labels/",
                "classes": "classes.txt",
                "data": "data.yaml",
                "split": "由 dataset.split 生成 images/{train,val,test} 并重写 data.yaml",
            },
            "stats": {
                "images": len(src_stems),
                "labels": matched,
                "boxes": boxes,
                "classes": len(class_map),
                "bytes": copied_bytes,
                "skipped_empty": skipped_empty, "skipped_unlabeled": skipped_unlabeled,
                "skipped_duplicate": skipped_duplicate,
            },
            "link_modes": modes,
            "sha256": {"images": digest.hexdigest() if hashed else "", "files": hashed},
            "warnings": warnings,
        }
        (ds_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        art = ctx.save_artifact(
            ds_dir,
            kind="dataset",
            meta={"name": ds_dir.name, "images": len(src_stems), "labels": matched,
                  "boxes": boxes, "classes": len(class_map)},
            name=ds_dir.name,
        )
        ctx.info(f"数据集 {ds_dir.name} 就绪：{len(src_stems)} 图 / {matched} 标签 / {boxes} 框")
        ctx.progress(total, total, "导入完成")

        summary = {
            "name": ds_dir.name,
            "dir": str(ds_dir),
            "images": len(src_stems),
            "labels": matched,
            "boxes": boxes,
            "classes": class_map.names,
            "bytes": copied_bytes,
            "skipped_empty": skipped_empty, "skipped_unlabeled": skipped_unlabeled,
            "skipped_duplicate": skipped_duplicate,
            "link_modes": modes,
            "sha256": meta["sha256"],
            "warnings": warnings,
        }
        return SkillResult(
            outputs={"dataset": art, "summary": summary},
            metrics={"images": float(len(src_stems)), "labels": float(matched),
                     "boxes": float(boxes), "classes": float(len(class_map))},
            message=f"数据集 {ds_dir.name}：{len(src_stems)} 图 / {boxes} 框",
            warnings=warnings,
        )


SKILLS = [DatasetIngest]
