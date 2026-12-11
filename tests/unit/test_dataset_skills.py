"""dataset.* skill 单测：正常路径 + 错误路径 + scan→ingest→split→label.validate 串行。

全部使用 tmp_path + PIL 现场造图，不依赖网络/GPU/预置 fixture。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from PIL import Image

from visionagent.kernel.config import load_config
from visionagent.kernel.errors import InvalidInputError
from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct
from visionagent.shared.labels import ClassMap, Detection, LabelStore, save_yolo

DATASET_PKGS = ["visionagent.skills.dataset"]
BOTH_PKGS = ["visionagent.skills.dataset", "visionagent.skills.label"]


# --------------------------------------------------------------------------- #
# 辅助
# --------------------------------------------------------------------------- #
@pytest.fixture()
def reg():
    return SkillRegistry(packages=DATASET_PKGS)


@pytest.fixture()
def reg_both():
    return SkillRegistry(packages=BOTH_PKGS)


def make_image(path: Path, size: tuple[int, int] = (64, 48), color=(200, 30, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def make_yolo_labels(tmp_path: Path, entries: dict[str, list[tuple[int, tuple]]],
                     names: tuple[str, ...] = ("cat", "dog")) -> Path:
    """entries = {stem: [(class_id, (cx,cy,w,h)), ...]} → 一个标准 YOLO 标签目录。"""
    store = LabelStore(class_map=ClassMap(list(names)))
    for stem, dets in entries.items():
        store.add(stem, [Detection(cid, box) for cid, box in dets], width=64, height=48)
    return save_yolo(store, tmp_path / "src_labels")


def run(reg: SkillRegistry, skill_id: str, inputs: dict, params: dict, workdir: Path):
    return run_skill_direct(skill_id, inputs=inputs, params=params, workdir=workdir, registry=reg)


SHARED_RUN = "shared"


def run_in(tmp_path: Path, reg: SkillRegistry, skill_id: str, inputs: dict, params: dict,
           step_id: str | None = None):
    """同一 run 目录下串行执行多个 skill（run_skill_direct 支持 run_dir/run_id 链式）。"""
    return run_skill_direct(
        skill_id,
        inputs=inputs,
        params=params,
        workdir=tmp_path,
        registry=reg,
        run_dir=tmp_path / "runs" / SHARED_RUN,
        run_id=SHARED_RUN,
        step_id=step_id or skill_id.replace(".", "_"),
    )


def read_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def art_of(path: Path, kind: str = "dataset"):
    """按路径造一个 Artifact，验证 skill 对 Artifact 入参的兼容（等价上游步骤输出）。"""
    from visionagent.kernel.contracts import Artifact

    return Artifact(id="art-test", kind=kind, path=str(path), root="")


# --------------------------------------------------------------------------- #
# dataset.scan
# --------------------------------------------------------------------------- #
def _raw_tree(tmp_path: Path) -> Path:
    src = tmp_path / "raw"
    make_image(src / "a.png", (64, 48), (255, 0, 0))
    make_image(src / "b.png", (80, 60), (0, 255, 0))
    make_image(src / "nested" / "c.png", (40, 40), (0, 0, 255))
    shutil.copy2(src / "a.png", src / "dup_of_a.png")  # 内容完全相同 → 重复
    return src


def test_scan_dedupe_and_summary(tmp_path, reg):
    src = _raw_tree(tmp_path)
    res = run(reg, "dataset.scan", {"source": str(src)}, {"dedupe": True}, tmp_path)

    images = res.outputs["images"]
    assert sorted(i["name"] for i in images) == ["a.png", "b.png", "c.png"]
    assert all(i["sha256"] for i in images)
    assert all(i["width"] > 0 and i["height"] > 0 and i["size"] > 0 for i in images)
    assert all(i["duplicate_of"] is None for i in images)

    summary = res.outputs["summary"]
    assert summary["count"] == 3
    assert summary["total_bytes"] == sum(i["size"] for i in images)
    assert summary["width_hist"] == {"40": 1, "64": 1, "80": 1}
    assert summary["height_hist"] == {"40": 1, "48": 1, "60": 1}
    assert len(summary["duplicates"]) == 1
    assert summary["duplicates"][0]["duplicate_of"] == "a.png"
    assert res.metrics["duplicates"] == 1

    index = Path(res.outputs["index_file"].abs_path())
    assert index.is_file()
    doc = read_json(index)
    assert doc["summary"]["count"] == 3 and len(doc["images"]) == 3
    # 只读：源文件一个没少
    assert len(list(src.rglob("*.png"))) == 4


def test_scan_no_dedupe_marks_duplicates_and_respects_recursive(tmp_path, reg):
    src = _raw_tree(tmp_path)
    res = run(
        reg,
        "dataset.scan",
        {"source": str(src)},
        {"recursive": False, "dedupe": False, "compute_hash": True},
        tmp_path,
    )
    images = {i["name"]: i for i in res.outputs["images"]}
    assert "c.png" not in images  # 非递归
    assert "dup_of_a.png" in images
    assert images["dup_of_a.png"]["duplicate_of"] == "a.png"
    assert res.outputs["summary"]["duplicate_count"] == 1


def test_scan_min_size_and_exts(tmp_path, reg):
    src = tmp_path / "raw2"
    make_image(src / "small.png", (8, 8), (10, 10, 10))
    make_image(src / "big.png", (64, 48), (90, 90, 90))
    (src / "note.txt").write_text("not an image", encoding="utf-8")
    threshold = (src / "small.png").stat().st_size + 1
    res = run(
        reg, "dataset.scan", {"source": str(src)},
        {"min_size": threshold, "exts": ["png"]}, tmp_path,
    )
    assert [i["name"] for i in res.outputs["images"]] == ["big.png"]
    assert res.outputs["summary"]["skipped_small"] == 1


def test_scan_errors(tmp_path, reg):
    with pytest.raises(InvalidInputError):
        run(reg, "dataset.scan", {"source": str(tmp_path / "missing")}, {}, tmp_path)

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(InvalidInputError):
        run(reg, "dataset.scan", {"source": str(empty)}, {}, tmp_path)

    # 未知参数在校验阶段就被拒绝
    with pytest.raises(InvalidInputError):
        run(reg, "dataset.scan", {"source": str(empty)}, {"dedupe_files": True}, tmp_path)

    # 缺必需输入
    with pytest.raises(InvalidInputError):
        run(reg, "dataset.scan", {}, {}, tmp_path)


# --------------------------------------------------------------------------- #
# dataset.ingest
# --------------------------------------------------------------------------- #
def _ingest_fixture(tmp_path: Path):
    """中文/空格目录 + 子目录 + 3 图 2 框（一张空图）。"""
    src = tmp_path / "素材 图片"
    make_image(src / "a.png", (64, 48), (255, 0, 0))
    make_image(src / "sub dir" / "b.png", (80, 60), (0, 255, 0))
    make_image(src / "sub dir" / "c.png", (40, 40), (0, 0, 255))
    labels = make_yolo_labels(
        tmp_path,
        {"a": [(0, (0.5, 0.5, 0.2, 0.2))], "b": [(1, (0.3, 0.3, 0.1, 0.1))], "c": []},
    )
    return src, labels


def test_ingest_builds_dataset_layout(tmp_path, reg):
    src, labels = _ingest_fixture(tmp_path)
    res = run(
        reg,
        "dataset.ingest",
        {"images": str(src), "labels": str(labels)},
        {"name": "demo data"},
        tmp_path,
    )
    ds = Path(res.outputs["dataset"].abs_path())
    assert ds.is_dir()
    assert (ds / "images" / "a.png").is_file()
    assert (ds / "images" / "b.png").is_file()  # 子目录被扁平化
    assert sorted(p.name for p in (ds / "images").glob("*.png")) == ["a.png", "b.png", "c.png"]
    assert (ds / "labels" / "a.txt").is_file()
    assert (ds / "labels" / "c.txt").read_text(encoding="utf-8") == ""  # 空图也保留空 txt
    assert (ds / "classes.txt").read_text(encoding="utf-8").split() == ["cat", "dog"]

    data = yaml.safe_load((ds / "data.yaml").read_text(encoding="utf-8"))
    assert {"path", "train", "val", "nc", "names"} <= set(data)
    assert data["nc"] == 2 and data["names"] == ["cat", "dog"]

    meta = read_json(ds / "meta.json")
    assert meta["stats"]["images"] == 3
    assert meta["stats"]["boxes"] == 2
    assert meta["sha256"]["files"] == 3 and len(meta["sha256"]["images"]) == 64
    assert meta["source"]["images"] == str(src)

    summary = res.outputs["summary"]
    assert summary["images"] == 3 and summary["boxes"] == 2 and summary["labels"] == 3
    assert res.outputs["dataset"].kind == "dataset"


def test_ingest_without_labels_warns_and_survives(tmp_path, reg):
    src, _ = _ingest_fixture(tmp_path)
    res = run(reg, "dataset.ingest", {"images": str(src)}, {"name": "noleaf"}, tmp_path)
    ds = Path(res.outputs["dataset"].abs_path())
    assert (ds / "labels").is_dir()
    assert not list((ds / "labels").glob("*.txt"))
    assert any("未提供标签" in w for w in res.warnings)


def test_ingest_include_empty_false_and_versioning(tmp_path, reg):
    src, labels = _ingest_fixture(tmp_path)
    res = run(
        reg,
        "dataset.ingest",
        {"images": str(src), "labels": str(labels)},
        {"name": "subset", "include_empty": False},
        tmp_path,
    )
    ds = Path(res.outputs["dataset"].abs_path())
    assert sorted(p.stem for p in (ds / "images").glob("*.png")) == ["a", "b"]
    assert res.outputs["summary"]["skipped_empty"] == 1

    # 同一个 run + 同一个 step 里再跑一次：新版本目录，不覆盖旧版本
    first = run_in(tmp_path, reg, "dataset.ingest", {"images": str(src)}, {"name": "ver"},
                   step_id="ingest_ver")
    second = run_in(tmp_path, reg, "dataset.ingest", {"images": str(src)}, {"name": "ver"},
                    step_id="ingest_ver")
    assert Path(first.outputs["dataset"].abs_path()).name == "ver"
    assert Path(second.outputs["dataset"].abs_path()).name == "ver-v2"
    assert Path(first.outputs["dataset"].abs_path()).is_dir()


def test_ingest_hardlink(tmp_path, reg):
    src, labels = _ingest_fixture(tmp_path)
    res = run(
        reg,
        "dataset.ingest",
        {"images": str(src), "labels": str(labels)},
        {"name": "linked", "link_mode": "hardlink"},
        tmp_path,
    )
    ds = Path(res.outputs["dataset"].abs_path())
    assert (ds / "images" / "a.png").is_file()
    modes = res.outputs["summary"]["link_modes"]
    assert modes["hardlink"] + modes["copy"] == 3
    # 硬链接成功时应落在 hardlink 桶（失败则回退 copy 并带 warning，同样允许）
    if modes["copy"]:
        assert any("回退" in w for w in res.warnings)


def test_ingest_errors(tmp_path, reg):
    src, labels = _ingest_fixture(tmp_path)
    with pytest.raises(InvalidInputError):
        run(reg, "dataset.ingest", {"images": str(tmp_path / "nope")}, {}, tmp_path)
    with pytest.raises(InvalidInputError):
        run(reg, "dataset.ingest", {"images": str(src)}, {"name": "../escape"}, tmp_path)
    with pytest.raises(InvalidInputError):
        run(
            reg,
            "dataset.ingest",
            {"images": str(src), "labels": str(tmp_path / "no_labels")},
            {},
            tmp_path,
        )
    empty = tmp_path / "no_images"
    empty.mkdir()
    with pytest.raises(InvalidInputError):
        run(reg, "dataset.ingest", {"images": str(empty)}, {}, tmp_path)


# --------------------------------------------------------------------------- #
# dataset.split
# --------------------------------------------------------------------------- #
def _dataset_from_ingest(tmp_path: Path, reg: SkillRegistry, name: str = "split_me") -> Path:
    """在共享 run 目录里跑 ingest，得到可被 split 登记产物的数据集目录。"""
    src, labels = _ingest_fixture(tmp_path)
    res = run_in(
        tmp_path, reg, "dataset.ingest",
        {"images": str(src), "labels": str(labels)}, {"name": name}, step_id="ingest",
    )
    return Path(res.outputs["dataset"].abs_path())


def _make_dataset_dir(root: Path, specs: list[tuple[str, list[int], tuple[int, int]]]) -> Path:
    """直接造一个数据集目录：specs = [(stem, [class_id...], (w,h))]。"""
    ds = root / "manual_ds"
    (ds / "images").mkdir(parents=True, exist_ok=True)
    (ds / "labels").mkdir(parents=True, exist_ok=True)
    colors = [(i * 17 % 255, i * 31 % 255, i * 47 % 255) for i in range(len(specs))]
    lines_by_class: dict[int, list[str]] = {}
    for (stem, ids, size), color in zip(specs, colors):
        make_image(ds / "images" / f"{stem}.png", size, color)
        lines = []
        for k, cid in enumerate(ids):
            box = (0.2 + 0.1 * k, 0.2 + 0.1 * k, 0.1, 0.1)
            lines.append(f"{cid} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")
            lines_by_class.setdefault(cid, []).append(stem)
        (ds / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                   encoding="utf-8")
    max_id = max(lines_by_class) if lines_by_class else -1
    names = [f"c{i}" for i in range(max_id + 1)]
    (ds / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    (ds / "data.yaml").write_text(
        yaml.safe_dump({"path": ".", "train": "images", "val": "images", "nc": len(names), "names": names},
                       allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return ds


def test_split_creates_dirs_and_rewrites_yaml(tmp_path, reg):
    ds = _dataset_from_ingest(tmp_path, reg)
    res = run_in(tmp_path, reg, "dataset.split", {"dataset": art_of(ds)},
                 {"val_ratio": 0.34, "seed": 7, "copy_mode": "copy"}, step_id="split")

    assert (ds / "images" / "train").is_dir()
    assert (ds / "images" / "val").is_dir()
    assert (ds / "labels" / "train").is_dir()
    assert (ds / "labels" / "val").is_dir()

    data = yaml.safe_load((ds / "data.yaml").read_text(encoding="utf-8"))
    assert data["train"] == "images/train"
    assert data["val"] == "images/val"
    assert "test" not in data
    assert data["nc"] == 2

    split = res.outputs["split"]
    assert sum(split["counts"].values()) == 3
    assert split["counts"]["val"] == 1 and split["counts"]["train"] == 2
    assert split["seed"] == 7 and split["strategy"] == "random"
    assert len(split["assignments"]) == 3
    # copy 模式在根目录保留原图
    assert (ds / "images" / "a.png").is_file()
    assert (ds / "split.json").is_file()
    assert res.outputs["dataset"].kind == "dataset"


def test_split_move_mode_leaves_no_duplicates(tmp_path, reg):
    """默认 move 模式：图片只存在 split 子目录里，不占双份。"""
    ds = _dataset_from_ingest(tmp_path, reg, name="mv")
    run_in(tmp_path, reg, "dataset.split", {"dataset": art_of(ds)},
           {"val_ratio": 0.34, "seed": 7}, step_id="split")

    root_images = [p for p in (ds / "images").glob("*") if p.is_file()]
    assert root_images == [], f"move 模式不该在根目录留图：{root_images}"
    split_images = list((ds / "images" / "train").glob("*")) + \
        list((ds / "images" / "val").glob("*"))
    assert len(split_images) == 3


def test_split_is_repeatable_and_clears_old_split(tmp_path, reg):
    ds = _dataset_from_ingest(tmp_path, reg, name="rep")
    first = run_in(tmp_path, reg, "dataset.split", {"dataset": art_of(ds)},
                   {"val_ratio": 0.34, "seed": 3}, step_id="split1")
    second = run_in(tmp_path, reg, "dataset.split", {"dataset": art_of(ds)},
                    {"val_ratio": 0.34, "seed": 3}, step_id="split2")

    def assignments(split):
        # 用 URL 里的图片名比对：第二次划分时源图已经在 train/ 里，
        # path 会带前缀，但最终落进哪个 split 必须一致
        return sorted((a["name"], a["split"]) for a in split["assignments"])

    assert assignments(first.outputs["split"]) == assignments(second.outputs["split"])
    # 没有重复拷贝（旧 split 目录被清空重建）
    assert len(list((ds / "images" / "train").glob("*.png"))) == second.outputs["split"]["counts"]["train"]
    assert len(list((ds / "images" / "val").glob("*.png"))) == second.outputs["split"]["counts"]["val"]


def test_split_stratified_covers_every_class(tmp_path, reg):
    specs = [
        ("c1", [0], (64, 48)),
        ("c2", [0], (64, 48)),
        ("c3", [0], (64, 48)),
        ("c4", [0], (64, 48)),
        ("d1", [1], (64, 48)),          # 狗只作为主类别出现 1 次
        ("cd1", [0, 1], (64, 48)),      # 猫+狗
        ("e1", [], (64, 48)),
        ("e2", [], (64, 48)),
    ]
    ds = _make_dataset_dir(tmp_path / "runs" / SHARED_RUN / "data", specs)
    res = run_in(tmp_path, reg, "dataset.split", {"dataset": art_of(ds)},
                 {"strategy": "stratified", "val_ratio": 0.2, "seed": 11}, step_id="split")
    split = res.outputs["split"]
    assert split["strategy"] == "stratified"
    assert split["counts"]["train"] > 0

    val_classes: set[int] = set()
    for txt in (ds / "labels" / "val").glob("*.txt"):
        for line in txt.read_text(encoding="utf-8").splitlines():
            if line.split():
                val_classes.add(int(float(line.split()[0])))
    assert {0, 1} <= val_classes, f"val 未覆盖全部类别：{val_classes}"
    assert split["coverage_fixes"], "应记录为保证覆盖而额外移动的图片"
    # 空图分组仍然存在，且 train 里保留了空图
    assert split["counts"]["val"] + split["counts"]["train"] == len(specs)


def test_split_outside_run_dir_falls_back_to_path_output(tmp_path, reg):
    """用户自带数据集目录（不在运行目录内）：就地划分成功，产物登记降级为路径 + warning。"""
    ds = _make_dataset_dir(tmp_path / "external", [("a", [0], (64, 48)), ("b", [1], (64, 48)),
                                                   ("c", [0], (64, 48))])
    res = run_in(tmp_path, reg, "dataset.split", {"dataset": art_of(ds)}, {"val_ratio": 0.34},
                 step_id="split")
    assert isinstance(res.outputs["dataset"], str)
    assert Path(res.outputs["dataset"]) == ds
    assert (ds / "images" / "val").is_dir()
    assert any("运行目录" in w for w in res.warnings)
    # split.json 仍在步骤产物里留了一份
    step_out = tmp_path / "runs" / SHARED_RUN / "steps" / "split" / "out"
    assert (step_out / "split.json").is_file()


def test_split_errors(tmp_path, reg):
    with pytest.raises(InvalidInputError):
        run(reg, "dataset.split", {"dataset": str(tmp_path / "missing")}, {}, tmp_path)

    no_images = tmp_path / "ds_no_images"
    no_images.mkdir()
    with pytest.raises(InvalidInputError):
        run(reg, "dataset.split", {"dataset": str(no_images)}, {}, tmp_path)

    ds = _dataset_from_ingest(tmp_path, reg, name="ratio")
    with pytest.raises(InvalidInputError):
        run(reg, "dataset.split", {"dataset": str(ds)}, {"val_ratio": 0.7, "test_ratio": 0.5}, tmp_path)


# --------------------------------------------------------------------------- #
# dataset.stats
# --------------------------------------------------------------------------- #
def test_stats_from_dataset(tmp_path, reg):
    ds = _dataset_from_ingest(tmp_path, reg, name="stats_ds")
    res = run(reg, "dataset.stats", {"dataset": str(ds)}, {"top_k": 5}, tmp_path)
    stats = res.outputs["stats"]

    assert stats["count"] == 3
    assert stats["boxes"] == 2
    assert stats["empty_images"] == 1
    assert stats["empty_ratio"] == pytest.approx(1 / 3, abs=1e-3)
    assert stats["class_stats"]["distribution"] == {"cat": 1, "dog": 1}
    assert stats["class_stats"]["per_class_images"] == {"cat": 1, "dog": 1}
    assert stats["image_stats"]["width_hist"] == {"40": 1, "64": 1, "80": 1}
    assert stats["box_stats"]["total"] == 2
    assert stats["box_stats"]["tiny"] == 0

    table = {row["class"]: row for row in res.outputs["table"]}
    assert table["cat"]["boxes"] == 1 and table["cat"]["images"] == 1
    assert table["cat"]["ratio"] == pytest.approx(0.5, abs=1e-6)


def test_stats_from_images_and_labels(tmp_path, reg):
    src, labels = _ingest_fixture(tmp_path)
    res = run(
        reg,
        "dataset.stats",
        {"images": str(src), "labels": str(labels)},
        {},
        tmp_path,
    )
    stats = res.outputs["stats"]
    assert stats["count"] == 3 and stats["boxes"] == 2
    assert res.outputs["table"]


def test_stats_errors(tmp_path, reg):
    with pytest.raises(InvalidInputError):
        run(reg, "dataset.stats", {}, {}, tmp_path)
    with pytest.raises(InvalidInputError):
        run(reg, "dataset.stats", {"dataset": str(tmp_path / "nope")}, {}, tmp_path)


# --------------------------------------------------------------------------- #
# image_set 端口：scan 的记录列表可直接喂给 ingest / stats
# --------------------------------------------------------------------------- #
def test_image_set_from_scan_feeds_ingest_and_stats(tmp_path, reg):
    src = _raw_tree(tmp_path)  # 3 张唯一 + 1 张重复
    scan = run(reg, "dataset.scan", {"source": str(src)}, {"dedupe": True}, tmp_path)
    records = scan.outputs["images"]
    assert len(records) == 3 and isinstance(records[0], dict)

    ingest = run(reg, "dataset.ingest", {"images": records}, {"name": "dedup"}, tmp_path)
    assert ingest.outputs["summary"]["images"] == 3
    ds = Path(ingest.outputs["dataset"].abs_path())
    assert not (ds / "images" / "dup_of_a.png").exists()  # 重复图没被带进来

    # 清单 JSON 也能直接作为 image_set 输入
    ingest2 = run(reg, "dataset.ingest", {"images": scan.outputs["index_file"]},
                  {"name": "from_index"}, tmp_path)
    assert ingest2.outputs["summary"]["images"] == 3

    stats = run(reg, "dataset.stats", {"images": records}, {}, tmp_path)
    assert stats.outputs["stats"]["count"] == 3


# --------------------------------------------------------------------------- #
# 串行链路：scan → ingest → split → label.validate
# --------------------------------------------------------------------------- #
def test_pipeline_scan_ingest_split_validate(tmp_path, reg_both):
    """scan → ingest → split → label.validate（再加 dataset.stats），同一 run 目录串行。"""
    src, labels = _ingest_fixture(tmp_path)

    scan = run_in(tmp_path, reg_both, "dataset.scan", {"source": str(src)}, {"dedupe": True},
                  step_id="scan")
    assert scan.outputs["summary"]["count"] == 3
    images_from_scan = scan.outputs["images"]  # image_set：记录列表

    ingest = run_in(
        tmp_path, reg_both, "dataset.ingest",
        {"images": images_from_scan, "labels": str(labels)},
        {"name": "pipeline"}, step_id="ingest",
    )
    ds = Path(ingest.outputs["dataset"].abs_path())
    assert (ds / "meta.json").is_file()
    assert (ds / "data.yaml").is_file()

    split = run_in(
        tmp_path, reg_both, "dataset.split",
        {"dataset": ingest.outputs["dataset"]},
        {"val_ratio": 0.34, "strategy": "stratified", "seed": 5}, step_id="split",
    )
    assert split.outputs["split"]["counts"]["train"] >= 1
    assert split.outputs["dataset"].kind == "dataset"

    check = run_in(
        tmp_path, reg_both, "label.validate",
        {"labels": str(ds / "labels"), "images": str(ds / "images")},
        {"strict": True}, step_id="check",
    )
    assert check.outputs["valid"] is True
    assert check.outputs["summary"]["images"] == 3
    assert check.outputs["summary"]["errors"] == 0

    stats = run_in(tmp_path, reg_both, "dataset.stats",
                   {"dataset": split.outputs["dataset"]}, {}, step_id="stats")
    assert stats.outputs["stats"]["boxes"] == 2


# --------------------------------------------------------------------------- #
# 工作流示例可编译（可选文件缺失时跳过）
# --------------------------------------------------------------------------- #
def test_dataset_audit_workflow_compiles(tmp_path, reg_both):
    from visionagent.workflow.executor import WorkflowRunner
    from visionagent.workflow.spec import load_workflow

    path = Path(__file__).resolve().parents[2] / "config" / "workflows" / "dataset-audit.yaml"
    if not path.is_file():
        pytest.skip("dataset-audit.yaml 未提供")
    cfg = load_config(home=tmp_path)
    cfg.ensure_dirs()
    runner = WorkflowRunner(reg_both, cfg)
    spec, compiled = runner.prepare(load_workflow(path))
    assert compiled.order
    assert spec.name == "dataset-audit"


def test_dataset_audit_workflow_runs_end_to_end(tmp_path, reg_both):
    """真正跑一遍示例工作流（引擎 + 4 个 skill + 端口传递）。"""
    from visionagent.workflow.executor import WorkflowRunner
    from visionagent.workflow.spec import load_workflow

    path = Path(__file__).resolve().parents[2] / "config" / "workflows" / "dataset-audit.yaml"
    if not path.is_file():
        pytest.skip("dataset-audit.yaml 未提供")

    src, labels = _ingest_fixture(tmp_path)
    cfg = load_config(home=tmp_path / "home")
    cfg.ensure_dirs()
    runner = WorkflowRunner(reg_both, cfg)
    result = runner.run(
        load_workflow(path),
        inputs={"images": str(src), "labels": str(labels)},
        params={"val_ratio": 0.34},
    )
    assert result.status == "succeeded", result.error
    assert {s.id for s in result.steps} == {"scan", "ingest", "split", "check", "stats"}
    assert result.outputs["valid"] is True
    assert result.outputs["split"]["counts"]["train"] >= 1
    assert result.outputs["stats"]["boxes"] == 2
