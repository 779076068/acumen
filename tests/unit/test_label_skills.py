"""label.* skill 单测：正常路径 + 错误路径，全部用 tmp_path + PIL 造图/造标签。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from visionagent.kernel.errors import InvalidInputError
from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct
from visionagent.shared.labels import ClassMap, Detection, LabelStore, save_yolo

LABEL_PKGS = ["visionagent.skills.label"]


@pytest.fixture()
def reg():
    return SkillRegistry(packages=LABEL_PKGS)


def make_image(path: Path, size: tuple[int, int] = (64, 48), color=(120, 60, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def make_yolo_labels(root: Path, entries: dict[str, list[tuple[int, tuple]]],
                     names: tuple[str, ...] = ("cat", "dog")) -> Path:
    store = LabelStore(class_map=ClassMap(list(names)))
    for stem, dets in entries.items():
        store.add(stem, [Detection(cid, box) for cid, box in dets], width=64, height=48)
    return save_yolo(store, root / "src_labels")


def run(reg: SkillRegistry, skill_id: str, inputs: dict, params: dict, workdir: Path):
    return run_skill_direct(skill_id, inputs=inputs, params=params, workdir=workdir, registry=reg)


# --------------------------------------------------------------------------- #
# label.convert
# --------------------------------------------------------------------------- #
def test_convert_yolo_to_coco_with_image_sizes(tmp_path, reg):
    labels = make_yolo_labels(tmp_path, {"a": [(0, (0.5, 0.5, 0.2, 0.2))],
                                         "b": [(1, (0.25, 0.25, 0.1, 0.1))]})
    images = tmp_path / "imgs"
    make_image(images / "a.png", (64, 48), (255, 0, 0))
    make_image(images / "b.png", (80, 60), (0, 255, 0))

    res = run(reg, "label.convert", {"labels": str(labels)},
              {"from_format": "yolo", "to_format": "coco", "image_sizes_from": str(images)}, tmp_path)
    out = Path(res.outputs["labels"].abs_path())
    doc = json.loads((out / "annotations.json").read_text(encoding="utf-8"))
    assert len(doc["annotations"]) == 2
    assert [c["name"] for c in doc["categories"]] == ["cat", "dog"]
    assert {Path(i["file_name"]).stem for i in doc["images"]} == {"a", "b"}

    summary = res.outputs["summary"]
    assert summary["boxes_before"] == 2
    assert summary["boxes_written"] == 2
    assert summary["boxes_reloaded"] == 2
    assert summary["to_format"] == "coco"
    assert summary["classes_before"] == 2


def test_convert_yolo_to_csv_and_back(tmp_path, reg):
    labels = make_yolo_labels(tmp_path, {"a": [(0, (0.5, 0.5, 0.2, 0.2))],
                                         "b": [(1, (0.3, 0.3, 0.1, 0.1))]})
    res = run(reg, "label.convert", {"labels": str(labels)}, {"to_format": "csv"}, tmp_path)
    csv_file = Path(res.outputs["summary"]["output"])
    assert csv_file.name == "labels.csv"
    rows = list(csv.DictReader(csv_file.open(encoding="utf-8")))
    assert len(rows) == 2 and rows[0]["class_name"] in ("cat", "dog")

    back = run(reg, "label.convert", {"labels": str(csv_file)},
               {"from_format": "auto", "to_format": "yolo"}, tmp_path)
    out = Path(back.outputs["labels"].abs_path())
    assert (out / "classes.txt").is_file() and (out / "data.yaml").is_file()
    assert sum(len(p.read_text(encoding="utf-8").splitlines())
               for p in out.glob("*.txt") if p.name != "classes.txt") == 2


def test_convert_warns_on_unmapped_class_id(tmp_path, reg):
    bad = tmp_path / "bad_labels"
    bad.mkdir()
    (bad / "classes.txt").write_text("cat\ndog\n", encoding="utf-8")
    (bad / "img1.txt").write_text("3 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    res = run(reg, "label.convert", {"labels": str(bad)}, {"to_format": "yolo"}, tmp_path)
    assert res.outputs["summary"]["unmapped_ids"] == [3]
    assert any("无法映射" in w for w in res.warnings)


def test_convert_errors(tmp_path, reg):
    with pytest.raises(InvalidInputError):
        run(reg, "label.convert", {"labels": str(tmp_path / "nope")}, {}, tmp_path)

    empty = tmp_path / "empty_labels"
    empty.mkdir()
    with pytest.raises(InvalidInputError):
        run(reg, "label.convert", {"labels": str(empty)}, {"to_format": "coco"}, tmp_path)

    labels = make_yolo_labels(tmp_path, {"a": [(0, (0.5, 0.5, 0.2, 0.2))]})
    with pytest.raises(InvalidInputError):
        run(reg, "label.convert", {"labels": str(labels)}, {"to_format": "voc"}, tmp_path)
    with pytest.raises(InvalidInputError):
        run(reg, "label.convert", {"labels": str(labels)},
            {"to_format": "coco", "image_sizes_from": str(tmp_path / "no_imgs")}, tmp_path)


# --------------------------------------------------------------------------- #
# label.validate
# --------------------------------------------------------------------------- #
def test_validate_clean_labels(tmp_path, reg):
    labels = make_yolo_labels(tmp_path, {"a": [(0, (0.5, 0.5, 0.2, 0.2))],
                                         "b": [(1, (0.3, 0.3, 0.1, 0.1))]})
    res = run(reg, "label.validate", {"labels": str(labels)}, {"strict": True}, tmp_path)
    assert res.outputs["valid"] is True
    assert res.outputs["summary"]["errors"] == 0
    assert res.outputs["summary"]["images"] == 2
    assert res.outputs["summary"]["boxes"] == 2
    assert isinstance(res.outputs["issues"], list)


def test_validate_strict_raises_on_error(tmp_path, reg):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "classes.txt").write_text("cat\n", encoding="utf-8")
    (bad / "img1.txt").write_text("0 0.5 0.5 0 0\n", encoding="utf-8")

    res = run(reg, "label.validate", {"labels": str(bad)}, {"strict": False}, tmp_path)
    assert res.outputs["valid"] is False
    assert res.outputs["summary"]["errors"] >= 1
    assert res.outputs["summary"]["by_code"]["zero_area"] >= 1

    with pytest.raises(InvalidInputError) as exc:
        run(reg, "label.validate", {"labels": str(bad)}, {"strict": True}, tmp_path)
    assert "zero_area" in str(exc.value)


def test_validate_auto_fix_repairs_and_saves(tmp_path, reg):
    bad = tmp_path / "fixme"
    bad.mkdir()
    (bad / "classes.txt").write_text("cat\n", encoding="utf-8")
    (bad / "img1.txt").write_text("0 0.5 0.5 0 0\n0 1.2 0.5 0.1 0.1\n", encoding="utf-8")

    res = run(reg, "label.validate", {"labels": str(bad)}, {"auto_fix": True}, tmp_path)
    fix = res.outputs["summary"]["auto_fix"]
    assert fix["boxes_dropped"] == 1
    assert fix["boxes_clipped"] == 1
    fixed_dir = Path(fix["out_dir"])
    assert fixed_dir.is_dir()
    assert len((fixed_dir / "img1.txt").read_text(encoding="utf-8").splitlines()) == 1
    assert any(Path(a.abs_path()) == fixed_dir for a in res.artifacts)


def test_validate_with_images_port(tmp_path, reg):
    labels = make_yolo_labels(tmp_path, {"a": [(0, (0.5, 0.5, 0.2, 0.2))]})
    images = tmp_path / "imgs"
    make_image(images / "a.png")
    res = run(reg, "label.validate", {"labels": str(labels), "images": str(images)}, {}, tmp_path)
    assert res.outputs["summary"]["images"] == 1
    assert res.outputs["valid"] is True

    with pytest.raises(InvalidInputError):
        run(reg, "label.validate", {"labels": str(labels), "images": str(tmp_path / "no")}, {}, tmp_path)


def test_validate_errors(tmp_path, reg):
    with pytest.raises(InvalidInputError):
        run(reg, "label.validate", {"labels": str(tmp_path / "missing")}, {}, tmp_path)
    with pytest.raises(InvalidInputError):
        run(reg, "label.validate", {"labels": str(tmp_path / "missing")},
            {"max_boxes_per_image": 0}, tmp_path)


# --------------------------------------------------------------------------- #
# label.merge
# --------------------------------------------------------------------------- #
@pytest.fixture()
def merge_sources(tmp_path):
    primary = make_yolo_labels(
        tmp_path / "p", {"img1": [(0, (0.5, 0.5, 0.2, 0.2))]}
    )
    secondary = make_yolo_labels(
        tmp_path / "s",
        {"img1": [(0, (0.5, 0.5, 0.2, 0.2)),            # 与 primary 同类同位置 → 重复
                  (1, (0.2, 0.2, 0.1, 0.1)),            # 新框
                  (1, (0.2, 0.2, 0.1, 0.1))],           # 与上一个完全重合
         "img2": [(0, (0.4, 0.4, 0.2, 0.2))]},          # 只在 secondary 里出现的图
    )
    return primary, secondary


def test_merge_union_dedupes_everything(tmp_path, reg, merge_sources):
    primary, secondary = merge_sources
    res = run(reg, "label.merge", {"primary": str(primary), "secondary": str(secondary)},
              {"strategy": "union", "dedupe_iou": 0.9}, tmp_path)
    summary = res.outputs["summary"]
    assert summary["boxes_primary"] == 1
    assert summary["boxes_secondary"] == 4
    assert summary["boxes_added"] == 2      # 一个 dog 框 + 只在 secondary 里出现的那张图的 cat
    assert summary["boxes_dropped"] == 2    # 重复的 cat + 重复的 dog
    assert summary["boxes_total"] == 3
    assert summary["images_merged"] == 2 and summary["images_added"] == 1
    assert summary["by_class"]["cat"]["merged"] == 2
    out = Path(res.outputs["labels"].abs_path())
    assert (out / "classes.txt").read_text(encoding="utf-8").split() == ["cat", "dog"]


def test_merge_primary_wins_keeps_secondary_duplicates(tmp_path, reg, merge_sources):
    primary, secondary = merge_sources
    res = run(reg, "label.merge", {"primary": str(primary), "secondary": str(secondary)},
              {"strategy": "primary_wins", "dedupe_iou": 0.9}, tmp_path)
    summary = res.outputs["summary"]
    assert summary["boxes_dropped"] == 1    # 只丢弃与 primary 重叠的那个 cat
    assert summary["boxes_added"] == 3      # 两个重合的 dog 都保留 + 新图的 cat
    assert summary["boxes_total"] == 4


def test_merge_secondary_wins_and_class_filter(tmp_path, reg, merge_sources):
    primary, secondary = merge_sources
    res = run(reg, "label.merge", {"primary": str(primary), "secondary": str(secondary)},
              {"strategy": "secondary_wins", "dedupe_iou": 0.9}, tmp_path)
    summary = res.outputs["summary"]
    assert summary["boxes_dropped"] == 1    # primary 的 cat 被 secondary 覆盖
    assert summary["boxes_total"] == 4

    only_dog = run(reg, "label.merge", {"primary": str(primary), "secondary": str(secondary)},
                   {"strategy": "union", "classes": ["dog"]}, tmp_path)
    assert only_dog.outputs["summary"]["boxes_total"] == 1
    assert only_dog.outputs["summary"]["classes"] == ["cat", "dog"]


def test_merge_tolerates_empty_side(tmp_path, reg):
    primary = make_yolo_labels(tmp_path / "p", {"img1": [(0, (0.5, 0.5, 0.2, 0.2))]})
    empty = tmp_path / "empty_labels"
    empty.mkdir()
    (empty / "classes.txt").write_text("cat\n", encoding="utf-8")

    res = run(reg, "label.merge", {"primary": str(primary), "secondary": str(empty)}, {}, tmp_path)
    assert res.outputs["summary"]["boxes_total"] == 1
    assert any("secondary 为空" in w for w in res.warnings)

    with pytest.raises(InvalidInputError):
        run(reg, "label.merge", {"primary": str(empty), "secondary": str(empty)}, {}, tmp_path)


def test_merge_errors(tmp_path, reg, merge_sources):
    primary, _ = merge_sources
    with pytest.raises(InvalidInputError):
        run(reg, "label.merge", {"primary": str(primary), "secondary": str(tmp_path / "no")},
            {}, tmp_path)
    with pytest.raises(InvalidInputError):
        run(reg, "label.merge", {"primary": str(primary)}, {}, tmp_path)


# --------------------------------------------------------------------------- #
# label.statistics
# --------------------------------------------------------------------------- #
def test_statistics_table_and_csv(tmp_path, reg):
    labels = make_yolo_labels(
        tmp_path,
        {"a": [(0, (0.5, 0.5, 0.2, 0.2)), (1, (0.3, 0.3, 0.1, 0.1))],
         "b": [(0, (0.4, 0.4, 0.2, 0.2))]},
    )
    res = run(reg, "label.statistics", {"labels": str(labels)}, {}, tmp_path)
    stats = res.outputs["stats"]
    assert stats["images"] == 2
    assert stats["boxes"] == 3
    assert stats["empty_images"] == 0
    assert stats["class_counts"] == {"cat": 2, "dog": 1}

    table = {row["class"]: row for row in res.outputs["table"]}
    assert table["cat"]["boxes"] == 2 and table["cat"]["images"] == 2
    assert table["cat"]["ratio"] == pytest.approx(2 / 3, abs=1e-4)
    assert table["dog"]["images"] == 1
    assert table["cat"]["avg_area"] == pytest.approx(0.04, abs=1e-6)

    csv_path = Path(res.outputs["class_csv"].abs_path())
    assert csv_path.is_file()
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert [r["class"] for r in rows] == ["cat", "dog"]
    assert rows[0]["boxes"] == "2"


def test_statistics_errors(tmp_path, reg):
    with pytest.raises(InvalidInputError):
        run(reg, "label.statistics", {"labels": str(tmp_path / "nope")}, {}, tmp_path)


# --------------------------------------------------------------------------- #
# label.io
# --------------------------------------------------------------------------- #
def test_io_detect_read_write(tmp_path, reg):
    labels = make_yolo_labels(tmp_path, {"a": [(0, (0.5, 0.5, 0.2, 0.2))],
                                         "b": [(1, (0.3, 0.3, 0.1, 0.1))]})

    detect = run(reg, "label.io", {"labels": str(labels)}, {"action": "detect"}, tmp_path)
    info = detect.outputs["info"]
    assert info["format"] == "yolo"
    assert info["files"] == 2
    assert info["has_classes_txt"] is True
    assert detect.outputs["labels"] is None

    read = run(reg, "label.io", {"labels": str(labels)}, {"action": "read"}, tmp_path)
    out = Path(read.outputs["labels"].abs_path())
    assert (out / "classes.txt").is_file() and (out / "data.yaml").is_file()
    assert read.outputs["info"]["boxes"] == 2

    write = run(
        reg, "label.io", {},
        {"action": "write", "format": "yolo",
         "payload": [{"image": "x1", "class_name": "cat", "xywh": [0.5, 0.5, 0.2, 0.2]}]},
        tmp_path,
    )
    written = Path(write.outputs["labels"].abs_path())
    assert (written / "x1.txt").is_file()
    assert write.outputs["info"]["boxes"] == 1


def test_io_errors(tmp_path, reg):
    with pytest.raises(InvalidInputError):
        run(reg, "label.io", {"labels": str(tmp_path / "nope")}, {"action": "detect"}, tmp_path)
    with pytest.raises(InvalidInputError):
        run(reg, "label.io", {}, {"action": "detect"}, tmp_path)
    with pytest.raises(InvalidInputError):
        run(reg, "label.io", {}, {"action": "write"}, tmp_path)
    with pytest.raises(InvalidInputError):
        run(reg, "label.io", {}, {"action": "write", "payload": "not-a-list"}, tmp_path)
