"""viz.* skill 单测：正常路径 + 空输入/坏文件/缺标签等边界。"""

from __future__ import annotations

import json

import pytest
from PIL import Image

from visionagent.kernel.errors import InvalidInputError
from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct
from visionagent.shared.labels import ClassMap, Detection, LabelStore, save_yolo

VIZ_IDS = [
    "viz.overlay",
    "viz.contact_sheet",
    "viz.compare",
    "viz.histogram",
    "viz.report",
]


@pytest.fixture()
def reg() -> SkillRegistry:
    return SkillRegistry(packages=["visionagent.skills.viz", "visionagent.skills.log"])


# --------------------------------------------------------------------------- #
# 数据构造
# --------------------------------------------------------------------------- #
def _det(cls_id: int, cx=0.5, cy=0.5, w=0.2, h=0.2, score=0.9) -> Detection:
    return Detection(cls_id, (cx, cy, w, h), score)


def _images(root, stems=("img00", "img01", "img02", "img03"), size=(240, 180)):
    root.mkdir(parents=True, exist_ok=True)
    for i, stem in enumerate(stems):
        color = ((40 + i * 50) % 255, (90 + i * 35) % 255, (160 + i * 20) % 255)
        Image.new("RGB", size, color).save(root / f"{stem}.jpg")
    return root


def _labels(root, spec: dict[str, list[Detection]], names=("cat", "dog")):
    store = LabelStore(class_map=ClassMap(list(names)))
    for stem, dets in spec.items():
        store.add(stem, dets)
    return save_yolo(store, root)


def _run(skill_id, inputs, params, tmp_path, reg, cfg, **kw):
    return run_skill_direct(
        skill_id,
        inputs=inputs,
        params=params,
        workdir=tmp_path,
        registry=reg,
        config=cfg,
        **kw,
    )


def _openable(path) -> bool:
    with Image.open(path) as im:
        im.load()
        return im.width > 0 and im.height > 0


# --------------------------------------------------------------------------- #
# 契约
# --------------------------------------------------------------------------- #
def test_viz_skills_registered(reg):
    for sid in VIZ_IDS:
        assert sid in reg.ids()
        manifest = reg.get(sid).manifest()
        assert manifest.category == "viz"
        assert manifest.params_schema.get("type") == "object"
    # 能直接吃 dataset.scan 输出的图片记录列表
    for sid in ("viz.overlay", "viz.contact_sheet", "viz.compare"):
        assert reg.get(sid).manifest().inputs["images"].type == "image_set"
    assert reg.validate() == []


# --------------------------------------------------------------------------- #
# viz.overlay
# --------------------------------------------------------------------------- #
def test_overlay_renders_all_images(tmp_path, reg, home):
    img_dir = _images(tmp_path / "images", ["img00", "img01", "img02"])
    lab_dir = _labels(tmp_path / "labels", {
        "img00": [_det(0, 0.5, 0.5, 0.2, 0.3), _det(1, 0.2, 0.2, 0.15, 0.2)],
        "img01": [_det(0, 0.7, 0.6, 0.2, 0.2)],
    })
    res = _run("viz.overlay", {"images": str(img_dir), "labels": str(lab_dir)},
               {"max_images": 10}, tmp_path, reg, home)
    art = res.outputs["images"]
    assert art.kind == "image_dir"
    files = sorted(art.abs_path().glob("*.jpg"))
    assert [f.stem for f in files] == ["img00", "img01", "img02"]
    assert all(_openable(f) for f in files)

    summary = res.outputs["summary"]
    assert summary["rendered"] == 3
    assert summary["failed"] == 0
    assert summary["boxes"] == 3
    assert summary["images_missing_labels"] == 1
    assert (art.abs_path().parent / "summary.json").is_file()


def test_overlay_only_with_boxes_sorted_and_thickness(tmp_path, reg, home):
    img_dir = _images(tmp_path / "images", ["img00", "img01", "img02"])
    lab_dir = _labels(tmp_path / "labels", {
        "img00": [_det(0)],
        "img01": [_det(0, 0.3, 0.3), _det(1, 0.7, 0.7)],
    })
    res = _run(
        "viz.overlay",
        {"images": str(img_dir), "labels": str(lab_dir)},
        {"only_with_boxes": True, "sort_by": "boxes_desc", "thickness": 3},
        tmp_path, reg, home,
    )
    summary = res.outputs["summary"]
    assert summary["rendered"] == 2
    assert summary["boxes"] == 3
    assert summary["images_missing_labels"] == 0
    assert len(list(res.outputs["images"].abs_path().glob("*.jpg"))) == 2


def test_overlay_broken_image_and_empty_labels(tmp_path, reg, home):
    img_dir = _images(tmp_path / "images", ["img00", "img01"])
    (img_dir / "broken.jpg").write_bytes(b"this is not an image")
    empty_labels = tmp_path / "empty_labels"
    empty_labels.mkdir()
    res = _run("viz.overlay", {"images": str(img_dir), "labels": str(empty_labels)},
               {"sort_by": "name"}, tmp_path, reg, home)
    summary = res.outputs["summary"]
    assert summary["rendered"] == 2
    assert summary["failed"] == 1
    assert summary["boxes"] == 0
    assert summary["images_missing_labels"] == 3  # 含坏图：同样没有标签文件
    files = list(res.outputs["images"].abs_path().glob("*.jpg"))
    assert len(files) == 2  # 坏图不留下半成品
    assert all(_openable(f) for f in files)
    assert res.warnings and "broken.jpg" in res.warnings[0]


def test_overlay_missing_labels_path_raises(tmp_path, reg, home):
    img_dir = _images(tmp_path / "images", ["img00"])
    with pytest.raises(InvalidInputError):
        _run("viz.overlay", {"images": str(img_dir), "labels": str(tmp_path / "nope")},
             {}, tmp_path, reg, home)


def test_overlay_accepts_image_record_list(tmp_path, reg, home):
    """dataset.scan 输出的是图片记录列表，而不是目录。"""
    img_dir = _images(tmp_path / "images", ["img00", "img01", "img02"])
    lab_dir = _labels(tmp_path / "labels", {
        "img00": [_det(0)],
        "img01": [_det(1)],
        "img02": [],
    })
    records = [{"path": str(p), "stem": p.stem, "sha256": f"fake{i}"}
               for i, p in enumerate(sorted(img_dir.glob("*.jpg")))]
    res = _run("viz.overlay", {"images": records, "labels": str(lab_dir)},
               {"max_images": 10}, tmp_path, reg, home)
    summary = res.outputs["summary"]
    assert summary["rendered"] == 3
    assert summary["boxes"] == 2
    assert summary["images_missing_labels"] == 0
    assert len(list(res.outputs["images"].abs_path().glob("*.jpg"))) == 3


# --------------------------------------------------------------------------- #
# viz.contact_sheet
# --------------------------------------------------------------------------- #
def test_contact_sheet_grid_and_index(tmp_path, reg, home):
    img_dir = _images(tmp_path / "images", ["img00", "img01", "img02", "img03"])
    lab_dir = _labels(tmp_path / "labels", {
        "img00": [_det(0), _det(1, 0.8, 0.8)],
        "img01": [_det(0, 0.3, 0.3)],
        "img02": [],
    })
    res = _run(
        "viz.contact_sheet",
        {"images": str(img_dir), "labels": str(lab_dir)},
        {"cols": 2, "cell": 160, "limit": 4, "title": "标注总览"},
        tmp_path, reg, home,
    )
    sheet = res.outputs["sheet"]
    assert sheet.kind == "image"
    assert _openable(sheet.abs_path())

    index = res.outputs["index"]
    assert index["cols"] == 2
    assert index["rows"] == 2
    assert index["count"] == 4
    assert [c["image"] for c in index["cells"]][0] == "img00.jpg"  # 有框优先
    assert index["cells"][0]["boxes"] == 2
    assert {c["row"] for c in index["cells"]} == {0, 1}
    assert res.outputs["summary"]["with_boxes"] == 2


def test_contact_sheet_single_image_without_labels(tmp_path, reg, home):
    img_dir = _images(tmp_path / "images", ["only"])
    res = _run("viz.contact_sheet", {"images": str(img_dir)},
               {"cols": 4, "cell": 120}, tmp_path, reg, home)
    summary = res.outputs["summary"]
    assert summary["images"] == 1
    assert summary["with_boxes"] == 0
    assert summary["labels_provided"] is False
    assert _openable(res.outputs["sheet"].abs_path())
    assert len(res.outputs["index"]["cells"]) == 1


def test_contact_sheet_empty_dir_still_produces_image(tmp_path, reg, home):
    empty = tmp_path / "empty_images"
    empty.mkdir()
    res = _run("viz.contact_sheet", {"images": str(empty)}, {"cell": 120, "title": "空目录"},
               tmp_path, reg, home)
    assert _openable(res.outputs["sheet"].abs_path())
    assert res.outputs["index"]["cells"] == []
    assert res.outputs["summary"]["images"] == 0


def test_contact_sheet_accepts_scan_like_dict(tmp_path, reg, home):
    """兼容 dataset.scan 的 {"images": [...]} 结构，且单图/列表都能用。"""
    img_dir = _images(tmp_path / "images", ["img00", "img01"])
    payload = {
        "images": [{"path": str(p), "sha256": f"fake{i}"}
                   for i, p in enumerate(sorted(img_dir.glob("*.jpg")))],
        "deduped": 2,
    }
    res = _run("viz.contact_sheet", {"images": payload}, {"cols": 2, "cell": 120},
               tmp_path, reg, home)
    assert res.outputs["summary"]["images"] == 2
    assert _openable(res.outputs["sheet"].abs_path())
    assert len(res.outputs["index"]["cells"]) == 2


# --------------------------------------------------------------------------- #
# viz.compare
# --------------------------------------------------------------------------- #
def _compare_labels(tmp_path):
    lab_a = _labels(tmp_path / "labels_a", {
        "img00": [_det(0, 0.5, 0.5, 0.2, 0.2), _det(0, 0.2, 0.2, 0.1, 0.1)],
        "img01": [_det(1, 0.6, 0.6, 0.2, 0.2)],
    }, names=("cat", "dog"))
    lab_b = _labels(tmp_path / "labels_b", {
        "img00": [_det(0, 0.5, 0.5, 0.2, 0.2), _det(0, 0.85, 0.15, 0.1, 0.1)],
        "img01": [_det(1, 0.6, 0.6, 0.2, 0.2)],
    }, names=("cat", "dog"))
    return lab_a, lab_b


def test_compare_matches_and_reports_diff(tmp_path, reg, home):
    img_dir = _images(tmp_path / "images", ["img00", "img01", "img02"])
    lab_a, lab_b = _compare_labels(tmp_path)
    res = _run(
        "viz.compare",
        {"images": str(img_dir), "labels_a": str(lab_a), "labels_b": str(lab_b)},
        {"iou_threshold": 0.5, "max_images": 10},
        tmp_path, reg, home,
    )
    stats = res.outputs["stats"]
    assert stats["a"] == 3
    assert stats["b"] == 3
    assert stats["matched"] == 2
    assert stats["only_a"] == 1
    assert stats["only_b"] == 1
    assert stats["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert stats["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert stats["mean_iou"] == pytest.approx(1.0, abs=1e-4)

    table = res.outputs["diff_table"]
    assert isinstance(table, list) and len(table) == 3
    row = next(r for r in table if r["image"] == "img00.jpg")
    assert row == {"image": "img00.jpg", "only_a": 1, "only_b": 1, "matched": 1}

    files = sorted(res.outputs["images"].abs_path().glob("*.jpg"))
    assert [f.stem for f in files] == ["img00"]  # only_diff 只留差异图
    assert _openable(files[0])
    # 双色对比图应该是彩色的（不是纯灰度）
    with Image.open(files[0]) as im:
        rgb = im.convert("RGB")
        colors = rgb.getcolors(maxcolors=200000)
        assert colors is None or len(colors) > 10
        # 顶部有半透明 banner（深色条）
        assert sum(rgb.getpixel((4, 4))) < 220


def test_compare_keeps_all_images_when_only_diff_false(tmp_path, reg, home):
    img_dir = _images(tmp_path / "images", ["img00", "img01", "img02"])
    lab_a, lab_b = _compare_labels(tmp_path)
    records = [{"path": str(p)} for p in sorted(img_dir.glob("*.jpg"))]  # image_set 列表形态
    res = _run(
        "viz.compare",
        {"images": records, "labels_a": str(lab_a), "labels_b": str(lab_b)},
        {"only_diff": False, "max_side": 400},
        tmp_path, reg, home,
    )
    files = sorted(res.outputs["images"].abs_path().glob("*.jpg"))
    assert [f.stem for f in files] == ["img00", "img01", "img02"]
    assert res.outputs["stats"]["images_rendered"] == 3


def test_compare_missing_labels_b_raises(tmp_path, reg, home):
    img_dir = _images(tmp_path / "images", ["img00"])
    lab_a, _ = _compare_labels(tmp_path)
    with pytest.raises(InvalidInputError):
        _run("viz.compare",
             {"images": str(img_dir), "labels_a": str(lab_a), "labels_b": str(tmp_path / "ghost")},
             {}, tmp_path, reg, home)


# --------------------------------------------------------------------------- #
# viz.histogram
# --------------------------------------------------------------------------- #
def test_histogram_chart_and_stats(tmp_path, reg, home):
    lab_dir = _labels(tmp_path / "labels", {
        "img00": [_det(0), _det(0), _det(1)],
        "img01": [_det(0), _det(2)],
    }, names=("cat", "dog", "bird"))
    res = _run("viz.histogram", {"labels": str(lab_dir)},
               {"width": 640, "height": 360, "top_k": 3, "title": "类别分布"},
               tmp_path, reg, home)
    chart = res.outputs["chart"]
    assert chart.kind == "image"
    with Image.open(chart.abs_path()) as im:
        im.load()
        assert im.size == (640, 360)
        assert im.format == "PNG"

    stats = res.outputs["stats"]
    assert stats["total_boxes"] == 5
    assert stats["class_counts"] == {"cat": 3, "dog": 1, "bird": 1}
    assert sum(stats["class_ratios"].values()) == pytest.approx(1.0, abs=1e-6)
    assert stats["chart_items"][0]["name"] == "cat"


def test_histogram_empty_labels_still_renders(tmp_path, reg, home):
    empty = tmp_path / "empty_labels"
    empty.mkdir()
    res = _run("viz.histogram", {"labels": str(empty)},
               {"width": 480, "height": 300, "normalize": True, "top_k": 2},
               tmp_path, reg, home)
    assert _openable(res.outputs["chart"].abs_path())
    stats = res.outputs["stats"]
    assert stats["total_boxes"] == 0
    assert stats["class_counts"] == {}
    assert stats["class_ratios"] == {}


# --------------------------------------------------------------------------- #
# viz.report
# --------------------------------------------------------------------------- #
def test_report_html_embeds_images_and_escapes(tmp_path, reg, home):
    img_dir = _images(tmp_path / "images", ["img00", "img01"], size=(120, 90))
    lab_dir = _labels(tmp_path / "labels", {
        "img00": [_det(0), _det(1)],
        "img01": [_det(0)],
    })
    issues = [{
        "level": "error",
        "image": "img00.jpg",
        "code": "zero_area",
        "message": "<script>alert('x')</script>",
    }]
    stats = {"images": 2, "boxes": 3, "class_counts": {"cat": 2, "dog": 1}, "custom_metric": 0.75}
    res = _run(
        "viz.report",
        {"images": str(img_dir), "labels": str(lab_dir), "stats": stats, "issues": issues},
        {"title": "标注体检报告", "max_gallery": 2},
        tmp_path, reg, home,
    )
    art = res.outputs["html"]
    assert art.kind == "report"
    assert art.abs_path().is_file()
    text = art.abs_path().read_text(encoding="utf-8")

    assert "<!DOCTYPE html>" in text
    for needle in ("标注体检报告", "类别分布", "问题清单", "图片画廊", "运行信息", "run_id"):
        assert needle in text
    assert "data:image/jpeg;base64," in text
    assert res.outputs["summary"]["embedded"] == 2
    # 用户数据必须转义，且不能出现外部链接
    assert "<script>alert('x')</script>" not in text
    assert "&lt;script&gt;" in text
    assert "http://" not in text and "https://" not in text
    assert "custom_metric" in text


def test_report_without_inputs_still_works(tmp_path, reg, home):
    res = _run("viz.report", {}, {}, tmp_path, reg, home)
    text = res.outputs["html"].abs_path().read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in text
    assert "未提供" in text
    summary = res.outputs["summary"]
    assert summary["gallery"] == 0
    assert summary["boxes"] == 0
    assert summary["embedded"] == 0


def test_report_without_embedding_shows_filenames(tmp_path, reg, home):
    img_dir = _images(tmp_path / "images", ["img00", "img01"], size=(120, 90))
    res = _run("viz.report", {"images": str(img_dir)},
               {"embed_images": False, "max_gallery": 1, "include_stats": False},
               tmp_path, reg, home)
    text = res.outputs["html"].abs_path().read_text(encoding="utf-8")
    assert "img00.jpg" in text
    assert "data:image/" not in text
    assert "统计概览" not in text
    assert res.outputs["summary"]["embedded"] == 0
    json.dumps(res.outputs["summary"], ensure_ascii=False)  # 摘要必须可序列化
