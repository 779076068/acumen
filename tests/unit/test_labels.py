from __future__ import annotations

import json

import pytest

from visionagent.shared.labels import (
    ClassMap,
    Detection,
    LabelStore,
    detect_format,
    load_coco,
    load_labels,
    load_yolo,
    save_coco,
    save_labels,
    save_yolo,
    validate_store,
)


def _store() -> LabelStore:
    cm = ClassMap(["cat", "dog"])
    s = LabelStore(class_map=cm)
    s.add("img001", [Detection(0, (0.5, 0.5, 0.2, 0.4), 0.9, "cat"),
                     Detection(1, (0.2, 0.3, 0.1, 0.1), None, "dog")],
          width=640, height=480, file_name="img001.jpg")
    s.add("img002", [], width=800, height=600, file_name="img002.jpg")
    return s


def test_yolo_roundtrip(tmp_path):
    store = _store()
    out = save_yolo(store, tmp_path / "labels")
    assert (out / "classes.txt").read_text(encoding="utf-8").split() == ["cat", "dog"]
    assert (out / "data.yaml").exists()
    # 默认 5 列（训练可直接用），不回写 score
    raw = (out / "img001.txt").read_text(encoding="utf-8").strip().splitlines()
    assert all(len(ln.split()) == 5 for ln in raw), raw
    back = load_yolo(out)
    assert len(back) == 2
    assert back.class_map.names == ["cat", "dog"]
    boxes = back.images["img001"].detections
    assert len(boxes) == 2
    assert boxes[0].xywh == pytest.approx((0.5, 0.5, 0.2, 0.4), abs=1e-6)
    assert boxes[0].class_name == "cat"


def test_yolo_with_score_is_opt_in(tmp_path):
    """显式 include_score=True 才写第 6 列（这种目录不能直接训练）。"""
    store = _store()
    out = save_yolo(store, tmp_path / "labels", include_score=True)
    raw = (out / "img001.txt").read_text(encoding="utf-8").strip().splitlines()
    # 有 score 的写 6 列，没有的仍是 5 列
    cols = sorted(len(ln.split()) for ln in raw)
    assert cols == [5, 6], raw
    back = load_yolo(out)
    assert back.images["img001"].detections[0].score == pytest.approx(0.9, abs=1e-4)


def test_coco_roundtrip(tmp_path):
    store = _store()
    p = save_coco(store, tmp_path / "ann.json")
    data = json.loads(p.read_text(encoding="utf-8"))
    assert len(data["images"]) == 2 and len(data["annotations"]) == 2
    assert data["categories"][0]["name"] == "cat"
    back = load_coco(p)
    assert back.class_map.names == ["cat", "dog"]
    dets = back.images["img001"].detections
    assert len(dets) == 2
    x, y, w, h = dets[0].pixel_xyxy(640, 480)
    assert (x, y, w, h) == pytest.approx((256, 144, 384, 336), abs=1)


def test_labelme_roundtrip(tmp_path):
    store = _store()
    out = save_labels(store, tmp_path / "lm", fmt="labelme")
    files = sorted(out.glob("*.json"))
    assert [f.stem for f in files] == ["img001", "img002"]
    back = load_labels(out)
    assert back.class_map.names == ["cat", "dog"]
    assert len(back.images["img001"].detections) == 2


def test_csv_roundtrip(tmp_path):
    store = _store()
    p = save_labels(store, tmp_path / "labels.csv", fmt="csv")
    back = load_labels(p)
    assert back.total_boxes() == 2
    assert back.images["img001"].detections[0].class_name == "cat"


def test_detect_format(tmp_path):
    store = _store()
    yolo_dir = save_yolo(store, tmp_path / "y")
    coco = save_coco(store, tmp_path / "c.json")
    lm = save_labels(store, tmp_path / "lm", fmt="labelme")
    assert detect_format(yolo_dir) == "yolo"
    assert detect_format(coco) == "coco"
    assert detect_format(lm) == "labelme"


def test_class_map_merge_by_name():
    a = LabelStore(class_map=ClassMap(["cat"]))
    a.add("i1", [Detection(0, (0.5, 0.5, 0.1, 0.1))])
    b = LabelStore(class_map=ClassMap(["dog", "cat"]))
    b.add("i1", [Detection(1, (0.2, 0.2, 0.1, 0.1)), Detection(0, (0.8, 0.8, 0.1, 0.1))])
    merged = a.merge(b)
    assert merged.class_map.names == ["cat", "dog"]
    dets = merged.images["i1"].detections
    assert [d.class_id for d in dets] == [0, 0, 1]  # 两个 cat 同类合并


def test_validate_store_flags_bad_boxes():
    s = LabelStore(class_map=ClassMap(["cat"]))
    s.add("i1", [Detection(0, (0.5, 0.5, 0, 0)), Detection(5, (0.5, 0.5, 0.1, 0.1)),
                 Detection(0, (1.5, 0.5, 0.1, 0.1))], width=100, height=100)
    codes = {i["code"] for i in validate_store(s)}
    assert {"zero_area", "bad_class", "out_of_bounds"} <= codes


def test_filter_and_statistics():
    s = _store()
    filtered = s.filter(min_conf=0.5, drop_empty=True, drop_unscored=True)
    assert filtered.total_boxes() == 1
    assert "img002" not in filtered.images
    stats = s.statistics()
    assert stats["images"] == 2 and stats["boxes"] == 2
    assert stats["class_counts"] == {"cat": 1, "dog": 1}


def test_attach_image_sizes(tmp_path):
    from PIL import Image

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.new("RGB", (320, 240), (1, 2, 3)).save(img_dir / "img001.jpg")
    s = LabelStore(class_map=ClassMap(["cat"]))
    s.add("img001", [Detection(0, (0.5, 0.5, 0.2, 0.2))])
    from visionagent.shared.labels import attach_image_sizes

    assert attach_image_sizes(s, img_dir) == 1
    assert (s.images["img001"].width, s.images["img001"].height) == (320, 240)
