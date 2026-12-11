"""autolabel.yolo 单测：全部离线。

用 ``backend="mock"`` 跑通「扫描 → 出框 → 写标签 → 预览 → 摘要」全链路，
并覆盖类别映射、类别过滤、离线权重缺失、dry_run、面积过滤、单图框数截断等行为。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from visionagent.kernel.config import load_config
from visionagent.kernel.errors import InvalidInputError
from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct
from visionagent.skills.autolabel_yolo import detector

PACKAGE = "visionagent.skills.autolabel_yolo"
N_IMAGES = 5


# --------------------------------------------------------------------------- #
# fixtures / helpers
# --------------------------------------------------------------------------- #
@pytest.fixture()
def reg():
    """只加载本技能包，避免与其他并行开发的 skill 互相影响。"""
    return SkillRegistry(packages=[PACKAGE])


@pytest.fixture()
def images(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    for i in range(N_IMAGES):
        img = Image.new("RGB", (320, 240), (30 + i * 20, 60, 90))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40 + i * 8, 40, 150 + i * 8, 170], outline=(255, 255, 255), width=3)
        img.save(root / f"img_{i:02d}.jpg", quality=90)
    return root


def _run(reg, images_dir, tmp_path, inputs: dict | None = None, **params):
    """在临时 home 下直调 skill（不经过工作流引擎）。"""
    cfg = load_config(home=tmp_path / "home")
    cfg.ensure_dirs()
    payload = {"images": str(images_dir)}
    payload.update(inputs or {})
    return run_skill_direct(
        "autolabel.yolo",
        inputs=payload,
        params=params,
        workdir=tmp_path / "run",
        config=cfg,
        registry=reg,
    )


def _label_lines(labels_dir: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for p in sorted(labels_dir.glob("*.txt")):
        if p.name == "classes.txt":
            continue
        out[p.stem] = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return out


def _class_ids(lines: dict[str, list[str]]) -> set[int]:
    return {int(ln.split()[0]) for rows in lines.values() for ln in rows}


# --------------------------------------------------------------------------- #
# 正常路径
# --------------------------------------------------------------------------- #
def test_mock_end_to_end(reg, images, tmp_path):
    res = _run(reg, images, tmp_path, backend="mock")

    labels = res.outputs["labels"].abs_path()
    preview = res.outputs["preview"].abs_path()
    summary = res.outputs["summary"]

    # 标签：每图一个 txt + classes.txt + data.yaml
    txts = [p for p in labels.glob("*.txt") if p.name != "classes.txt"]
    assert len(txts) == N_IMAGES
    assert (labels / "classes.txt").is_file()
    assert (labels / "data.yaml").is_file()
    assert res.outputs["labels"].kind == "label_set"

    # 统计
    assert summary["images"] == N_IMAGES
    assert summary["boxes"] > 0
    assert summary["backend"] == "mock"
    assert summary["dry_run"] is False
    assert summary["device"] == "cpu"
    assert 0.0 < summary["conf_mean"] <= 1.0
    assert summary["elapsed_s"] >= 0.0
    assert summary["per_class_boxes"] == summary["classes"]["counts"]
    assert sum(summary["per_class_boxes"].values()) == summary["boxes"]

    # 预览：有图、能用 PIL 打开、长边受 preview_max_side 约束
    prev_imgs = sorted(preview.glob("*.jpg"))
    assert prev_imgs, "save_preview=True 时应产出预览图"
    assert all(p.name.endswith("_pred.jpg") for p in prev_imgs)
    for p in prev_imgs:
        with Image.open(p) as im:
            im.load()
            assert im.width > 0 and im.height > 0
            assert max(im.size) <= 1280

    # report 是文件产物，内容与 summary 一致
    report = res.outputs["report"]
    assert report.kind == "file"
    assert report.abs_path().is_file()
    on_disk = json.loads(report.abs_path().read_text(encoding="utf-8"))
    assert on_disk["boxes"] == summary["boxes"]

    # metrics 供 UI 画卡片
    assert res.metrics["images"] == pytest.approx(float(N_IMAGES))
    assert res.metrics["boxes"] == pytest.approx(float(summary["boxes"]))
    assert res.metrics["elapsed_s"] >= 0.0


def test_mock_is_deterministic(reg, images, tmp_path):
    first = _run(reg, images, tmp_path, backend="mock", seed=7)
    second = _run(reg, images, tmp_path, backend="mock", seed=7)
    a = _label_lines(first.outputs["labels"].abs_path())
    b = _label_lines(second.outputs["labels"].abs_path())
    assert a == b
    assert first.outputs["summary"]["boxes"] == second.outputs["summary"]["boxes"]


def test_mock_backend_never_touches_ultralytics(reg, images, tmp_path, monkeypatch):
    """mock 后端必须与 ultralytics 完全解耦（无权重环境的演示路径）。"""

    def _boom():
        raise AssertionError("backend=mock 不应导入/构造 ultralytics")

    monkeypatch.setattr(detector, "_import_ultralytics", _boom)
    res = _run(reg, images, tmp_path, backend="mock", save_preview=False)

    assert res.outputs["summary"]["backend"] == "mock"
    assert res.outputs["summary"]["boxes"] > 0
    preview = res.outputs["preview"].abs_path()
    assert preview.is_dir(), "关闭预览时仍应登记（可空的）image_dir 产物"
    assert list(preview.glob("*.jpg")) == []


# --------------------------------------------------------------------------- #
# 类别映射 / 过滤
# --------------------------------------------------------------------------- #
def test_class_names_mapping(reg, images, tmp_path):
    res = _run(reg, images, tmp_path, inputs={"class_names": ["cat", "dog"]}, backend="mock")
    labels = res.outputs["labels"].abs_path()
    lines = _label_lines(labels)

    ids = _class_ids(lines)
    assert ids == {0, 1}, "txt 里的类别 id 必须落在 0..1"
    assert (labels / "classes.txt").read_text(encoding="utf-8").split() == ["cat", "dog"]
    assert "cat" in (labels / "data.yaml").read_text(encoding="utf-8")
    assert res.outputs["summary"]["classes"]["names"] == ["cat", "dog"]
    assert set(res.outputs["summary"]["per_class_boxes"]) == {"cat", "dog"}


def test_classes_filter_keeps_only_selected(reg, images, tmp_path):
    res = _run(
        reg, images, tmp_path,
        inputs={"class_names": ["cat", "dog"]},
        backend="mock", classes_filter=["cat"],
    )
    labels = res.outputs["labels"].abs_path()
    lines = _label_lines(labels)

    assert _class_ids(lines) == {0}, "classes_filter=[cat] 后只应留 cat(id=0)"
    assert set(res.outputs["summary"]["per_class_boxes"]) == {"cat"}
    # 类别表仍是完整的用户类别表，不因过滤而收缩
    assert (labels / "classes.txt").read_text(encoding="utf-8").split() == ["cat", "dog"]


# --------------------------------------------------------------------------- #
# 离线 / 缺权重
# --------------------------------------------------------------------------- #
def test_missing_weight_raises_without_building_ultralytics(reg, images, tmp_path, monkeypatch):
    if not detector.ultralytics_available():
        pytest.skip("未安装 ultralytics：auto 后端会先抛 MissingDependencyError")

    built: list[str] = []

    def _forbidden():
        built.append("constructed")
        raise AssertionError("权重缺失时绝不能构造 ultralytics 模型（会触发联网下载）")

    monkeypatch.setattr(detector, "_import_ultralytics", _forbidden)

    with pytest.raises(InvalidInputError) as excinfo:
        _run(reg, images, tmp_path, inputs={"model": "definitely-not-downloaded.pt"}, backend="auto")

    msg = str(excinfo.value)
    assert "config.cache_dir/models" in msg
    assert "backend=mock" in msg
    assert built == [], "不应触碰 ultralytics"


# --------------------------------------------------------------------------- #
# dry_run
# --------------------------------------------------------------------------- #
def test_dry_run_outputs_empty_labels(reg, images, tmp_path):
    res = _run(reg, images, tmp_path, backend="mock", dry_run=True)
    labels = res.outputs["labels"].abs_path()
    preview = res.outputs["preview"].abs_path()
    summary = res.outputs["summary"]

    assert summary["dry_run"] is True
    assert summary["boxes"] == 0
    assert summary["empty_images"] == N_IMAGES
    lines = _label_lines(labels)
    assert len(lines) == N_IMAGES
    assert all(rows == [] for rows in lines.values())
    assert list(preview.glob("*.jpg")) == []
    assert res.metrics["boxes"] == pytest.approx(0.0)
    assert res.outputs["report"].abs_path().is_file()


# --------------------------------------------------------------------------- #
# 面积过滤 / 截断
# --------------------------------------------------------------------------- #
def test_mock_honours_conf(reg, images, tmp_path):
    """mock 的分数区间是 0.30~0.95，conf=0.99 时应当一个框都不留。"""
    res = _run(reg, images, tmp_path, backend="mock", conf=0.99)
    assert res.outputs["summary"]["boxes"] == 0
    assert res.outputs["summary"]["empty_images"] == N_IMAGES


def test_min_box_area_filters_all_boxes(reg, images, tmp_path):
    res = _run(reg, images, tmp_path, backend="mock", min_box_area=1.0)
    summary = res.outputs["summary"]
    assert summary["boxes"] == 0
    assert summary["empty_images"] == N_IMAGES
    assert all(not rows for rows in _label_lines(res.outputs["labels"].abs_path()).values())


def test_max_boxes_per_image_truncates_and_warns(reg, images, tmp_path):
    res = _run(
        reg, images, tmp_path,
        backend="mock", mock_boxes_per_image=10, max_boxes_per_image=3,
    )
    lines = _label_lines(res.outputs["labels"].abs_path())
    assert all(len(rows) == 3 for rows in lines.values())
    assert res.outputs["summary"]["boxes"] == 3 * N_IMAGES
    assert any("max_boxes_per_image" in w for w in res.warnings)
    assert any("截断" in w for w in res.outputs["summary"]["warnings"])


# --------------------------------------------------------------------------- #
# 契约 / 错误路径
# --------------------------------------------------------------------------- #
def test_manifest_contract(reg):
    manifest = reg.get("autolabel.yolo").manifest()
    assert manifest.id == "autolabel.yolo"
    assert manifest.category == "autolabel"
    assert manifest.needs == ["ultralytics"]
    assert set(manifest.inputs) == {"images", "model", "class_names"}
    assert set(manifest.outputs) == {"labels", "preview", "summary", "low_confidence", "report"}
    props = manifest.params_schema["properties"]
    expected = {
        "conf", "iou", "imgsz", "device", "max_det", "batch", "backend", "save_preview",
        "preview_limit", "preview_max_side", "show_score", "save_txt", "agnostic_nms",
        "half", "classes_filter", "min_box_area", "max_boxes_per_image", "seed",
        "mock_boxes_per_image", "dry_run", "tile",
    }
    assert expected <= set(props)
    assert all(props[k].get("description") for k in expected), "参数必须带中文 description"
    assert manifest.defaults["backend"] == "auto"
    assert manifest.defaults["device"] == "auto"
    assert reg.validate() == []


def test_empty_image_dir_raises(reg, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(InvalidInputError):
        _run(reg, empty, tmp_path, backend="mock")


def test_unknown_param_rejected(reg, images, tmp_path):
    with pytest.raises(InvalidInputError):
        _run(reg, images, tmp_path, backend="mock", not_a_real_param=1)


def test_low_confidence_table(reg, images, tmp_path):
    res = _run(reg, images, tmp_path, backend="mock", conf=0.3, preview_limit=3)
    table = res.outputs["low_confidence"]
    summary = res.outputs["summary"]
    assert isinstance(table, list)
    assert summary["low_conf_threshold"] == pytest.approx(0.5)
    # 表条数与 summary 记录的总数一致（数据量远小于上限）
    assert len(table) == summary["low_conf_total"]
    assert len(summary["low_conf_boxes"]) <= 3
    for row in table:
        assert {"image", "class_name", "score", "xywh"} <= set(row)
        assert 0.0 <= row["score"] < 0.5
