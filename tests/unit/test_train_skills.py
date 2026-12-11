"""train.yolo / export.onnx / convert.dataset / convert.model 的离线单测。

全部走 mock 或 dry_run，不启动真实训练、不下载权重、不需要 GPU。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

from visionagent.kernel.config import load_config
from visionagent.kernel.errors import InvalidInputError, MissingDependencyError
from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct

PACKAGES = [
    "visionagent.skills.train",
    "visionagent.skills.export",
    "visionagent.skills.convert",
    "visionagent.skills.eval",
]


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture()
def reg() -> SkillRegistry:
    return SkillRegistry(packages=PACKAGES)


@pytest.fixture()
def cfg(tmp_path):
    return load_config(home=tmp_path)


def _run(reg, cfg, tmp_path, skill_id, inputs, params, tag="w"):
    workdir = tmp_path / f"work-{tag}"
    workdir.mkdir(parents=True, exist_ok=True)
    return run_skill_direct(skill_id, inputs=inputs, params=params,
                            workdir=workdir, config=cfg, registry=reg)


def make_yolo_dataset(root: Path, names=("cat", "dog")) -> Path:
    """造一个最小 YOLO 数据集：2 个 split × 2 张图 × 2 个框。"""
    ds = root / "dataset"
    for split in ("train", "val"):
        (ds / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds / "labels" / split).mkdir(parents=True, exist_ok=True)
        for index in range(2):
            image = Image.new("RGB", (80, 60), (20 + 30 * index, 60, 90))
            image.save(ds / "images" / split / f"{split}{index}.png")
            (ds / "labels" / split / f"{split}{index}.txt").write_text(
                "0 0.500000 0.500000 0.200000 0.200000\n"
                "1 0.250000 0.250000 0.100000 0.100000\n",
                encoding="utf-8",
            )
    (ds / "data.yaml").write_text(
        yaml.safe_dump({
            "path": ".",
            "train": "images/train",
            "val": "images/val",
            "names": list(names),
        }, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return ds


def count_boxes(labels_dir: Path) -> int:
    return sum(1 for txt in labels_dir.glob("*.txt") for line in
               txt.read_text(encoding="utf-8").splitlines() if line.strip())


# --------------------------------------------------------------------------- #
# train.yolo
# --------------------------------------------------------------------------- #
def test_train_yolo_mock_produces_artifacts(reg, cfg, tmp_path):
    ds = make_yolo_dataset(tmp_path)
    res = _run(reg, cfg, tmp_path, "train.yolo",
               {"dataset": str(ds)}, {"backend": "mock", "epochs": 4, "name": "mockrun"}, tag="train")

    model = res.outputs["model"]
    assert model is not None
    model_path = model.abs_path()
    assert model_path.is_file() and model_path.suffix == ".pt"
    assert model_path.stat().st_size > 0

    metrics_doc = json.loads(res.outputs["metrics"].abs_path().read_text(encoding="utf-8"))
    assert metrics_doc["mock"] is True
    assert metrics_doc["mAP50"] > 0
    assert 0 < metrics_doc["mAP50_95"] < metrics_doc["mAP50"]
    assert metrics_doc["epochs"] == 4
    assert len(metrics_doc["per_epoch"]) == 4
    assert "yolo" in metrics_doc["argv"][0]

    # 指标同时进 SkillResult.metrics（UI 卡片用）
    assert res.metrics["mAP50"] == pytest.approx(metrics_doc["mAP50"])
    assert res.metrics["mAP50_95"] == pytest.approx(metrics_doc["mAP50_95"])
    assert res.metrics["mock"] == 1.0

    log_path = res.outputs["log"].abs_path()
    assert log_path.is_file()
    assert "mock" in log_path.read_text(encoding="utf-8")

    assert res.outputs["run_dir"].abs_path().is_dir()
    assert (res.outputs["run_dir"].abs_path() / "mockrun" / "results.csv").is_file()
    assert res.data["summary"]["mock"] is True


def test_train_yolo_dry_run_has_no_fake_metrics(reg, cfg, tmp_path):
    ds = make_yolo_dataset(tmp_path)
    base = _fake_model(tmp_path)
    res = _run(reg, cfg, tmp_path, "train.yolo",
               {"dataset": str(ds), "base_model": str(base)},
               {"dry_run": True, "epochs": 4}, tag="dry")

    plan = json.loads(res.outputs["metrics"].abs_path().read_text(encoding="utf-8"))
    assert plan["dry_run"] is True
    assert "mAP50" not in plan  # dry_run 绝不产出假指标
    assert res.metrics == {}
    assert res.outputs["model"] is None
    assert res.data["summary"]["dry_run"] is True
    log_text = res.outputs["log"].abs_path().read_text(encoding="utf-8")
    assert "未启动训练" in log_text


def test_train_yolo_missing_data_yaml(reg, cfg, tmp_path):
    empty = tmp_path / "no_yaml"
    empty.mkdir()
    with pytest.raises(InvalidInputError) as exc:
        _run(reg, cfg, tmp_path, "train.yolo", {"dataset": str(empty)},
             {"backend": "mock", "epochs": 1}, tag="bad")
    assert "data.yaml" in str(exc.value)


def test_train_yolo_missing_labels_dir(reg, cfg, tmp_path):
    ds = make_yolo_dataset(tmp_path)
    for txt in (ds / "labels" / "train").glob("*.txt"):
        txt.unlink()
    (ds / "labels" / "train").rmdir()
    with pytest.raises(InvalidInputError) as exc:
        _run(reg, cfg, tmp_path, "train.yolo", {"dataset": str(ds)},
             {"backend": "mock", "epochs": 1}, tag="nolabels")
    assert "标签" in str(exc.value)


def test_train_yolo_offline_base_model_protection(reg, cfg, tmp_path):
    """官方名 + 本地无文件 ⇒ 不触发下载，直接报离线错误（真实训练路径）。"""
    ds = make_yolo_dataset(tmp_path)
    with pytest.raises(InvalidInputError) as exc:
        _run(reg, cfg, tmp_path, "train.yolo",
             {"dataset": str(ds), "base_model": "yolo11n.pt"},
             {"backend": "ultralytics", "epochs": 1}, tag="offline")
    message = str(exc.value)
    assert "离线" in message and "yolo11n.pt" in message


def test_train_yolo_missing_ultralytics(reg, cfg, tmp_path, monkeypatch):
    ds = make_yolo_dataset(tmp_path)
    base = _fake_model(tmp_path)
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    with pytest.raises(MissingDependencyError):
        _run(reg, cfg, tmp_path, "train.yolo",
             {"dataset": str(ds), "base_model": str(base)},
             {"backend": "ultralytics", "epochs": 1}, tag="nodep")


# --------------------------------------------------------------------------- #
# export.onnx
# --------------------------------------------------------------------------- #
def _fake_model(tmp_path: Path) -> Path:
    path = tmp_path / "weights" / "yolo11n.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"FAKE-PYTORCH-WEIGHTS")
    return path


def test_export_onnx_mock(reg, cfg, tmp_path):
    model = _fake_model(tmp_path)
    res = _run(reg, cfg, tmp_path, "export.onnx", {"model": str(model)},
               {"backend": "mock", "format": "onnx"}, tag="export")
    summary = json.loads(res.outputs["summary"].abs_path().read_text(encoding="utf-8"))
    assert summary["mock"] is True
    assert summary["format"] == "onnx"
    assert summary["size"] > 0 and summary["sha256"]
    product = res.outputs["model"].abs_path()
    assert product.is_file() and product.suffix == ".onnx"
    assert res.metrics["mock"] == 1.0


def test_export_onnx_missing_ultralytics(reg, cfg, tmp_path, monkeypatch):
    model = _fake_model(tmp_path)
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    with pytest.raises(MissingDependencyError) as exc:
        _run(reg, cfg, tmp_path, "export.onnx", {"model": str(model)},
             {"backend": "ultralytics"}, tag="exportdep")
    assert "ultralytics" in str(exc.value)


def test_export_onnx_missing_model(reg, cfg, tmp_path):
    with pytest.raises(InvalidInputError):
        _run(reg, cfg, tmp_path, "export.onnx", {"model": str(tmp_path / "nope.pt")},
             {"backend": "mock"}, tag="exportbad")


# --------------------------------------------------------------------------- #
# convert.dataset
# --------------------------------------------------------------------------- #
def test_convert_dataset_yolo_coco_yolo_roundtrip(reg, cfg, tmp_path):
    ds = make_yolo_dataset(tmp_path)
    original_boxes = count_boxes(ds / "labels" / "train") + count_boxes(ds / "labels" / "val")
    assert original_boxes == 8

    first = _run(reg, cfg, tmp_path, "convert.dataset", {"dataset": str(ds)},
                 {"from_format": "yolo", "to_format": "coco"}, tag="cvt1")
    coco_dir = first.outputs["dataset"].abs_path()
    ann = json.loads((coco_dir / "annotations" / "train.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in ann["categories"]] == ["cat", "dog"]
    assert len(ann["annotations"]) == 4
    assert (coco_dir / "data.yaml").is_file()

    second = _run(reg, cfg, tmp_path, "convert.dataset", {"dataset": str(coco_dir)},
                  {"from_format": "coco", "to_format": "yolo"}, tag="cvt2")
    back = second.outputs["dataset"].abs_path()
    assert count_boxes(back / "labels" / "train") == 4
    assert count_boxes(back / "labels" / "val") == 4

    yaml_doc = yaml.safe_load((back / "data.yaml").read_text(encoding="utf-8"))
    assert yaml_doc["names"] == ["cat", "dog"]
    assert yaml_doc["nc"] == 2
    assert (back / "classes.txt").read_text(encoding="utf-8").split() == ["cat", "dog"]

    classes = set()
    for txt in (back / "labels" / "train").glob("*.txt"):
        for line in txt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                classes.add(line.split()[0])
    assert classes == {"0", "1"}  # 类别 id 在往返中保持

    summary = second.data["summary"]
    assert summary["images_total"] == 4
    assert summary["boxes_total"] == 8


def test_convert_dataset_voc_unsupported(reg, cfg, tmp_path):
    ds = make_yolo_dataset(tmp_path)
    with pytest.raises(InvalidInputError) as exc:
        _run(reg, cfg, tmp_path, "convert.dataset", {"dataset": str(ds)},
             {"from_format": "voc", "to_format": "yolo"}, tag="voc")
    assert "voc" in str(exc.value).lower()


def test_convert_dataset_val_ratio_split(reg, cfg, tmp_path):
    ds = make_yolo_dataset(tmp_path)
    # 删掉 val，用 val_ratio 切分出来
    for txt in (ds / "labels" / "val").glob("*.txt"):
        txt.unlink()
    (ds / "labels" / "val").rmdir()
    data = yaml.safe_load((ds / "data.yaml").read_text(encoding="utf-8"))
    data.pop("val")
    (ds / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    res = _run(reg, cfg, tmp_path, "convert.dataset", {"dataset": str(ds)},
               {"from_format": "yolo", "to_format": "yolo", "val_ratio": 0.5, "seed": 7},
               tag="valratio")
    summary = res.data["summary"]
    assert "train" in summary["splits"] and "val" in summary["splits"]
    assert summary["splits"]["train"]["images"] == 1
    assert summary["splits"]["val"]["images"] == 1
    assert summary["boxes_total"] == 4


# --------------------------------------------------------------------------- #
# convert.model（mock 后端，离线）
# --------------------------------------------------------------------------- #
def test_convert_model_mock(reg, cfg, tmp_path):
    model = _fake_model(tmp_path)
    res = _run(reg, cfg, tmp_path, "convert.model", {"model": str(model)},
               {"to": "onnx", "backend": "mock"}, tag="cvtmodel")
    info = json.loads(res.outputs["info"].abs_path().read_text(encoding="utf-8"))
    assert info["mock"] is True
    assert info["format"] == "onnx"
    assert info["sha256"]
    assert info["readable"] is False
    assert res.outputs["model"].abs_path().is_file()


# --------------------------------------------------------------------------- #
# 真实训练冒烟（默认跳过：本机无网络/无官方权重时不要跑）
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(
    os.environ.get("VA_RUN_REAL_TRAIN") != "1",
    reason="真实训练冒烟默认跳过：设置 VA_RUN_REAL_TRAIN=1 且本地有 yolo11n.pt 才执行",
)
def test_train_yolo_real_smoke(reg, cfg, tmp_path):
    """手动验证真实训练路径：VA_RUN_REAL_TRAIN=1 VA_BASE_MODEL=<本地权重> pytest -k real_smoke。

    CPU 上 1 epoch / imgsz=64 / 2 张图约需 30~90s，因此默认不参与 CI。
    """
    ds = make_yolo_dataset(tmp_path)
    base = Path(os.environ.get("VA_BASE_MODEL", "yolo11n.pt"))
    if not base.is_file():
        pytest.skip(f"本地没有权重 {base}，无法做真实训练冒烟")
    res = _run(reg, cfg, tmp_path, "train.yolo",
               {"dataset": str(ds), "base_model": str(base)},
               {"backend": "ultralytics", "epochs": 1, "imgsz": 64, "batch": 2,
                "workers": 0, "patience": 0, "timeout_s": 900, "name": "smoke"},
               tag="realsmoke")
    assert res.outputs["model"].abs_path().is_file()
    assert res.data["summary"]["mock"] is False
    assert res.metrics["mAP50"] >= 0.0
    assert res.outputs["log"].abs_path().exists()
