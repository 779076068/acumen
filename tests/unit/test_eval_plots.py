"""eval.detect 要产出 PR 曲线 / 混淆矩阵 / 逐类 mAP 三张图。"""

from __future__ import annotations

from pathlib import Path

import pytest

from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct


@pytest.fixture()
def eval_run(tmp_path):
    """造 12 张图 3 类，预测里故意把「漏泡」认成「脏污」，制造混淆。"""
    import numpy as np
    from PIL import Image

    ds = tmp_path / "ds"
    (ds / "images").mkdir(parents=True)
    (ds / "labels").mkdir()
    (ds / "classes.txt").write_text("划痕\n脏污\n漏泡\n", encoding="utf-8")
    for i in range(12):
        arr = np.zeros((48, 48, 3), dtype=np.uint8)
        arr[:, :, i % 3] = 120
        Image.fromarray(arr).save(ds / "images" / f"img{i}.png")
        lines = []
        for k in range(3):
            cls = k if i % 4 else 0
            lines.append(f"{cls} {0.2 + 0.2 * k:.3f} {0.3 + 0.1 * k:.3f} 0.12 0.12")
        (ds / "labels" / f"img{i}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ds / "data.yaml").write_text(
        "path: .\ntrain: images\nval: images\nnc: 3\nnames: [划痕, 脏污, 漏泡]\n", encoding="utf-8"
    )

    pred = tmp_path / "pred"
    (pred / "labels").mkdir(parents=True)
    (pred / "classes.txt").write_text("划痕\n脏污\n漏泡\n", encoding="utf-8")
    for i in range(12):
        src = (ds / "labels" / f"img{i}.txt").read_text(encoding="utf-8").splitlines()
        out = []
        for ln in src:
            parts = ln.split()
            cls = int(parts[0])
            if i % 5 == 0 and cls == 2:
                cls = 1
            out.append(" ".join([str(cls)] + parts[1:] + ["0.9"]))
        (pred / "labels" / f"img{i}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")

    reg = SkillRegistry()
    return run_skill_direct(
        "eval.detect",
        inputs={"gt": str(ds), "pred": str(pred)},
        params={"iou_threshold": 0.5, "conf_threshold": 0.25},
        workdir=tmp_path, registry=reg,
        run_dir=tmp_path / "runs" / "eval-case", run_id="eval-case", step_id="eval",
    )


def _images(result):
    return [a for a in result.artifacts if getattr(a, "kind", "") == "image"]


def test_eval_registers_three_plots(eval_run):
    arts = _images(eval_run)
    labels = {a.meta.get("label") for a in arts}
    assert "PR 曲线" in labels, labels
    assert "混淆矩阵" in labels, labels
    assert "逐类 mAP50" in labels, labels

    for art in arts:
        path = Path(art.abs_path())
        assert path.is_file(), f"{art.path} 不存在"
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", f"{art.path} 不是 PNG"


def test_eval_confusion_matrix_records_cross_class_errors(eval_run):
    cm = (eval_run.data or {}).get("confusion_matrix")
    assert cm, "应返回混淆矩阵数据"
    assert cm["classes"] == ["划痕", "脏污", "漏泡", "背景"]
    # 「漏泡」(行 2) 被认成「脏污」(列 1) 的情况要能被记下来
    assert cm["matrix"][2][1] >= 1, cm["matrix"]
    # 对角线是正确分类
    assert cm["matrix"][0][0] >= 1


def test_eval_plots_have_no_visualization_warning(eval_run):
    assert not [w for w in (eval_run.warnings or []) if "可视化" in w], eval_run.warnings
