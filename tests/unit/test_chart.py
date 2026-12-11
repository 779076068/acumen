"""图表渲染：训练曲线、混淆矩阵、PR 曲线都能生成 PNG。"""

from __future__ import annotations

from pathlib import Path

import pytest

from visionagent.shared.chart import confusion_matrix, line_chart, pr_curve


def _is_png(path: Path) -> bool:
    return path.is_file() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_line_chart_basic(tmp_path):
    out = tmp_path / "curve.png"
    line_chart({"mAP50": [0.1, 0.3, 0.5, 0.62], "loss": [2.4, 1.8, 1.2, 0.9]},
               out, title="训练曲线")
    assert _is_png(out)
    assert out.stat().st_size > 3000


def test_line_chart_single_point_and_empty(tmp_path):
    out = tmp_path / "one.png"
    line_chart({"a": [0.5]}, out)
    assert _is_png(out)

    empty = tmp_path / "empty.png"
    line_chart({}, empty)
    assert _is_png(empty)


def test_line_chart_flat_series(tmp_path):
    """全等值不能除以 0。"""
    out = tmp_path / "flat.png"
    line_chart({"x": [0.0, 0.0, 0.0]}, out)
    assert _is_png(out)


def test_confusion_matrix(tmp_path):
    out = tmp_path / "cm.png"
    confusion_matrix([[10, 2, 0], [1, 8, 1], [0, 3, 9]],
                     ["scratch", "stain", "bubble"], out)
    assert _is_png(out)
    assert out.stat().st_size > 3000


def test_confusion_matrix_normalized_and_empty(tmp_path):
    out = tmp_path / "cm-n.png"
    confusion_matrix([[5, 5], [1, 9]], ["a", "b"], out, normalize=True)
    assert _is_png(out)

    empty = tmp_path / "cm-e.png"
    confusion_matrix([], [], empty)
    assert _is_png(empty)


def test_pr_curve(tmp_path):
    out = tmp_path / "pr.png"
    pr_curve({
        "cat": [(0.0, 1.0), (0.3, 0.92), (0.6, 0.75), (1.0, 0.2)],
        "dog": [(0.0, 0.98), (0.5, 0.8), (1.0, 0.1)],
    }, out)
    assert _is_png(out)


def test_pr_curve_empty(tmp_path):
    out = tmp_path / "pr-e.png"
    pr_curve({}, out)
    assert _is_png(out)


def test_long_class_names_are_truncated(tmp_path):
    """类别名很长时不能把图撑爆。"""
    names = ["这是一个特别特别长的类别名称用来测试截断"] * 3
    out = tmp_path / "long.png"
    confusion_matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]], names, out)
    assert _is_png(out)
