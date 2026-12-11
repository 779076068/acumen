"""端到端：演示数据 → YOLO 预标注 → 标签校验 → 总览图 → HTML 报告。

真实权重不可用时用 mock 后端（离线可跑）。缺少某个 skill 时跳过并打印原因，
方便其他模块并行开发期间不互相阻塞。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.e2e

REQUIRED = [
    "dataset.scan",
    "autolabel.yolo",
    "label.validate",
    "viz.contact_sheet",
    "viz.report",
]


def _have(registry, ids):
    return [i for i in ids if i not in registry]


@pytest.fixture()
def demo_images(tmp_path):
    from PIL import Image, ImageDraw

    root = tmp_path / "raw" / "images"
    root.mkdir(parents=True)
    for i in range(6):
        img = Image.new("RGB", (320, 240), (30 + i * 5, 40, 60))
        d = ImageDraw.Draw(img)
        d.rectangle([40 + i * 6, 50, 150 + i * 6, 160], fill=(230, 90, 70))
        d.ellipse([180, 90, 280, 190], fill=(60, 190, 120))
        img.save(root / f"demo_{i:03d}.jpg", quality=88)
    return root


def _optional_param(registry, skill_id: str, name: str) -> bool:
    schema = registry.get(skill_id).manifest().params_schema
    return name in (schema.get("properties") or {})


def _has_input(registry, skill_id: str, name: str) -> bool:
    return name in registry.get(skill_id).manifest().inputs


def test_prelabel_pipeline(home, demo_images):
    from visionagent.kernel.registry import SkillRegistry
    from visionagent.workflow.executor import WorkflowRunner
    from visionagent.workflow.spec import parse_workflow

    reg = SkillRegistry()
    missing = _have(reg, REQUIRED)
    if missing:
        pytest.skip(f"缺少 skill：{', '.join(missing)}")

    detect_params = {"save_preview": True}
    for key in ("backend", "provider"):
        if _optional_param(reg, "autolabel.yolo", key):
            detect_params[key] = "mock"

    report_inputs = {"labels": "${steps.detect.outputs.labels}"}
    if _has_input(reg, "viz.report", "preview"):
        report_inputs["preview"] = "${steps.detect.outputs.preview}"
    if _has_input(reg, "viz.report", "images"):
        report_inputs["images"] = "${steps.scan.outputs.images}"

    spec = parse_workflow({
        "apiVersion": "visionagent/v1",
        "name": "e2e-prelabel",
        "inputs": {"images": {"type": "image_dir", "required": True}},
        "steps": [
            {"id": "scan", "skill": "dataset.scan", "with": {"source": "${inputs.images}"}},
            {"id": "detect", "skill": "autolabel.yolo",
             "with": {"images": "${steps.scan.outputs.images}"},
             "params": detect_params},
            {"id": "validate", "skill": "label.validate",
             "with": {"labels": "${steps.detect.outputs.labels}"}},
            {"id": "sheet", "skill": "viz.contact_sheet",
             "with": {"images": "${steps.scan.outputs.images}",
                      "labels": "${steps.detect.outputs.labels}"}},
            {"id": "report", "skill": "viz.report", "with": report_inputs},
        ],
        "outputs": {
            "labels": "${steps.detect.outputs.labels}",
            "sheet": "${steps.sheet.outputs.sheet}",
            "report": "${steps.report.outputs.html}",
        },
    })

    runner = WorkflowRunner(reg, home)
    result = runner.run(spec, inputs={"images": str(demo_images)})
    assert result.status == "succeeded", json.dumps(
        [{"id": s.id, "status": s.status, "error": s.error} for s in result.steps],
        ensure_ascii=False,
    )

    labels = result.outputs["labels"]
    label_dir = labels.abs_path()
    assert label_dir.is_dir()
    txts = [p for p in label_dir.glob("*.txt") if p.name != "classes.txt"]
    assert len(txts) == 6
    assert (label_dir / "classes.txt").exists()
    preview = result.steps[1].outputs.get("preview")
    if preview is not None:
        pdir = preview.abs_path() if hasattr(preview, "abs_path") else Path(str(preview))
        assert pdir.is_dir() and any(pdir.iterdir())

    report = result.outputs["report"]
    html = report.abs_path().read_text(encoding="utf-8")
    assert "<html" in html.lower() and "Acumen" in html
    assert report.size > 1000

    # 事件流完整
    events = [json.loads(line) for line in
              (Path(result.run_dir) / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    finished = {e.get("step_id") for e in events if e["type"] == "step.finished"}
    assert {"scan", "detect", "validate", "sheet", "report"} <= finished

    # 断点续跑：同 run_id 再跑一次应全部复用
    again = runner.run(spec, inputs={"images": str(demo_images)}, run_id=result.run_id, resume=True)
    assert again.status == "succeeded"
    assert {s.status for s in again.steps} <= {"succeeded", "cached"}
