"""一句话任务：识别、编排、执行、发布数据集。"""

from __future__ import annotations

import time
from pathlib import Path

from types import SimpleNamespace

import yaml
from fastapi.testclient import TestClient

from visionagent.kernel.registry import SkillRegistry
from visionagent.server.app import create_app
from visionagent.server.tasks import build_ultralytics_workflow_yaml, build_workflow_yaml, detect_task
from visionagent.server.workflow_persist import save_generated_workflow
from visionagent.workflow.compile import compile_workflow
from visionagent.workflow.spec import parse_workflow

ROOT = Path(__file__).resolve().parents[2]


def test_detect_task_parses_model_dataset_and_save_as():
    message = "使用yolo26s的官方模型跑一遍demo-dataset这个数据集然后把跑完的数据集另存为demo-dataset-autolab数据集"
    task = detect_task(message, ["demo-dataset", "demo-dataset-autolab", "other"], "p-demo")
    assert task is not None
    assert task["dataset"] == "demo-dataset"
    assert task["model"] == "yolo26s.pt"
    assert task["save_as"] == "demo-dataset-autolab"


def test_detect_task_ignores_plain_questions_and_unknown_datasets():
    assert detect_task("上次运行怎么样", ["demo-dataset"], "p-demo") is None
    assert detect_task("用 yolo26s 跑一下不存在的集合", ["demo-dataset"], "p-demo") is None


def test_detect_task_supports_hosted_vlm():
    task = detect_task("用 vlm-4b 跑一遍 demo-dataset，另存为 demo-dataset-vlm", ["demo-dataset"], "p-demo")
    assert task is not None
    assert task["model"] == "vlm-4b"
    assert task["save_as"] == "demo-dataset-vlm"


def test_prepare_upload_shrinks_oversized_images(tmp_path):
    """共享推理接口对请求体有上限，大图必须先缩，否则整批 413。"""
    from PIL import Image

    from visionagent.skills.autolabel_ultralytics.skill import _prepare_upload

    small = tmp_path / "small.png"
    Image.new("RGB", (320, 240), (12, 34, 56)).save(small)
    payload, name, mime = _prepare_upload(small, 3_500_000, 2048)
    assert name == "small.png" and mime == "application/octet-stream"
    assert payload == small.read_bytes()

    # 噪声图压缩率低，稳定的「大文件」样本
    import random

    big = tmp_path / "big.png"
    image = Image.new("RGB", (2400, 1600))
    pixels = image.load()
    for y in range(0, 1600, 3):
        for x in range(0, 2400, 3):
            pixels[x, y] = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    image.save(big)
    assert big.stat().st_size > 200_000

    payload, name, mime = _prepare_upload(big, 200_000, 1024)
    assert name == "big.jpg" and mime == "image/jpeg"
    assert len(payload) < big.stat().st_size
    from io import BytesIO

    with Image.open(BytesIO(payload)) as shrunk:
        assert max(shrunk.size) <= 1024
        assert abs(shrunk.size[0] / shrunk.size[1] - 1.5) < 0.02  # 保持比例


def test_cloud_workflow_is_compilable(registry):
    spec = parse_workflow(yaml.safe_load(build_ultralytics_workflow_yaml()))
    compiled = compile_workflow(spec, registry)
    # 抽样在最前面：只标抽出来的那几张，别把整个数据集跑一遍
    assert compiled.order == ["sample", "detect", "check", "pack", "report"]
    assert spec.steps[1].skill == "autolabel.ultralytics"


def test_cloud_result_parser_handles_normalized_and_pixel_boxes():
    from visionagent.skills.autolabel_ultralytics.skill import _parse_results

    normalized = _parse_results({"images": [{"shape": [100, 200], "results": [
        {"name": "scratch", "box": {"x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.6}},
    ]}]}, (100, 200), True)
    assert normalized[0]["name"] == "scratch"
    assert tuple(round(v, 6) for v in normalized[0]["xywh"]) == (0.2, 0.4, 0.2, 0.4)

    pixels = _parse_results({"images": [{"shape": [100, 200], "results": [
        {"name": "dent", "box": {"x1": 20, "y1": 10, "x2": 60, "y2": 50}},
    ]}]}, (100, 200), False)
    assert tuple(round(v, 6) for v in pixels[0]["xywh"]) == (0.2, 0.3, 0.2, 0.4)


def test_build_workflow_is_compilable(registry, tmp_path):
    spec = parse_workflow(yaml.safe_load(build_workflow_yaml()))
    compiled = compile_workflow(spec, registry)
    # 抽样在最前面：只标抽出来的那几张，别把整个数据集跑一遍
    assert compiled.order == ["sample", "detect", "check", "pack", "report"]
    assert spec.inputs["model"].default == "yolo11n.pt"
    assert spec.params["save_as"] == "autolabel-dataset"


def test_generated_workflow_is_saved_without_overwriting(home):
    state = SimpleNamespace(workflows_dir=home.workflows_dir, registry=SkillRegistry())
    yaml_text = build_workflow_yaml()
    first = save_generated_workflow(state, yaml_text, "autolabel-dataset")
    again = save_generated_workflow(state, yaml_text, "autolabel-dataset")
    changed = save_generated_workflow(state, yaml_text.replace("report_title: 自动标注报告", "report_title: 修改后的标题"), "autolabel-dataset")
    assert first["name"] == "autolabel-dataset" and first["created"] is True
    assert again["name"] == "autolabel-dataset" and again["created"] is False
    assert changed["name"] == "autolabel-dataset-v2"
    saved = sorted(p.name for p in home.workflows_dir.glob("autolabel-dataset*.yaml"))
    assert saved == ["autolabel-dataset-v2.yaml", "autolabel-dataset.yaml"]


def test_chat_task_runs_and_publishes_dataset(home):
    with TestClient(create_app(home)) as client:
        project = client.post("/api/projects", json={"name": "任务验收", "description": ""}).raise_for_status().json()["project"]["id"]
        client.post(
            f"/api/projects/{project}/assets",
            json={"type": "dataset", "name": "demo-dataset", "source_path": str(ROOT / "data" / "demo"), "copy": True},
        ).raise_for_status()

        response = client.post("/api/agent/chat", json={
            "message": "用 mock 跑一遍 demo-dataset，另存为 demo-dataset-autolab，并出报告",
            "project": project,
        }).raise_for_status().json()
        action = response["actions"][0]
        assert action["type"] == "task", response
        assert action["save_as"] == "demo-dataset-autolab"
        run_id = action["run_id"]

        detail = {}
        task = {}
        for _ in range(600):
            detail = client.get(f"/api/runs/{run_id}").raise_for_status().json()
            task = detail.get("task") or {}
            if detail["status"] in ("succeeded", "failed", "cancelled") and task.get("status") in ("done", "publish_failed", "failed"):
                break
            time.sleep(0.1)
        assert detail["status"] == "succeeded", detail.get("error")
        assert task.get("status") == "done", task
        assert (home.workflows_dir / "autolabel-dataset.yaml").is_file()
        assert action.get("saved_workflow", {}).get("name") == "autolabel-dataset"
        assert task.get("published", {}).get("name") == "demo-dataset-autolab"

        assets = client.get(f"/api/projects/{project}/assets").raise_for_status().json()
        names = [item["name"] for item in assets["datasets"]]
        assert "demo-dataset-autolab" in names
        new_dataset = next(item for item in assets["datasets"] if item["name"] == "demo-dataset-autolab")
        assert (Path(new_dataset["path"]) / "labels").is_dir()
        assert (Path(new_dataset["path"]) / "classes.txt").is_file()

        artifacts = client.get(f"/api/runs/{run_id}/artifacts").raise_for_status().json()["artifacts"]
        assert any(str(item.get("path", "")).lower().endswith(".html") for item in artifacts)
        assert task.get("report", {}).get("url")
