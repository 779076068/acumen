"""交付包：skill 生成 + API 下载。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from visionagent.kernel.config import load_config
from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct
from visionagent.server.app import create_app

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "20260101-000000-demo-flow-0001"


def _fake_run(home) -> Path:
    """造一次带图片、标签、指标的运行目录。"""
    run_dir = Path(home.runs_dir) / RUN_ID
    (run_dir / "steps" / "detect" / "out" / "labels").mkdir(parents=True)
    (run_dir / "steps" / "detect" / "out" / "preview").mkdir(parents=True)
    (run_dir / "steps" / "train" / "out").mkdir(parents=True)

    run = {
        "run_id": RUN_ID,
        "workflow": "demo-flow",
        "workflow_version": "0.1.0",
        "status": "succeeded",
        "started_at": "2026-01-01T00:00:00+00:00",
        "finished_at": "2026-01-01T00:02:00+00:00",
        "duration_s": 120.0,
        "inputs": {"images": "D:/data/demo"},
        "params": {"conf": 0.25, "model": "yolo11n.pt", "backend": "mock"},
        "steps": [
            {"id": "detect", "skill": "autolabel.yolo", "status": "succeeded", "duration_s": 3.2},
        ],
        "outputs": {},
        "warnings": [],
    }
    (run_dir / "run.json").write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")

    classes = run_dir / "steps" / "detect" / "out" / "labels" / "classes.txt"
    classes.write_text("crack\nerosion\n", encoding="utf-8")
    (run_dir / "steps" / "detect" / "out" / "labels" / "a.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n0 0.3 0.3 0.1 0.1\n1 0.7 0.7 0.2 0.2\n", encoding="utf-8")
    (run_dir / "steps" / "detect" / "out" / "preview" / "a.jpg").write_bytes(_jpg())

    (run_dir / "steps" / "train" / "out" / "metrics.json").write_text(json.dumps({
        "mAP50": 0.87, "mAP50_95": 0.61, "precision": 0.9, "recall": 0.85,
        "images": 8, "boxes": 16, "num_classes": 2, "backend": "mock",
        "base_model": "yolo11n.pt", "epochs": 100, "imgsz": 640,
    }), encoding="utf-8")

    (run_dir / "artifacts.jsonl").write_text(
        json.dumps({"path": "steps/train/out/best.pt", "kind": "model",
                    "size": 1234, "sha256": "a" * 64}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return run_dir


def _jpg(size=(160, 120)) -> bytes:
    import io

    buf = io.BytesIO()
    Image.new("RGB", size, (40, 60, 90)).save(buf, format="JPEG")
    return buf.getvalue()


def test_delivery_package_skill(home, tmp_path):
    run_dir = _fake_run(home)
    res = run_skill_direct(
        "log.delivery_package",
        inputs={"run": RUN_ID},
        params={"title": "演示交付包", "client": "示例客户", "note": "结论：通过"},
        workdir=tmp_path / "work",
        config=load_config(home=home.home),
        registry=SkillRegistry(),
    )
    html_path = res.outputs["html"].abs_path()
    assert html_path.is_file()
    text = html_path.read_text(encoding="utf-8")

    # 关键板块
    for token in ("关键结果", "类别定义", "训练配方", "执行步骤", "产物清单", "复现方式"):
        assert token in text, token
    # 数据正确
    assert "crack" in text and "erosion" in text
    assert "0.87" in text                      # mAP50
    assert "yolo11n.pt" in text                # 配方
    assert "va run demo-flow" in text          # 复现命令
    assert "data:image/" in text               # 内嵌图片
    # 摘要
    summary = res.outputs["summary"]
    assert summary["run_id"] == RUN_ID
    assert summary["classes"] == ["crack", "erosion"]
    assert summary["metrics"]["mAP50"] == pytest.approx(0.87)
    assert summary["images_embedded"] == 1
    assert summary["artifacts"] == 1
    assert "示例客户" in text
    assert run_dir.is_dir()


def test_delivery_escapes_and_redacts(home, tmp_path):
    """标题/说明里的 HTML 要转义；疑似密钥要脱敏。"""
    run_dir = _fake_run(home)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    run["error"] = "auth failed: api_key=sk-abcdefgh12345678"
    run["warnings"] = ["<script>alert(1)</script>"]
    (run_dir / "run.json").write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")

    res = run_skill_direct(
        "log.delivery_package",
        inputs={"run": RUN_ID},
        params={"title": "<b>x</b>", "note": "<img src=x onerror=alert(1)>"},
        workdir=tmp_path / "work2",
        config=load_config(home=home.home),
    )
    text = res.outputs["html"].abs_path().read_text(encoding="utf-8")
    assert "&lt;b&gt;" in text and "<b>x</b>" not in text
    assert "<img src=x" not in text
    assert "sk-abcdefgh12345678" not in text


def test_delivery_missing_run(home, tmp_path):
    with pytest.raises(FileNotFoundError):
        run_skill_direct(
            "log.delivery_package",
            inputs={"run": "no-such-run"},
            params={},
            workdir=tmp_path / "w",
            config=load_config(home=home.home),
        )


def test_deliverable_api(home):
    _fake_run(home)
    app = create_app(load_config(home=home.home))
    with TestClient(app) as c:
        # 未生成 -> 404
        assert c.get(f"/api/runs/{RUN_ID}/deliverable.html").status_code == 404

        res = c.post(f"/api/runs/{RUN_ID}/deliverable", json={
            "title": "接口交付包", "client": "客户 A", "note": "OK",
        })
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["ok"] is True
        assert body["url"].endswith("/deliverable.html")
        assert body["size"] > 1000

        got = c.get(body["url"])
        assert got.status_code == 200
        assert got.headers["content-type"].startswith("text/html")
        assert "接口交付包" in got.text
        assert "客户 A" in got.text
        # 文件落在运行目录里
        assert (Path(home.runs_dir) / RUN_ID / "deliverable" / "delivery.html").is_file()


def test_deliverable_api_missing_run(home):
    app = create_app(load_config(home=home.home))
    with TestClient(app) as c:
        res = c.post("/api/runs/ghost/deliverable", json={"title": "x"})
        assert res.status_code == 404
