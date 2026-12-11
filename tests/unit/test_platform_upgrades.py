"""本次平台调研补全与更新的自动化回归单测（安全/引擎/Agent/算法/新技能）。"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from visionagent.agent.llm import extract_json
from visionagent.agent.prompts import planner_prompt
from visionagent.kernel.config import load_config
from visionagent.kernel.context import SkillContext
from visionagent.kernel.errors import ArtifactError, ExpressionError
from visionagent.kernel.expr import evaluate
from visionagent.kernel.log import EventLogger
from visionagent.kernel.registry import SkillRegistry
from visionagent.server.app import create_app
from visionagent.server.dataset_merge import MergeSource, merge_datasets
from visionagent.server.workflow_persist import _candidate_names
from visionagent.shared.geometry import weighted_boxes_fusion
from visionagent.shared.labels import ClassMap, Detection, LabelStore, save_yolo
from visionagent.skills.autolabel_vlm.parser import parse_response
from visionagent.skills.autolabel_yolo.detector import normalize_names
from visionagent.skills.eval.metrics import evaluate_store
from visionagent.workflow.executor import WorkflowRunner

ROOT = Path(__file__).resolve().parents[2]
HELLO = ROOT / "config" / "workflows" / "hello.yaml"


def _make_img(path: Path, size=(128, 128), color=(30, 80, 140), rect=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, color)
    if rect is not None:
        ImageDraw.Draw(im).rectangle(rect, fill=(240, 200, 40))
    im.save(path)
    return path


# --------------------------------------------------------------------------- #
# 1. 安全与服务端修复
# --------------------------------------------------------------------------- #
def test_sensitive_config_blocked_from_files_api(home):
    (home.home / "config").mkdir(parents=True, exist_ok=True)
    (home.home / "config" / "local.yaml").write_text("api_key: sk-secret\n", encoding="utf-8")
    (home.home / "config" / "session_secret").write_text("deadbeef", encoding="utf-8")
    app = create_app(home)
    with TestClient(app) as client:
        r1 = client.get("/api/files", params={"root": "home", "path": "config/local.yaml"})
        r2 = client.get("/api/files", params={"root": "home", "path": "config/session_secret"})
        r3 = client.get("/api/fs", params={"root": "home", "path": ""})
        assert r1.status_code == 403
        assert r2.status_code == 403
        assert r3.status_code == 200
        dir_names = [d["name"] for d in r3.json()["dirs"]]
        assert "config" not in dir_names


def test_trash_path_traversal_rejected(home):
    app = create_app(home)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "p1"}).json()["project"]["id"]
        r1 = client.post(f"/api/projects/{pid}/trash/..%2Fdatasets/restore")
        r2 = client.delete(f"/api/projects/{pid}/trash/..%2Fdatasets")
        assert r1.status_code in (400, 404)
        assert r2.status_code in (400, 404)
        # 直接调用 Store 也必须拒绝越界名称
        with pytest.raises(ValueError):
            app.state.va.projects.purge_trash(pid, "../datasets")
        with pytest.raises(ValueError):
            app.state.va.projects.restore_trash(pid, "dataset__../evil__20261210-000000")


def test_vlm_endpoint_requires_admin(tmp_path):
    cfg = load_config(home=tmp_path)
    cfg.auth_enabled = True
    app = create_app(cfg)
    app.state.va.users.create("op1", "secret123", role="operator")
    with TestClient(app) as client:
        login = client.post("/api/auth/login", json={"username": "op1", "password": "secret123"})
        assert login.status_code == 200
        res = client.put("/api/vlm", json={"api_key": "ul_evil", "endpoint": "http://127.0.0.1:9999"})
        assert res.status_code == 403


def test_expr_dos_hardening():
    with pytest.raises(ExpressionError):
        evaluate("'a' * 1000000", {})
    with pytest.raises(ExpressionError):
        evaluate("(10000000) ** 2", {})
    with pytest.raises(ExpressionError):
        evaluate("'%s' % 'abc'", {})


def test_context_save_text_blocks_escape_before_write(home):
    run_dir = home.runs_dir / "r-sec"
    logger = EventLogger(run_dir, "r-sec")
    ctx = SkillContext("r-sec", run_dir, home, logger, step_id="s1")
    with pytest.raises(ArtifactError):
        ctx.save_text("../../../escaped.txt", "boom")
    assert not (run_dir / "escaped.txt").exists()


def test_workflow_persist_long_name_truncated():
    cands = _candidate_names("wf-very-long-generated-workflow-name-with-many-steps-split-train-eval-export")
    assert cands
    assert all(len(c) <= 41 for c in cands)


def test_dataset_merge_supports_nested_splits(tmp_path):
    s1 = tmp_path / "ds1"
    s2 = tmp_path / "ds2"
    s1.mkdir(parents=True, exist_ok=True)
    s2.mkdir(parents=True, exist_ok=True)
    (s1 / "classes.txt").write_text("cat\n", encoding="utf-8")
    (s2 / "classes.txt").write_text("dog\n", encoding="utf-8")
    _make_img(s1 / "images" / "train" / "a.jpg")
    _make_img(s1 / "images" / "val" / "b.jpg")
    (s1 / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (s1 / "labels" / "val").mkdir(parents=True, exist_ok=True)
    (s1 / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (s1 / "labels" / "val" / "b.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    _make_img(s2 / "images" / "c.jpg")
    (s2 / "labels").mkdir(parents=True, exist_ok=True)
    (s2 / "labels" / "c.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    out = tmp_path / "merged"
    stats = merge_datasets([MergeSource("ds1", s1), MergeSource("ds2", s2)], out, name="merged")
    assert stats["images"] == 3
    assert stats["labeled"] == 3
    assert stats["classes"] == ["cat", "dog"]


def test_rerun_allows_non_path_string_inputs_and_sse_stream(home):
    shutil.copy(HELLO, home.workflows_dir / "hello.yaml")
    app = create_app(home)
    with TestClient(app) as client:
        r = client.post("/api/runs", json={"workflow": "hello", "inputs": {"name": "世界"}})
        assert r.status_code == 200
        rid = r.json()["run_id"]
        for _ in range(50):
            if client.get(f"/api/runs/{rid}").json()["status"] not in ("pending", "running"):
                break
            time.sleep(0.05)

        # 非路径文本输入（name="世界"）再运行不能被误判为“路径不存在”
        rr = client.post(f"/api/runs/{rid}/rerun")
        assert rr.status_code == 200, rr.text

        # SSE 流式端点可消费历史事件并以 event: done 结束
        with client.stream("GET", f"/api/runs/{rid}/stream?since=0") as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            body = "".join(resp.iter_text())
            assert "event: message" in body
            assert "event: done" in body


def test_chat_allow_run_false_and_review_action(home):
    shutil.copy(HELLO, home.workflows_dir / "hello.yaml")
    app = create_app(home)
    with TestClient(app) as client:
        # allow_run=False 必须拦住 run 动作
        blocked = client.post("/api/agent/chat", json={"message": "跑 hello 工作流", "allow_run": False})
        assert blocked.status_code == 200
        assert blocked.json()["actions"][0]["type"] == "answer"

        # review 动作接入项目数据集审阅
        pid = client.post("/api/projects", json={"name": "revp"}).json()["project"]["id"]
        ds_dir = home.projects_dir / pid / "datasets" / "demo-ds"
        (ds_dir / "images").mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels").mkdir(parents=True, exist_ok=True)
        (ds_dir / "classes.txt").write_text("bolt\n", encoding="utf-8")
        _make_img(ds_dir / "images" / "im1.jpg")
        (ds_dir / "labels" / "im1.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        rev = client.post("/api/agent/chat", json={"message": "审阅数据集 demo-ds", "project": pid})
        assert rev.status_code == 200
        act = rev.json()["actions"][0]
        assert act["type"] == "review"
        assert act["data"]["dataset"] == "demo-ds"


# --------------------------------------------------------------------------- #
# 2. 工作流引擎与 Agent 修复
# --------------------------------------------------------------------------- #
def test_resume_recomputes_when_params_change(runner, make_spec):
    spec = make_spec(
        [{"id": "a", "skill": "core.echo", "with": {"value": "${params.v}"}}],
        params={"v": "old"},
    )
    first = runner.run(spec, run_id="resume-hash-test", params={"v": "old"})
    assert first.steps[0].outputs["value"] == "old"

    same = runner.run(spec, run_id="resume-hash-test", resume=True, params={"v": "old"})
    assert same.steps[0].status == "cached"

    changed = runner.run(spec, run_id="resume-hash-test", resume=True, params={"v": "new"})
    assert changed.steps[0].status == "succeeded"
    assert changed.steps[0].outputs["value"] == "new"


def test_fail_fast_stops_independent_steps(runner, make_spec):
    spec = make_spec(
        [
            {"id": "bad", "skill": "core.echo", "with": {"value": 1}, "params": {"fail_times": 5}},
            {"id": "indep", "skill": "core.echo", "with": {"value": 2}},
        ],
        execution={"mode": "sequential", "fail_fast": True},
    )
    res = runner.run(spec)
    assert res.status == "failed"
    by_id = {s.id: s.status for s in res.steps}
    assert by_id["bad"] == "failed"
    assert by_id["indep"] == "blocked"


def test_continue_on_error_returns_partial_and_resolves_outputs(runner, make_spec):
    spec = make_spec(
        [
            {"id": "bad", "skill": "core.echo", "with": {"value": 1}, "params": {"fail_times": 5}, "continue_on_error": True},
            {"id": "ok", "skill": "core.echo", "with": {"value": "done"}, "needs": ["bad"]},
        ],
        outputs={"final": "${steps.ok.outputs.value}"},
    )
    res = runner.run(spec)
    assert res.status == "partial"
    assert res.outputs["final"] == "done"


def test_env_scope_redacts_secrets(runner, make_spec, monkeypatch):
    monkeypatch.setenv("VA_TEST_SECRET_KEY", "super-secret")
    spec = make_spec([{"id": "a", "skill": "core.echo", "with": {"value": "${'VA_TEST_SECRET_KEY' in env}"}}])
    res = runner.run(spec)
    assert res.steps[0].outputs["value"] is False


def test_extract_json_handles_leading_braces_and_planner_prompt_previous_yaml():
    text = "说明 {此处不是json}，结果如下：\n```json\n{\"reply\": \"ok\", \"action\": {\"type\": \"status\"}}\n```"
    parsed = extract_json(text)
    assert parsed["reply"] == "ok"

    p = planner_prompt("预标注", "catalog", "dsl", feedback=["缺少 inputs"], previous_yaml="apiVersion: visionagent/v1\nname: old")
    assert "上一轮生成的 YAML" in p
    assert "name: old" in p


# --------------------------------------------------------------------------- #
# 3. 算法修复与新增视觉技能
# --------------------------------------------------------------------------- #
def test_eval_honors_iou_threshold_class_alignment_scale_and_tide():
    gt = LabelStore(class_map=ClassMap(["screw", "crack"]))
    gt.add("im1", [Detection(0, (0.5, 0.5, 0.2, 0.2))], width=1000, height=1000)

    # pred 类别顺序相反（crack=0, screw=1），且框略有偏移（IoU 约 0.60）
    pred = LabelStore(class_map=ClassMap(["crack", "screw"]))
    pred.add("im1", [Detection(1, (0.55, 0.5, 0.2, 0.2), score=0.9, class_name="screw")], width=1000, height=1000)

    r50 = evaluate_store(gt, pred, iou_threshold=0.5)
    r85 = evaluate_store(gt, pred, iou_threshold=0.85)
    assert r50["f1"] > 0.9
    assert r85["f1"] == 0.0
    assert r50["scale_ap"]["large"] == 1.0
    assert r85["error_breakdown"]["loc"] == 1


def test_wbf_and_merge_wbf_strategy(tmp_path):
    fused = weighted_boxes_fusion([
        [(0, (0.50, 0.50, 0.20, 0.20), 0.9)],
        [(0, (0.52, 0.50, 0.20, 0.20), 0.7)],
    ], iou_threshold=0.5)
    assert len(fused) == 1
    assert fused[0][3] == 2  # 双源共识
    assert 0.50 < fused[0][1][0] < 0.52

    reg = SkillRegistry()
    reg.discover()
    s1 = LabelStore(class_map=ClassMap(["cat"]))
    s1.add("im1", [Detection(0, (0.5, 0.5, 0.2, 0.2), score=0.9)])
    s2 = LabelStore(class_map=ClassMap(["cat"]))
    s2.add("im1", [Detection(0, (0.51, 0.5, 0.2, 0.2), score=0.8)])
    d1, d2 = tmp_path / "l1", tmp_path / "l2"
    save_yolo(s1, d1, include_score=True)
    save_yolo(s2, d2, include_score=True)

    from visionagent.kernel.runner import run_skill_direct

    res = run_skill_direct(
        "label.merge",
        inputs={"primary": str(d1), "secondary": str(d2)},
        params={"strategy": "wbf", "dedupe_iou": 0.5},
        workdir=tmp_path / "out",
        registry=reg,
    )
    assert res.outputs["summary"]["consensus_boxes"] == 1


def test_vlm_parser_fixes_and_yolo_detector_fixes():
    cm = ClassMap(["cat"])
    # dedupe_iou=0.0 不应清空不重叠的框；百分数置信度应解析为 0.85；0-1000 网格可解析
    payload = {
        "objects": [
            {"label": "cat", "bbox_2d": [100, 100, 300, 300], "confidence": "85%"},
            {"label": "cat", "bbox_2d": [600, 600, 800, 800], "confidence": 90},
        ]
    }
    out = parse_response(payload, cm, image_size=None, dedupe_iou=0.0)
    assert len(out.detections) == 2
    assert abs((out.detections[0].score or 0) - 0.9) < 1e-4
    assert abs((out.detections[1].score or 0) - 0.85) < 1e-4

    # 轻微越界归一化框 [0.5, 0.5, 1.02, 0.8] 不再被误除像素宽高压成 0
    out2 = parse_response({"objects": [{"label": "cat", "bbox": [0.5, 0.5, 1.02, 0.8]}]}, cm, image_size=(1000, 1000))
    assert len(out2.detections) == 1
    assert out2.detections[0].xywh[2] > 0.9

    # normalize_names 支持字符串 key
    assert normalize_names({"0": "screw", "2": "nut"}) == ["screw", "class_1", "nut"]


def test_dataset_dedupe_and_active_sample_and_yolo_tiling(tmp_path):
    reg = SkillRegistry()
    reg.discover()
    from visionagent.kernel.runner import run_skill_direct

    imgs = tmp_path / "imgs"
    # 两张几乎完全相同的图 + 一张截然不同的图
    _make_img(imgs / "a1.jpg", size=(256, 256), color=(20, 20, 20), rect=[20, 20, 120, 120])
    _make_img(imgs / "a2.jpg", size=(256, 256), color=(21, 20, 20), rect=[20, 20, 120, 120])
    _make_img(imgs / "b1.jpg", size=(256, 256), color=(220, 220, 220), rect=[140, 140, 240, 240])

    # 1) dataset.dedupe
    dedupe_res = run_skill_direct(
        "dataset.dedupe",
        inputs={"images": str(imgs)},
        params={"max_hamming": 6, "copy_unique": True},
        workdir=tmp_path / "dedupe_out",
        registry=reg,
    )
    assert dedupe_res.outputs["summary"]["duplicate_images"] >= 1
    assert dedupe_res.outputs["summary"]["unique_images"] == 2

    # 2) autolabel.yolo 切片推理（tile=128，mock 模式）
    tile_res = run_skill_direct(
        "autolabel.yolo",
        inputs={"images": str(imgs)},
        params={"backend": "mock", "tile": 128, "conf": 0.55, "save_preview": False},
        workdir=tmp_path / "tile_out",
        registry=reg,
    )
    assert tile_res.outputs["summary"]["boxes"] > 0
    assert tile_res.outputs["summary"]["low_conf_threshold"] > 0.55

    # 3) dataset.active_sample
    pred_dir = tmp_path / "pred"
    ps = LabelStore(class_map=ClassMap(["rare", "common"]))
    ps.add("a1", [Detection(1, (0.5, 0.5, 0.2, 0.2), score=0.95)])
    ps.add("a2", [Detection(1, (0.5, 0.5, 0.2, 0.2), score=0.35)])
    ps.add("b1", [Detection(0, (0.5, 0.5, 0.2, 0.2), score=0.40)])
    save_yolo(ps, pred_dir, include_score=True)

    act_res = run_skill_direct(
        "dataset.active_sample",
        inputs={"pred": str(pred_dir), "images": str(imgs)},
        params={"top_k": 2, "diversity_hamming": 6},
        workdir=tmp_path / "active_out",
        registry=reg,
    )
    selected = act_res.outputs["selected"]
    assert len(selected) == 2
    # b1 含稀有类且低置信度，应排第一；a2 与 a1 近重复，选完 b1 与 a2 后会过滤相似帧
    assert selected[0]["image"] == "b1"
