"""reviewer / explain / agent.review skill 的离线测试（不联网、不用真实 VLM）。"""

from __future__ import annotations

import json

import pytest

from visionagent.agent.explain import explain_run, render_report
from visionagent.agent.reviewer import ReviewIssue, ReviewResult, review_labels
from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct
from visionagent.shared.labels import ClassMap, Detection, LabelStore


# --------------------------------------------------------------------------- #
# 构造标签集
# --------------------------------------------------------------------------- #
def _rich_store() -> LabelStore:
    """刻意构造出全部规则命中：低置信度、极小框、空图、缺类、失衡、重复、越界。"""
    cm = ClassMap(["cat", "dog", "forklift", "never_seen"])
    store = LabelStore(class_map=cm)

    # 前两张：低置信度（0.10）× 各 10 框
    for idx in range(2):
        dets = [
            Detection(0, (0.1 + 0.08 * j, 0.5, 0.05, 0.05), score=0.10)
            for j in range(10)
        ]
        store.add(f"low_{idx}", dets)

    # 后两张：高置信度 × 各 10 框（撑大总数，让 dog/forklift 占比 < 5%）
    for idx in range(2):
        dets = [
            Detection(0, (0.1 + 0.08 * j, 0.3, 0.05, 0.05), score=0.90)
            for j in range(10)
        ]
        store.add(f"high_{idx}", dets)

    # 特殊图：重复框 + 极小框 + 越界框 + 稀有类
    store.add(
        "special",
        [
            Detection(0, (0.4, 0.4, 0.2, 0.2), score=0.90),
            Detection(0, (0.4, 0.4, 0.2, 0.2), score=0.90),  # IoU=1 → duplicate
            Detection(1, (0.6, 0.6, 0.01, 0.01), score=0.90),  # 面积 1e-4 → tiny_box
            Detection(2, (0.7, 0.7, 0.05, 0.05), score=0.90),  # 稀有类 → class_imbalance
            Detection(0, (0.98, 0.5, 0.2, 0.2), score=0.90),  # 越界 → out_of_bounds
        ],
    )

    # 6 张空图 → 空图比例 > 30%
    for idx in range(6):
        store.add(f"empty_{idx}", [])
    return store


# --------------------------------------------------------------------------- #
# 规则审阅
# --------------------------------------------------------------------------- #
def test_review_rules_cover_expected_codes():
    store = _rich_store()
    result = review_labels(store)
    assert isinstance(result, ReviewResult)
    codes = {issue.code for issue in result.issues}
    expected = {
        "low_confidence",
        "tiny_box",
        "class_imbalance",
        "missing_class",
        "empty_image",
        "duplicate",
        "out_of_bounds",
    }
    assert expected <= codes, f"缺少规则命中：{expected - codes}"
    assert all(isinstance(issue, ReviewIssue) for issue in result.issues)
    assert result.by_severity["warning"] == len(
        [i for i in result.issues if i.severity == "warning"]
    )
    assert result.summary["images"] == 11
    assert result.summary["boxes"] == 45
    assert result.summary["missing_classes"] == ["never_seen"]
    assert result.summary["empty_images"] == 6
    assert result.suggestions
    assert len(result.suggestions) >= 3
    assert result.provider_used == ""
    assert result.sample_count == 0
    # 问题可序列化（skill 要落 JSON）
    payload = result.to_dict()
    json.dumps(payload, ensure_ascii=False)


def test_review_all_empty_is_error():
    store = LabelStore(class_map=ClassMap(["cat"]))
    for idx in range(3):
        store.add(f"img_{idx}", [])
    result = review_labels(store)
    errors = [issue for issue in result.issues if issue.severity == "error"]
    assert errors, "全部图片无框应至少有一条 error"
    assert any(issue.code == "empty_image" for issue in errors)
    assert any("全部" in issue.message for issue in errors)


def test_review_max_issues_truncates():
    result = review_labels(_rich_store(), max_issues=3)
    assert len(result.issues) <= 3
    assert result.summary["truncated"] is True


def test_review_image_mismatch(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for name in ("a.jpg", "orphan.jpg"):
        (images / name).write_bytes(b"\xff\xd8\xff")  # 仅用于列目录，不做解码
    store = LabelStore(class_map=ClassMap(["cat"]))
    store.add("a", [Detection(0, (0.5, 0.5, 0.2, 0.2), score=0.9)])
    store.add("ghost", [Detection(0, (0.5, 0.5, 0.2, 0.2), score=0.9)])
    result = review_labels(store, images_dir=images)
    codes = {issue.code for issue in result.issues}
    assert "image_mismatch" in codes
    assert result.summary["images_without_label"] == 1
    assert result.summary["labels_without_image"] == 1


def test_review_rejects_bad_params():
    from visionagent.kernel.errors import InvalidInputError

    store = LabelStore(class_map=ClassMap(["cat"]))
    with pytest.raises(InvalidInputError):
        review_labels(None)
    with pytest.raises(InvalidInputError):
        review_labels(store, conf_low=1.5)
    with pytest.raises(InvalidInputError):
        review_labels(store, tiny_area=0)


# --------------------------------------------------------------------------- #
# explain
# --------------------------------------------------------------------------- #
def _fake_run_dir(tmp_path, *, error_kind="missing_dependency") -> "object":
    run_dir = tmp_path / "runs" / "20260101-000000-demo-abcd"
    (run_dir / "steps" / "detect").mkdir(parents=True)
    run = {
        "run_id": run_dir.name,
        "workflow": "demo-flow",
        "status": "failed",
        "duration_s": 1.23,
        "inputs": {"images": "data/raw"},
        "steps": [
            {
                "id": "detect",
                "skill": "autolabel.yolo",
                "status": "failed",
                "attempts": 2,
                "error": "缺少依赖 `ultralytics`，请安装：pip install visionagent[vision]",
                "error_kind": error_kind,
            }
        ],
        "error": None,
    }
    (run_dir / "run.json").write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")
    state = {
        "id": "detect",
        "skill": "autolabel.yolo",
        "status": "failed",
        "attempts": 2,
        "error": "缺少依赖 `ultralytics`，请安装：pip install visionagent[vision]",
        "error_kind": error_kind,
        "duration_s": 0.9,
    }
    (run_dir / "steps" / "detect" / "state.json").write_text(
        json.dumps(state, ensure_ascii=False), encoding="utf-8"
    )
    events = [
        {"ts": "t0", "type": "run.started", "workflow": "demo-flow"},
        {"ts": "t1", "type": "step.started", "step_id": "detect"},
        {"ts": "t2", "type": "step.finished", "step_id": "detect", "status": "failed",
         "error": "缺少依赖 `ultralytics`", "error_kind": error_kind},
        {"ts": "t3", "type": "run.finished", "status": "failed",
         "steps": {"detect": "failed"}, "error": None},
    ]
    (run_dir / "events.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n", encoding="utf-8"
    )
    return run_dir


def test_explain_run_missing_dependency(tmp_path):
    run_dir = _fake_run_dir(tmp_path)
    result = explain_run(run_dir)
    assert "依赖" in result["root_cause"]
    assert "ultralytics" in result["root_cause"] or "ultralytics" in result["summary"]
    assert [s["id"] for s in result["failed_steps"]] == ["detect"]
    assert result["failed_steps"][0]["error_kind"] == "missing_dependency"
    assert len(result["suggestions"]) >= 3
    assert result["evidence"]
    assert any("state.json" in item["source"] for item in result["evidence"])
    # 报告渲染不崩
    report = render_report(run_dir, result)
    assert "运行诊断报告" in report and "detect" in report


@pytest.mark.parametrize(
    "kind,keyword",
    [
        ("invalid_input", "路径"),
        ("external_service", "密钥"),
        ("timeout", "timeout_s"),
        ("bad_class", "类别表"),
        ("expression", "表达式"),
    ],
)
def test_explain_run_rule_mapping(tmp_path, kind, keyword):
    run_dir = _fake_run_dir(tmp_path, error_kind=kind)
    result = explain_run(run_dir)
    joined = result["root_cause"] + " " + " ".join(result["suggestions"])
    assert keyword in joined


def test_explain_run_unknown_dir_does_not_raise(tmp_path):
    result = explain_run(tmp_path / "not-a-run")
    assert isinstance(result, dict)
    assert result["summary"]
    assert result["suggestions"]
    assert result["failed_steps"] == []


def test_explain_run_success_run(tmp_path):
    run_dir = tmp_path / "runs" / "ok"
    (run_dir / "steps" / "echo").mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps({"run_id": "ok", "workflow": "hello", "status": "succeeded",
                    "steps": [{"id": "echo", "skill": "core.echo", "status": "succeeded"}]},
                   ensure_ascii=False),
        encoding="utf-8",
    )
    (run_dir / "steps" / "echo" / "state.json").write_text(
        json.dumps({"id": "echo", "skill": "core.echo", "status": "succeeded"}), encoding="utf-8"
    )
    result = explain_run(run_dir)
    assert result["failed_steps"] == []
    assert "没有失败" in result["summary"]


# --------------------------------------------------------------------------- #
# agent.review skill 端到端（离线）
# --------------------------------------------------------------------------- #
def _write_yolo_labels(labels_dir):
    labels_dir.mkdir(parents=True, exist_ok=True)
    (labels_dir / "classes.txt").write_text("cat\ndog\n", encoding="utf-8")
    (labels_dir / "a.txt").write_text(
        "0 0.5 0.5 0.2 0.2 0.1000\n"
        "0 0.5 0.5 0.2 0.2 0.9000\n"
        "1 0.4 0.4 0.0100 0.0100 0.9000\n",
        encoding="utf-8",
    )
    (labels_dir / "b.txt").write_text("0 0.2 0.2 0.1 0.1 0.9000\n", encoding="utf-8")
    (labels_dir / "c.txt").write_text("", encoding="utf-8")  # 空图
    return labels_dir


@pytest.fixture()
def agent_registry() -> SkillRegistry:
    return SkillRegistry(packages=["visionagent.skills.core", "visionagent.skills.agent"])


def test_review_skill_end_to_end(tmp_path, agent_registry):
    labels_dir = _write_yolo_labels(tmp_path / "labels")
    result = run_skill_direct(
        "agent.review",
        inputs={"labels": str(labels_dir)},
        params={"conf_low": 0.35, "max_issues": 50},
        workdir=tmp_path / "work",
        registry=agent_registry,
    )
    issues = result.outputs["issues"]
    assert isinstance(issues, list) and issues
    assert {i["code"] for i in issues} >= {"low_confidence", "empty_image", "tiny_box"}
    assert result.outputs["summary"]["images"] == 3
    assert result.outputs["summary"]["boxes"] == 4
    assert isinstance(result.outputs["suggestions"], list)
    # 产物登记 + 文件真实存在
    json_artifacts = [a for a in result.artifacts if a.kind == "json"]
    assert json_artifacts
    for art in json_artifacts:
        assert art.abs_path().is_file()
        json.loads(art.abs_path().read_text(encoding="utf-8"))
    assert "审阅" in result.message


def test_plan_skill_offline_degrades(tmp_path, agent_registry):
    """无 LLM 时 agent.plan 必须走模板降级并说明，而不是抛异常。"""
    from visionagent.kernel.config import load_config

    # 用空 home 的配置，保证是"没有可用 provider"的离线场景（不受本机 config/local.yaml 影响）
    offline = load_config(home=tmp_path / "offline-home")
    result = run_skill_direct(
        "agent.plan",
        inputs={"text": "用 YOLO 给图片打预标注，然后做体检报告"},
        params={"max_attempts": 2},
        workdir=tmp_path / "work",
        registry=agent_registry,
        config=offline,
    )
    assert result.outputs["used_fallback"] is True
    assert "降级" in result.message
    assert "workflow" in result.outputs  # 允许 None（模板未匹配到 skill 时）


def test_explain_skill_end_to_end(tmp_path, agent_registry):
    from visionagent.kernel.config import load_config

    run_dir = _fake_run_dir(tmp_path)
    result = run_skill_direct(
        "agent.explain",
        inputs={"run_dir": str(run_dir)},
        params={"max_events": 50},
        workdir=tmp_path / "work",
        registry=agent_registry,
        # 固定用离线配置，避免本机真实 provider 参与（断言的是规则归因）
        config=load_config(home=tmp_path / "offline-home"),
    )
    explanation = result.outputs["explanation"]
    assert "依赖" in explanation["root_cause"]
    assert explanation["failed_steps"]
    report = result.outputs["report"]
    assert report is not None and report.kind == "report"
    text = report.abs_path().read_text(encoding="utf-8")
    assert "运行诊断报告" in text and "detect" in text
    assert "诊断" in result.message
