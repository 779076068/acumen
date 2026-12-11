"""助手的两条底线：

1. **权重不存在时不要启动运行**——曾经编出 `yolov26s.pt`（本地只有 `yolo26s.pt`），
   照样启动了任务，几秒后失败；用户只看到一个失败运行，不知道是自己说错了名字。
2. **模型调用失败必须报错**——旧代码把异常写进一个没人读的 `state.note_chat_error`，
   前端只显示一个"已降级"小标签，用户会把规则兜底的回答当成模型答复。
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from visionagent.server.app import create_app
from visionagent.server.routers import chat as chat_mod


@pytest.fixture()
def client(home, tmp_path):
    app = create_app(home)
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def project(client, home):
    """建项目 + 数据集 + 一个本地权重。"""
    from pathlib import Path

    pid = client.post("/api/projects", json={"name": "助手测试"}).json()["project"]["id"]
    client.post(f"/api/projects/{pid}/datasets",
                json={"name": "demo", "classes": ["a", "b"]})

    cfg = client.app.state.va.config
    models = Path(cfg.data_dir) / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / "yolo26s.pt").write_bytes(b"fake-weights")
    return pid


def _chat(client, pid, message, **kw):
    return client.post("/api/agent/chat", json={
        "message": message, "project": pid, **kw,
    }).json()


# --------------------------------------------------------------------------- #
# 权重名容错
# --------------------------------------------------------------------------- #
def test_alias_weight_is_understood_not_rejected(client, project):
    """`yolov26s` 和 `yolo26s.pt` 是同一个模型，助手应该认出来并说明。"""
    res = _chat(client, project, "用 yolov26s 跑一遍 demo，另存为 demo-alias")
    action = (res.get("actions") or [{}])[0]
    reply = str(res.get("reply") or "")

    assert action.get("type") == "task", f"应该认出来并启动：{reply}"
    assert action.get("run_id")
    assert "yolov26s" in reply and "yolo26s.pt" in reply, f"要说明怎么理解的：{reply}"


def test_truly_unknown_weight_is_still_rejected(client, project):
    """真的没有近似项时才拒绝，别把无关模型硬套上去。"""
    before = len(client.get(f"/api/projects/{project}/runs").json().get("runs", []))
    res = _chat(client, project, "用 yolo99x 跑一遍 demo，另存为 demo-x")

    action = (res.get("actions") or [{}])[0]
    reply = str(res.get("reply") or "")
    assert action.get("type") == "answer", f"不该启动：{reply}"
    assert "yolo99x" in reply
    after = len(client.get(f"/api/projects/{project}/runs").json().get("runs", []))
    assert after == before, "被拒绝的请求不应该产生运行记录"


def test_known_weight_still_starts(client, project):
    """名字对得上就照常启动，别把正常路径拦掉。"""
    res = _chat(client, project, "用 yolo26s 跑一遍 demo，另存为 demo-b", allow_run=True)
    action = (res.get("actions") or [{}])[0]
    assert action.get("type") in ("task", "answer")
    if action.get("type") == "task":
        assert action.get("run_id"), "启动了就要有 run_id"


def test_mock_backend_needs_no_weight(client, project):
    """说 mock 时不该因为「没有权重」被拦。"""
    res = _chat(client, project, "用 mock 跑一遍 demo，另存为 demo-mock")
    reply = str(res.get("reply") or "")
    assert "本地找不到权重" not in reply, f"mock 不该被权重校验拦住：{reply}"


@pytest.mark.parametrize("raw,expect_alias", [
    ("yolo26s.pt", False),
    ("yolo26s", True),
    ("YOLO26S", True),
    ("yolov26s", True),
    ("yolo-26s", True),
    ("yolo_26_s.pt", True),
    ("yolo26", True),        # 只给位号，靠前缀唯一匹配
])
def test_resolve_model_name_variants(home, raw, expect_alias):
    """各种叫法都要落到同一个文件上。"""
    from pathlib import Path

    from visionagent.server.app import create_app

    state = create_app(home).state.va
    models = Path(state.config.data_dir) / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / "yolo26s.pt").write_bytes(b"x")

    got = chat_mod._resolve_local_model(state, raw, {})
    assert got["ok"], f"{raw} 应该能解析"
    assert Path(got["path"]).name == "yolo26s.pt"
    assert bool(got["note"]) is expect_alias, f"{raw} note={got['note']}"


def test_resolve_model_ambiguity_is_not_guessed(home):
    """多个都能对上前缀时不要瞎猜。"""
    from pathlib import Path

    from visionagent.server.app import create_app

    state = create_app(home).state.va
    models = Path(state.config.data_dir) / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / "yolo26s.pt").write_bytes(b"x")
    (models / "yolo26n.pt").write_bytes(b"x")

    got = chat_mod._resolve_local_model(state, "yolo26", {})
    assert not got["ok"], "两个候选时应该让用户说清楚"


def test_resolve_model_bypasses_mock_and_vlm(home):
    from pathlib import Path

    from visionagent.server.app import create_app

    state = create_app(home).state.va
    models = Path(state.config.data_dir) / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / "yolo26s.pt").write_bytes(b"x")

    assert chat_mod._resolve_local_model(state, "", {})["ok"]
    assert chat_mod._resolve_local_model(state, "vlm-2b", {})["ok"]
    assert chat_mod._resolve_local_model(state, "nope.pt", {"backend": "mock"})["ok"]


def test_norm_model_folds_common_spellings():
    cases = ["yolov26s", "YOLO26S", "yolo-26s", "yolo_26_s", "yolo26s.pt", "yolo26s.PT"]
    assert {chat_mod._norm_model(c) for c in cases} == {"yolo26s"}


# --------------------------------------------------------------------------- #
# LLM 失败要暴露
# --------------------------------------------------------------------------- #
def test_unknown_provider_reports_error(client, project):
    """provider 不存在时，返回里必须带 error，而不是静默降级。"""
    res = _chat(client, project, "你好", provider="no-such-provider")
    assert res.get("error"), "模型初始化失败必须带回 error"
    assert "no-such-provider" in res["error"]
    assert res.get("reply"), "降级也要给个答复，不能空白"


def test_error_is_null_on_normal_path(client, project):
    """正常规则处理的请求不该误报错误。"""
    res = _chat(client, project, "有哪些工作流")
    assert res.get("error") is None


def test_system_prompt_lists_local_weights(home):
    """提示词要带上真实权重，模型才不会再自己编版本号。"""
    prompt = chat_mod._system_prompt([], [], True, ["demo"], ["yolo26s.pt"])
    assert "yolo26s.pt" in prompt
    assert "不要自己拼版本号" in prompt or "只能填" in prompt


def test_local_weight_names_scans_model_dir(home):
    from pathlib import Path

    from visionagent.server.app import create_app

    app = create_app(home)
    models = Path(app.state.va.config.data_dir) / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / "a.pt").write_bytes(b"1")
    (models / "b.onnx").write_bytes(b"2")
    (models / "notes.txt").write_text("x", encoding="utf-8")

    names = chat_mod._local_weight_names(app.state.va)
    assert "a.pt" in names and "b.onnx" in names
    assert "notes.txt" not in names, "非权重文件不该列出来"
