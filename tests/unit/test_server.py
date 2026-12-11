"""Web 控制台 API 测试：离线、不监听端口（TestClient + ASGI）。"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from visionagent.kernel.config import load_config
from visionagent.server.app import create_app

ROOT = Path(__file__).resolve().parents[2]
HELLO = ROOT / "config" / "workflows" / "hello.yaml"
TERMINAL = ("succeeded", "failed", "cancelled", "partial")


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture()
def app(home):
    shutil.copy(HELLO, home.workflows_dir / "hello.yaml")
    (home.data_dir).mkdir(parents=True, exist_ok=True)
    return create_app(home)


@pytest.fixture()
def client(app):
    with TestClient(app) as c:
        yield c


def _write_workflow(home, name: str, text: str) -> Path:
    path = home.workflows_dir / f"{name}.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _wait_terminal(client: TestClient, run_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    last: dict | None = None
    while time.time() < deadline:
        res = client.get(f"/api/runs/{run_id}")
        assert res.status_code == 200, res.text
        last = res.json()
        if last["status"] in TERMINAL:
            return last
        time.sleep(0.05)
    raise AssertionError(f"运行未在 {timeout}s 内结束：{last}")


# --------------------------------------------------------------------------- #
# 健康检查 / 静态页
# --------------------------------------------------------------------------- #
def test_health(client, home):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["version"]
    assert Path(body["runs_dir"]) == Path(home.runs_dir)
    assert isinstance(body["skills"], int)


def test_index_and_static(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "Acumen" in res.text
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


# --------------------------------------------------------------------------- #
# Skill 目录
# --------------------------------------------------------------------------- #
def test_skills_catalog_and_detail(client):
    res = client.get("/api/skills")
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == len(body["skills"])
    ids = {s["id"] for s in body["skills"]}
    assert {"core.echo", "core.save_text"} <= ids
    assert "load_errors" in body
    echo = next(s for s in body["skills"] if s["id"] == "core.echo")
    assert echo["params_schema"]["properties"]
    assert echo["available"] is True

    detail = client.get("/api/skills/core.echo")
    assert detail.status_code == 200
    data = detail.json()
    assert data["id"] == "core.echo"
    assert "params_schema" in data
    assert "example_params" in data
    assert set(data["inputs"]) == {"value"}

    missing = client.get("/api/skills/no.such_skill")
    assert missing.status_code == 404
    assert "no.such_skill" in missing.json()["message"]


def test_skill_load_error_is_tolerated(home, monkeypatch):
    """某个 skill 模块 import 失败时：/api/skills 仍 200 且带 load_errors。"""
    import importlib

    import visionagent.kernel.registry as registry_mod

    real_import = importlib.import_module

    def fake_import(name, *args, **kwargs):
        if name == "visionagent.skills.core.demo":
            raise ImportError("模拟缺少可选依赖 cv2")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(registry_mod.importlib, "import_module", fake_import)
    app = create_app(home)
    with TestClient(app) as client:
        res = client.get("/api/skills")
        assert res.status_code == 200
        body = res.json()
        errors = body["load_errors"]
        assert any("demo" in e["package"] for e in errors)
        assert any("模拟缺少可选依赖" in e["error"] for e in errors)
        # 加载错误不应带 traceback（避免泄露服务端绝对路径）
        assert all("traceback" not in e for e in errors)


# --------------------------------------------------------------------------- #
# 工作流目录
# --------------------------------------------------------------------------- #
def test_workflows_list_and_detail(client, home):
    _write_workflow(home, "broken", "name: broken\nsteps: [\n")  # 故意写坏
    res = client.get("/api/workflows")
    assert res.status_code == 200
    items = {w["name"]: w for w in res.json()["workflows"]}
    assert "hello" in items and items["hello"]["valid"] is True
    assert items["hello"]["steps"] >= 1
    assert "broken" in items
    assert items["broken"]["valid"] is False
    assert items["broken"]["error"]

    detail = client.get("/api/workflows/hello")
    assert detail.status_code == 200
    body = detail.json()
    assert "apiVersion" in body["yaml"]
    assert body["valid"] is True
    assert body["spec"]["name"] == "hello"
    assert "name" in body["spec"]["inputs"]
    assert body["spec"]["steps"]
    assert "file" in body["spec"]["outputs"]

    assert client.get("/api/workflows/nope").status_code == 404


# --------------------------------------------------------------------------- #
# 运行：hello 闭环 + 事件 + 产物 + 文件下载
# --------------------------------------------------------------------------- #
def test_run_hello_events_artifacts_and_files(client, home):
    res = client.post("/api/runs", json={"workflow": "hello", "inputs": {"name": "测试对象"}})
    assert res.status_code == 200, res.text
    run_id = res.json()["run_id"]

    detail = _wait_terminal(client, run_id)
    assert detail["status"] == "succeeded", detail
    assert "file" in detail["outputs"]
    artifact = detail["outputs"]["file"]
    assert isinstance(artifact, dict)
    assert artifact["url"].startswith("/api/files?path=")
    # 不把运行目录的绝对路径暴露给前端
    assert str(home.home) not in json.dumps(detail, ensure_ascii=False)
    assert str(home.runs_dir) not in json.dumps(detail, ensure_ascii=False)

    events = client.get(f"/api/runs/{run_id}/events?since=0&timeout_s=0")
    assert events.status_code == 200
    types = [e["type"] for e in events.json()["events"]]
    assert "step.finished" in types
    assert "run.finished" in types
    last_seq = events.json()["last_seq"]
    assert last_seq >= 1
    again = client.get(f"/api/runs/{run_id}/events?since={last_seq}&timeout_s=0").json()
    assert again["events"] == []

    arts = client.get(f"/api/runs/{run_id}/artifacts")
    assert arts.status_code == 200
    body = arts.json()
    assert body["count"] >= 1
    art = next(a for a in body["artifacts"] if a["kind"] == "file")
    for key in ("kind", "path", "size", "sha256", "meta", "url"):
        assert key in art
    assert not Path(art["path"]).is_absolute()

    served = client.get(art["url"])
    assert served.status_code == 200
    assert "工作流引擎已跑通" in served.text
    assert "attachment" in served.headers.get("content-disposition", "")

    # 事件里也不应出现 run 目录的绝对路径
    assert str(home.runs_dir) not in json.dumps(events.json()["events"], ensure_ascii=False)

    listed = client.get("/api/runs?limit=10").json()
    assert listed["runs"][0]["run_id"] == run_id
    assert listed["runs"][0]["status"] == "succeeded"


# --------------------------------------------------------------------------- #
# 参数校验 → 400 且中文提示含字段名
# --------------------------------------------------------------------------- #
def test_run_validation_errors(client, home):
    res = client.post("/api/runs", json={"workflow": "hello", "inputs": {"nope": 1}})
    assert res.status_code == 400
    body = res.json()
    assert "nope" in body["message"]
    assert body["detail"] == body["message"]

    _write_workflow(home, "need-input", """
apiVersion: visionagent/v1
name: need-input
inputs:
  images: {type: image_dir, required: true}
steps:
  - id: echo
    skill: core.echo
    with: {value: "${inputs.images}"}
outputs:
  value: "${steps.echo.outputs.value}"
""")
    res = client.post("/api/runs", json={"workflow": "need-input"})
    assert res.status_code == 400
    assert "images" in res.json()["message"]

    res = client.post("/api/runs", json={"workflow": "hello", "params": {"write_file": "不是布尔"}})
    assert res.status_code == 400
    assert "write_file" in res.json()["message"]

    res = client.post("/api/runs", json={"workflow": "hello", "params": {"unknown_param": 1}})
    assert res.status_code == 400
    assert "unknown_param" in res.json()["message"]

    assert client.post("/api/runs", json={"workflow": "no-such-flow"}).status_code == 404


def test_inline_yaml_run(client):
    yaml_text = """
apiVersion: visionagent/v1
name: inline-demo
inputs: {}
steps:
  - id: hello
    skill: core.echo
    with: {value: "inline"}
outputs:
  value: "${steps.hello.outputs.value}"
"""
    res = client.post("/api/runs", json={"workflow": yaml_text})
    assert res.status_code == 200, res.text
    detail = _wait_terminal(client, res.json()["run_id"])
    assert detail["status"] == "succeeded"
    assert detail["outputs"]["value"] == "inline"


# --------------------------------------------------------------------------- #
# 路径穿越防护
# --------------------------------------------------------------------------- #
def test_file_path_traversal_blocked(client, home):
    bad_paths = [
        "../../Windows/win.ini",
        "..\\..\\Windows\\win.ini",
        "C:\\Windows\\win.ini",
        "C:Windows\\win.ini",
        "//server/share/secret.txt",
        "\\\\server\\share\\secret.txt",
        "data/../../../etc/passwd",
    ]
    for bad in bad_paths:
        res = client.get("/api/files", params={"path": bad})
        assert res.status_code in (400, 403, 404), f"{bad} → {res.status_code}"
        assert res.status_code != 200
        assert b"[extensions]" not in res.content
        assert b"for 16-bit app support" not in res.content

    fs = client.get("/api/fs", params={"path": "../.."})
    assert fs.status_code == 403


def test_file_allowed_roots_and_absolute(client, home):
    note = home.data_dir / "note.txt"
    note.write_text("允许根内的素材", encoding="utf-8")
    rel = client.get("/api/files", params={"path": "note.txt", "root": "data"})
    assert rel.status_code == 200
    assert "允许根内的素材" in rel.text

    absolute = client.get("/api/files", params={"path": str(note)})
    assert absolute.status_code == 200

    outside = client.get("/api/files", params={"path": str(home.home.parent / "outside.txt")})
    assert outside.status_code in (403, 404)

    fs = client.get("/api/fs")
    assert fs.status_code == 200
    listing = fs.json()
    assert listing["root"] == "data"
    assert "images" in listing
    assert listing["image_count"] == 0


def test_file_symlink_escape_blocked(client, home):
    note = home.data_dir / "note2.txt"
    note.write_text("x", encoding="utf-8")
    link = home.data_dir / "link.txt"
    try:
        link.symlink_to(note)
    except (OSError, NotImplementedError):
        pytest.skip("当前环境不允许创建符号链接")
    res = client.get("/api/files", params={"path": "link.txt", "root": "data"})
    assert res.status_code == 403


# --------------------------------------------------------------------------- #
# 取消 / 删除 / 409 语义
# --------------------------------------------------------------------------- #
def test_cancel_and_delete(client, home):
    _write_workflow(home, "slow-test", """
apiVersion: visionagent/v1
name: slow-test
inputs: {}
params: {delay_s: 2.0}
steps:
  - id: wait
    skill: core.echo
    with: {value: "hi"}
    params: {sleep_s: "${params.delay_s}"}
  - id: after
    skill: core.echo
    with: {value: "done"}
outputs:
  after: "${steps.after.outputs.value}"
""")
    res = client.post("/api/runs", json={"workflow": "slow-test"})
    assert res.status_code == 200, res.text
    run_id = res.json()["run_id"]
    time.sleep(0.35)

    cancelled = client.post(f"/api/runs/{run_id}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] in ("cancelling", "cancelled")

    final = _wait_terminal(client, run_id, timeout=15)
    assert final["status"] == "cancelled", final
    assert any(s["status"] == "cancelled" for s in final["steps"])

    again = client.post(f"/api/runs/{run_id}/cancel")
    assert again.status_code == 409

    no_confirm = client.delete(f"/api/runs/{run_id}")
    assert no_confirm.status_code == 400
    assert "confirm" in no_confirm.json()["message"]

    deleted = client.delete(f"/api/runs/{run_id}", params={"confirm": run_id})
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert client.get(f"/api/runs/{run_id}").status_code == 404
    assert client.delete(f"/api/runs/{run_id}", params={"confirm": run_id}).status_code == 404


def test_cancel_finished_run_returns_409(client):
    res = client.post("/api/runs", json={"workflow": "hello"})
    run_id = res.json()["run_id"]
    _wait_terminal(client, run_id)
    cancel = client.post(f"/api/runs/{run_id}/cancel")
    assert cancel.status_code == 409


def test_duplicate_run_id_conflict(client):
    res = client.post("/api/runs", json={"workflow": "hello", "run_id": "fixed-run-001"})
    assert res.status_code == 200
    _wait_terminal(client, "fixed-run-001")
    dup = client.post("/api/runs", json={"workflow": "hello", "run_id": "fixed-run-001"})
    assert dup.status_code == 409


# --------------------------------------------------------------------------- #
# Provider / Agent 降级
# --------------------------------------------------------------------------- #
def test_providers_do_not_leak_keys(client):
    res = client.get("/api/providers")
    assert res.status_code == 200
    body = res.json()
    assert body["providers"]
    default = next(p for p in body["providers"] if p["default"])
    assert default["name"] == "mock"
    assert isinstance(default["has_key"], bool)
    dump = json.dumps(body, ensure_ascii=False)
    assert "sk-" not in dump

    tested = client.post("/api/providers/test", json={"name": "mock"})
    assert tested.status_code == 200
    assert tested.json()["ok"] is True


def test_agent_plan_degrades_gracefully(client):
    res = client.post("/api/agent/plan", json={"text": "扫描图片目录并做 YOLO 预标注"})
    assert res.status_code in (200, 501)
    body = res.json()
    if res.status_code == 501:
        assert "agent" in body["message"]
    else:
        assert "plan" in body

    empty = client.post("/api/agent/plan", json={"text": "   "})
    assert empty.status_code == 400
