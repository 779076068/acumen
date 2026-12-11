"""模型的 pipeline 意图不能被丢掉。

背景：规则只认规范说法（"用 yolo26s 对 X 训练 10 个 epoch"）。用户说
"帮我训个模型，数据用 mask-demo" 这种，规则排不出流程，理解全在模型这边。
旧代码遇到"模型说 pipeline、规则没排出管线"就直接把动作置空，
用户只看到一句"我可以帮你跑工作流…" —— 明明听懂了却不办。

现在改成：交给 planner 生成 YAML，编译校验通过后给一份可运行的草案。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from visionagent.server.app import create_app

DRAFT_YAML = """apiVersion: visionagent/v1
kind: Workflow
name: draft-by-planner
title: 训练草案
inputs:
  dataset:
    type: dataset
    required: true
steps:
  - id: train
    skill: train.yolo
    with:
      dataset: ${inputs.dataset}
"""


@pytest.fixture()
def client(home):
    app = create_app(home)
    cfg = app.state.va.config
    # 把默认 provider 换成一个"刚才说了 pipeline"的假模型
    cfg.providers["fakegui"] = type(cfg.provider("mock"))(
        name="fakegui",
        kind="mock",
        base_url="",
        model="fake",
        vision_model=None,
        api_key_env="",
        temperature=0,
        max_tokens=512,
        timeout_s=10,
        max_retries=0,
        extra={"mock_text": json.dumps({
            "reply": "好，帮你编排一条训练流程（草案）。",
            "action": {"type": "pipeline"},
        }, ensure_ascii=False)},
    )
    cfg.default_provider = "fakegui"
    with TestClient(app) as c:
        yield c


def _project(client) -> str:
    pid = client.post("/api/projects", json={"name": "口语测试"}).json()["project"]["id"]
    client.post(f"/api/projects/{pid}/datasets", json={"name": "demo", "classes": ["a"]})
    return pid


def test_model_pipeline_without_rule_plan_becomes_draft(client, monkeypatch):
    pid = _project(client)

    # planner 本身由 test_agent_planner 覆盖；这里只验证"被叫到了、结果被用上了"
    calls: list[str] = []
    from visionagent.agent import planner as planner_mod
    from visionagent.workflow.spec import parse_workflow
    import yaml

    def fake_plan(text, **kw):
        calls.append(text)
        spec = parse_workflow(yaml.safe_load(DRAFT_YAML))
        return planner_mod.PlanResult(spec=spec, yaml_text=DRAFT_YAML, provider="fake", attempts=1)

    monkeypatch.setattr(planner_mod, "plan_workflow", fake_plan)

    res = client.post("/api/agent/chat", json={
        "message": "帮我训个模型，数据用 demo",
        "project": pid,
        "allow_run": False,
    })
    body = res.json()
    actions = body.get("actions") or []
    assert actions, body
    act = actions[0]
    assert calls, "规则排不出管线时应该交给 planner"
    # 不能是那句通用的"我可以帮你跑工作流…"
    assert act.get("type") == "plan", act
    assert (act.get("data") or {}).get("spec") or (act.get("data") or {}).get("yaml"), act
