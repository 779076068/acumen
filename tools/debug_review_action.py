"""定位：为什么「审阅数据集 X」没走到 review 动作。"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from visionagent.kernel.config import load_config
from visionagent.server.app import create_app
from visionagent.server.routers import chat as chat_mod

tmp = Path(tempfile.mkdtemp()) / "home"
(tmp / "config" / "workflows").mkdir(parents=True, exist_ok=True)
cfg = load_config(home=tmp)
cfg.auth_enabled = False
cfg.ensure_dirs()

app = create_app(cfg)
with TestClient(app) as client:
    pid = client.post("/api/projects", json={"name": "revp"}).json()["project"]["id"]
    ds = cfg.projects_dir / pid / "datasets" / "demo-ds"
    (ds / "images").mkdir(parents=True, exist_ok=True)
    (ds / "labels").mkdir(parents=True, exist_ok=True)
    (ds / "classes.txt").write_text("bolt\n", encoding="utf-8")

    state = client.app.state.va
    print("项目数据集:", chat_mod._project_datasets(state, pid))
    rule = chat_mod._rule_action("审阅数据集 demo-ds", state, pid)
    print("规则直判:", rule)

    body = client.post("/api/agent/chat",
                       json={"message": "审阅数据集 demo-ds", "project": pid}).json()
    print("接口返回:", {k: body.get(k) for k in ("reply", "used_fallback", "provider", "error")})
    print("动作:", body.get("actions"))
