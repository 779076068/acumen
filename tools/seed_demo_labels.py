"""把 yolo-demo 恢复成可演示状态：6 张图，前 3 张各 2 个框。"""

import re
from pathlib import Path

import httpx

BASE = "http://127.0.0.1:8771"
ROOT = Path(__file__).resolve().parents[1]
pwd = re.search(r"密码：(.+)", (ROOT / "config" / "initial_password.txt" if False else ROOT / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")).group(1).strip()

with httpx.Client(timeout=60) as c:
    c.post(f"{BASE}/api/auth/login", json={"username": "admin", "password": pwd}).raise_for_status()
    pid = c.get(f"{BASE}/api/projects").json()["projects"][0]["id"]
    base = f"{BASE}/api/projects/{pid}/datasets/yolo-demo"
    c.put(f"{base}/classes", json={"classes": ["blade", "crack", "erosion"]})
    imgs = c.get(f"{base}/images?limit=50").json()["images"]
    for i, item in enumerate(imgs):
        if i < 3:
            c.put(f"{base}/labels/{item['name']}", json={"boxes": [
                {"cls": 0, "cx": 0.30, "cy": 0.42, "w": 0.26, "h": 0.34},
                {"cls": 1, "cx": 0.72, "cy": 0.45, "w": 0.22, "h": 0.30},
            ]})
        elif i == 3:
            c.put(f"{base}/labels/{item['name']}", json={"boxes": [
                {"cls": 2, "cx": 0.50, "cy": 0.50, "w": 0.30, "h": 0.40},
            ]})
        else:
            c.put(f"{base}/labels/{item['name']}", json={"boxes": []})
    info = c.get(base).json()
    print(f"yolo-demo: {info['images']} 图 / {info['labeled']} 已标注 / {info['boxes']} 框 / {len(info['classes'])} 类")
