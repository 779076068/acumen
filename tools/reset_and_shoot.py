"""重置 yolo-demo 演示数据，并截两张图：普通 / 最大化。"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8771"
PWD = re.search(r"密码：(.+)", (ROOT / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")).group(1).strip()


def reset() -> None:
    with httpx.Client(timeout=60) as c:
        c.post(f"{BASE}/api/auth/login", json={"username": "admin", "password": PWD}).raise_for_status()
        pid = c.get(f"{BASE}/api/projects").json()["projects"][0]["id"]
        base = f"{BASE}/api/projects/{pid}/datasets/yolo-demo"
        c.put(f"{base}/classes", json={"classes": ["blade", "crack", "erosion"]})
        imgs = c.get(f"{base}/images?limit=50").json()["images"]
        for i, it in enumerate(imgs):
            if i < 3:
                boxes = [
                    {"cls": 0, "cx": 0.31, "cy": 0.42, "w": 0.26, "h": 0.34},
                    {"cls": 1, "cx": 0.72, "cy": 0.46, "w": 0.22, "h": 0.30},
                ]
            elif i == 3:
                boxes = [{"cls": 2, "cx": 0.50, "cy": 0.52, "w": 0.30, "h": 0.40}]
            else:
                boxes = []
            c.put(f"{base}/labels/{it['name']}", json={"boxes": boxes})
        info = c.get(base).json()
        print(f"reset: {info['images']} 图 / {info['labeled']} 标注 / {info['boxes']} 框")


async def shoot() -> None:
    b = Browser(1500, 1000, port=9447)
    await b.start()
    try:
        await b.resize(1500, 1000)
        await b.login(BASE, "admin", PWD)
        await b.goto(f"{BASE}/?theme=light&motion=off", 2.0)
        card = await b.rect(".launch-card[data-id]")
        if card:
            await b.click_at(card["x"] + card["w"] / 2, card["y"] + card["h"] / 2)
            await asyncio.sleep(1.2)
        await b.eval("location.hash = '#/annotate/yolo-demo'")
        await asyncio.sleep(2.8)

        # 选中第一个框（显示手柄）
        cv = await b.rect("#ann-canvas")
        box = await b.eval("({...window.__ann.boxes[0]})")
        await b.click_at(cv["x"] + box["cx"] * cv["w"], cv["y"] + box["cy"] * cv["h"])
        await asyncio.sleep(0.4)
        await b.shot(str(ROOT / "docs" / "shots" / "annotate-light.png"))

        # 最大化
        btn = await b.rect('[data-action="ann-max"]')
        await b.click_at(btn["x"] + btn["w"] / 2, btn["y"] + btn["h"] / 2)
        await asyncio.sleep(1.0)
        await b.shot(str(ROOT / "docs" / "shots" / "annotate-max.png"))
        print("shots saved")
    finally:
        await b.close()


if __name__ == "__main__":
    reset()
    asyncio.run(shoot())
