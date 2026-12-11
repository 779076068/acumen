"""真实输入回归：选中、角缩放、边缩放、A/D、焦点离开输入框后的快捷键。"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8771"
PWD = re.search(r"密码：(.+)", (ROOT / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")).group(1).strip()

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"  {'OK ' if ok else 'FAIL'}  {name}  {detail}")


async def open_annotate(b: Browser) -> dict:
    await b.goto(f"{BASE}/?theme=light&motion=off", 2.0)
    card = await b.rect(".launch-card[data-id]")
    if card:
        await b.click_at(card["x"] + card["w"] / 2, card["y"] + card["h"] / 2)
        await asyncio.sleep(1.2)
    await b.eval("location.hash = '#/annotate/yolo-demo'")
    await asyncio.sleep(2.8)
    return await b.rect("#ann-canvas")


async def main() -> int:
    b = Browser(1500, 1000, port=9445)
    await b.start()
    try:
        await b.resize(1500, 1000)
        await b.login(BASE, "admin", PWD)
        canvas = await open_annotate(b)
        print("canvas:", canvas)

        boxes = await b.eval("window.__ann.boxes.map(b => ({cx:b.cx, cy:b.cy, w:b.w, h:b.h}))")
        target = boxes[0]
        cx = canvas["x"] + target["cx"] * canvas["w"]
        cy = canvas["y"] + target["cy"] * canvas["h"]
        await b.click_at(cx, cy)
        await asyncio.sleep(0.3)
        check("单击选中框", await b.eval("window.__ann.selected") == 0)

        # --- 角手柄缩放（右下角） ---
        hx = canvas["x"] + (target["cx"] + target["w"] / 2) * canvas["w"]
        hy = canvas["y"] + (target["cy"] + target["h"] / 2) * canvas["h"]
        before = await b.eval("({...window.__ann.boxes[0]})")
        await b.drag(hx, hy, hx + 40, hy + 30)
        await asyncio.sleep(0.3)
        after = await b.eval("({...window.__ann.boxes[0]})")
        check("拖右下角改宽高",
              after["w"] > before["w"] + 0.01 and after["h"] > before["h"] + 0.01,
              f"w {before['w']:.3f}->{after['w']:.3f} h {before['h']:.3f}->{after['h']:.3f}")

        # --- 边热区缩放（右边中点偏上一点，不在手柄方块内） ---
        cur = await b.eval("({...window.__ann.boxes[0]})")
        ex = canvas["x"] + (cur["cx"] + cur["w"] / 2) * canvas["w"]
        ey = canvas["y"] + (cur["cy"] - cur["h"] / 4) * canvas["h"]
        await b.mouse("mouseMoved", ex, ey, buttons=0)
        await asyncio.sleep(0.2)
        cursor = await b.eval("getComputedStyle(document.getElementById('ann-canvas')).cursor")
        w0 = cur["w"]
        await b.drag(ex, ey, ex + 35, ey)
        await asyncio.sleep(0.3)
        w1 = await b.eval("window.__ann.boxes[0].w")
        check("拖边框（非手柄）也能改宽", w1 > w0 + 0.01, f"cursor={cursor} w {w0:.3f}->{w1:.3f}")

        # --- A/D ---
        idx0 = await b.eval("window.__ann.index")
        await b.key("d", code="KeyD")
        await asyncio.sleep(1.6)
        idx1 = await b.eval("window.__ann.index")
        await b.key("a", code="KeyA")
        await asyncio.sleep(1.6)
        idx2 = await b.eval("window.__ann.index")
        check("D 下一张", idx1 == idx0 + 1, f"{idx0}->{idx1}")
        check("A 上一张", idx2 == idx0, f"{idx1}->{idx2}")

        # --- 焦点在输入框时点画布，快捷键恢复 ---
        await b.eval("document.getElementById('ann-new-class').focus()")
        await b.click_at(cx, cy)
        await asyncio.sleep(0.3)
        await b.key("d", code="KeyD")
        await asyncio.sleep(1.6)
        idx3 = await b.eval("window.__ann.index")
        check("点画布后快捷键恢复", idx3 == idx0 + 1, f"{idx2}->{idx3}")

        # --- 方向键微调 ---
        await b.key("a", code="KeyA")
        await asyncio.sleep(1.4)
        await b.click_at(cx, cy)
        await asyncio.sleep(0.25)
        bb = await b.eval("({...window.__ann.boxes[window.__ann.selected]})")
        await b.key("ArrowRight", modifiers=8, code="ArrowRight")   # Shift
        await asyncio.sleep(0.3)
        aa = await b.eval("({...window.__ann.boxes[window.__ann.selected]})")
        dcx = (aa["cx"] - bb["cx"]) * canvas["w"]
        check("Shift+→ 移动 10px", abs(dcx - 10) < 1.5, f"{dcx:.1f}px")

        await b.shot(str(ROOT / "docs" / "shots" / "_real_input.png"))
        failed = [r for r in RESULTS if not r[1]]
        print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} 通过")
        return 0 if not failed else 1
    finally:
        await b.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
