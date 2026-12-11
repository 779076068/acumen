"""真实输入验证：框不能越界 + 最大化布局。"""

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

R: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    R.append((name, ok, detail))
    print(f"  {'OK ' if ok else 'FAIL'}  {name}  {detail}")


def inside(b: dict) -> bool:
    e = 1e-6
    return (b["cx"] - b["w"] / 2 >= -e and b["cx"] + b["w"] / 2 <= 1 + e
            and b["cy"] - b["h"] / 2 >= -e and b["cy"] + b["h"] / 2 <= 1 + e)


async def main() -> int:
    b = Browser(1500, 1000, port=9446)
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

        canvas = await b.rect("#ann-canvas")
        print("canvas:", canvas)

        # ---- 1) 往图外拖框：应该被裁到边界内 ----
        x0 = canvas["x"] + canvas["w"] * 0.80
        y0 = canvas["y"] + canvas["h"] * 0.75
        await b.drag(x0, y0, canvas["x"] + canvas["w"] + 200, canvas["y"] + canvas["h"] + 200)
        await asyncio.sleep(0.4)
        last = await b.eval("({...window.__ann.boxes[window.__ann.boxes.length-1]})")
        check("画框拖出图外被裁", inside(last),
              f"cx={last['cx']:.3f} w={last['w']:.3f} → 右边界 {last['cx']+last['w']/2:.4f}")

        # ---- 2) 往右下角外拖移动：不能越界 ----
        cv = await b.rect("#ann-canvas")
        sx = cv["x"] + last["cx"] * cv["w"]
        sy = cv["y"] + last["cy"] * cv["h"]
        await b.drag(sx, sy, sx + 600, sy + 600)
        await asyncio.sleep(0.4)
        moved = await b.eval("({...window.__ann.boxes[window.__ann.boxes.length-1]})")
        check("拖框移动不越界", inside(moved),
              f"cx={moved['cx']:.3f} cy={moved['cy']:.3f}")

        # ---- 3) 拖角手柄往外拉：不能越界 ----
        hx = cv["x"] + (moved["cx"] + moved["w"] / 2) * cv["w"]
        hy = cv["y"] + (moved["cy"] + moved["h"] / 2) * cv["h"]
        await b.drag(hx, hy, hx + 500, hy + 500)
        await asyncio.sleep(0.4)
        resized = await b.eval("({...window.__ann.boxes[window.__ann.boxes.length-1]})")
        check("拖角放大不越界", inside(resized),
              f"w={resized['w']:.3f} h={resized['h']:.3f} 右边={resized['cx']+resized['w']/2:.4f} 下边={resized['cy']+resized['h']/2:.4f}")

        # ---- 4) 落盘也合法 ----
        await b.key("s", code="KeyS", modifiers=2)
        await asyncio.sleep(0.9)
        saved = await b.eval(
            "fetch('/api/projects/p-cf46f2/datasets/yolo-demo/labels/' +"
            " window.__ann.images[window.__ann.index].name).then(r => r.json())")
        bad = [x for x in saved["boxes"] if not inside(x)]
        check("后端落盘无越界框", not bad, f"{len(saved['boxes'])} 框，越界 {len(bad)}")

        # ---- 5) 最大化 ----
        h_before = await b.eval("document.getElementById('ann-canvas').clientHeight")
        await b.click_at(*[(await b.rect('[data-action="ann-max"]'))[k] + ((await b.rect('[data-action="ann-max"]'))['w'] if k == 'x' else (await b.rect('[data-action="ann-max"]'))['h']) / 2 for k in ("x", "y")])
        await asyncio.sleep(0.9)
        state = await b.eval("({max: document.body.classList.contains('ann-max'),"
                             " sidebar: getComputedStyle(document.getElementById('sidebar')).display,"
                             " header: getComputedStyle(document.querySelector('header')).display,"
                             " h: document.getElementById('ann-canvas').clientHeight,"
                             " vh: innerHeight,"
                             " btn: document.getElementById('ann-max-btn').innerText})")
        check("最大化隐藏侧栏/顶栏", state["sidebar"] == "none" and state["header"] == "none", str(state))
        check("画布变高", state["h"] > h_before, f"{h_before}px → {state['h']}px (视口 {state['vh']})")

        # ---- 6) F 键退出 ----
        await b.key("f", code="KeyF")
        await asyncio.sleep(0.7)
        back = await b.eval("({max: document.body.classList.contains('ann-max'),"
                            " sidebar: getComputedStyle(document.getElementById('sidebar')).display})")
        check("F 键退出最大化", not back["max"] and back["sidebar"] != "none", str(back))

        # ---- 7) 离开标注页自动清掉 ----
        await b.key("f", code="KeyF")
        await asyncio.sleep(0.6)
        await b.eval("location.hash = '#/overview'")
        await asyncio.sleep(1.2)
        left = await b.eval("({max: document.body.classList.contains('ann-max'),"
                            " sidebar: getComputedStyle(document.getElementById('sidebar')).display})")
        check("切页后自动退出最大化", not left["max"] and left["sidebar"] != "none", str(left))

        # 截图（最大化状态）
        await b.eval("location.hash = '#/annotate/yolo-demo'")
        await asyncio.sleep(2.4)
        await b.key("f", code="KeyF")
        await asyncio.sleep(1.0)
        await b.shot(str(ROOT / "docs" / "shots" / "annotate-max.png"))

        failed = [x for x in R if not x[1]]
        print(f"\n{len(R) - len(failed)}/{len(R)} 通过")
        return 0 if not failed else 1
    finally:
        await b.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
