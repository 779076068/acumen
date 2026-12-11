"""LabelImg 对齐验收：一键跑完所有交互断言（Python 驱动，避免 shell 引号问题）。"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8771"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
PROBE = str(ROOT / "tools" / "ui_probe.py")
PWD = re.search(r"密码：(.+)", (ROOT / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")).group(1).strip()


def api() -> tuple[httpx.Client, str]:
    c = httpx.Client(timeout=60)
    r = c.post(f"{BASE}/api/auth/login", json={"username": "admin", "password": PWD})
    r.raise_for_status()
    pid = c.get(f"{BASE}/api/projects").json()["projects"][0]["id"]
    return c, pid


def seed() -> str:
    c, pid = api()
    base = f"{BASE}/api/projects/{pid}/datasets/yolo-demo"
    c.put(f"{base}/labels/blade-1.jpg", json={"boxes": [
        {"cls": 0, "cx": 0.30, "cy": 0.40, "w": 0.22, "h": 0.28},
        {"cls": 1, "cx": 0.70, "cy": 0.45, "w": 0.24, "h": 0.32},
    ]})
    c.put(f"{base}/labels/blade-2.jpg", json={"boxes": [
        {"cls": 0, "cx": 0.40, "cy": 0.45, "w": 0.20, "h": 0.26},
    ]})
    c.close()
    return pid


def probe(js_path: str, shot: str | None = None, pid: str = "") -> dict:
    src = (ROOT / js_path).read_text(encoding="utf-8")
    if pid:
        src = src.replace("__PID__", pid)
    cmd = [PY, PROBE, "--url", f"{BASE}/?theme=light&motion=off",
           "--width", "1500", "--height", "1000", "--wait", "2.2",
           "--login", f"admin:{PWD}", "--eval", src]
    if shot:
        cmd += ["--shot", str(ROOT / "docs" / "shots" / shot)]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in (out.stdout or "").splitlines():
        if " => " in line:
            try:
                return json.loads(line.rsplit(" => ", 1)[1])
            except json.JSONDecodeError:
                continue
    print("PROBE OUTPUT:", (out.stdout or "")[-600:], (out.stderr or "")[-400:])
    return {}


JS = r"""
(async () => {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const card = document.querySelector('.launch-card[data-id]');
  if (card) { card.click(); await wait(1200); }
  location.hash = '#/annotate/yolo-demo';
  await wait(2500);

  const A = () => window.__ann;
  const st = () => ({ i: A().index, sel: A().selected, n: A().boxes.length });
  const cv = document.getElementById('ann-canvas');
  const R = () => cv.getBoundingClientRect();
  const fire = (type, fx, fy) => { const r = R(); cv.dispatchEvent(new MouseEvent(type, {
    clientX: r.left + fx * r.width, clientY: r.top + fy * r.height, bubbles: true, button: 0 })); };
  const dbl = (fx, fy) => { const r = R(); cv.dispatchEvent(new MouseEvent('dblclick', {
    clientX: r.left + fx * r.width, clientY: r.top + fy * r.height, bubbles: true, button: 0 })); };
  const key = (k, o = {}) => document.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, ...o }));
  const out = { start: st() };

  // 画框
  fire('mousedown', 0.05, 0.70); fire('mousemove', 0.17, 0.88); fire('mouseup', 0.17, 0.88);
  await wait(200);
  out.afterDraw = st();

  // 撤销 / 重做
  key('z', { ctrlKey: true }); await wait(200);
  out.afterUndo = st();
  out.undoDisabled = document.getElementById('ann-undo').disabled;
  key('Z', { ctrlKey: true, shiftKey: true }); await wait(200);
  out.afterRedo = st();
  out.redoDisabled = document.getElementById('ann-redo').disabled;

  // 选中倒数第二个框，方向键微调
  const rows0 = document.querySelectorAll('.ann-box-row');
  rows0[rows0.length - 2].click();
  await wait(150);
  const before = { ...A().boxes[rows0.length - 2] };
  key('ArrowRight', { shiftKey: true }); await wait(180);
  key('ArrowDown'); await wait(180);
  const after = { ...A().boxes[A().selected] };
  const r1 = R();
  out.nudge = {
    dcx: +((after.cx - before.cx) * r1.width).toFixed(2),
    dcy: +((after.cy - before.cy) * r1.height).toFixed(2),
    n: A().boxes.length, sel: A().selected, index: A().index
  };

  // Ctrl+D / Ctrl+C / Ctrl+V
  key('d', { ctrlKey: true }); await wait(220);
  out.afterDup = st();
  key('c', { ctrlKey: true }); await wait(90);
  key('v', { ctrlKey: true }); await wait(220);
  out.afterPaste = st();

  // 双击最后一个框 -> 类别选择
  const b = A().boxes[A().boxes.length - 1];
  dbl(b.cx, b.cy); await wait(500);
  out.picker = document.querySelectorAll('.ann-pick').length;
  const picks = document.querySelectorAll('.ann-pick');
  if (picks.length > 1) { picks[1].click(); await wait(700); }
  out.classChanged = A().boxes[A().boxes.length - 1].cls;

  // 保存并落盘校验
  key('s', { ctrlKey: true }); await wait(900);
  out.saveState = (document.getElementById('ann-save') || {}).innerText;
  const saved = await fetch('/api/projects/__PID__/datasets/yolo-demo/labels/blade-1.jpg').then((r) => r.json());
  out.savedBoxes = saved.boxes.length;
  out.savedLastCls = saved.boxes[saved.boxes.length - 1].cls;

  // A/D 切图
  const idx = () => document.querySelector('.ann-thumb.on .idx').innerText;
  out.idxStart = idx();
  key('d'); await wait(1500); out.idxAfterD = idx();
  key('a'); await wait(1500); out.idxAfterA = idx();

  // 撤销回到画框前（验证跨操作撤销链）
  out.historyLen = A().history.length;
  key('h'); await wait(400);
  out.helpRows = document.querySelectorAll('.ann-help tr').length;
  const close = document.querySelector('#modal [data-action="modal-close"]');
  if (close) close.click();
  await wait(200);

  // 缩放
  key('0', { ctrlKey: true }); await wait(200);
  const z0 = (document.getElementById('ann-zoom-label') || {}).innerText;
  document.querySelector('[data-action="ann-zoom"][data-delta="0.15"]').click();
  await wait(300);
  out.zoom = { base: z0, plus: (document.getElementById('ann-zoom-label') || {}).innerText };

  return out;
})()
"""


def main() -> int:
    pid = seed()
    (ROOT / "tools" / "_ann_check.js").write_text(JS, encoding="utf-8")
    r = probe("tools/_ann_check.js", "annotate-light.png", pid)
    print(json.dumps(r, ensure_ascii=False, indent=2))

    checks = {
        "画框 +1": r.get("afterDraw", {}).get("n") == r.get("start", {}).get("n", 0) + 1,
        "撤销回退": r.get("afterUndo", {}).get("n") == r.get("start", {}).get("n"),
        "重做恢复": r.get("afterRedo", {}).get("n") == r.get("afterDraw", {}).get("n"),
        "撤销按钮置灰": r.get("undoDisabled") is True,
        "Shift+→ 10px": abs(r.get("nudge", {}).get("dcx", 0) - 10) < 1.5,
        "→ 1px": abs(r.get("nudge", {}).get("dcy", 0) - 1) < 0.6,
        "微调不切图": r.get("nudge", {}).get("index") == 0 and r.get("nudge", {}).get("n") == r.get("afterRedo", {}).get("n"),
        "Ctrl+D 副本 +1": r.get("afterDup", {}).get("n") == r.get("nudge", {}).get("n", 0) + 1,
        "Ctrl+C/V +1": r.get("afterPaste", {}).get("n") == r.get("afterDup", {}).get("n", 0) + 1,
        "双击弹类别": r.get("picker", 0) >= 2,
        "改类生效": r.get("classChanged") == 1,
        "落盘一致": r.get("savedBoxes") == r.get("afterPaste", {}).get("n"),
        "落盘类别": r.get("savedLastCls") == 1,
        "D 下一张": str(r.get("idxAfterD")) == "2",
        "A 上一张": str(r.get("idxAfterA")) == "1",
        "撤销栈累积": r.get("historyLen", 0) >= 3,
        "帮助弹窗": r.get("helpRows", 0) >= 10,
        "缩放生效": r.get("zoom", {}).get("plus") == "115%",
    }
    ok = True
    for name, passed in checks.items():
        print(f"  {'OK ' if passed else 'FAIL'}  {name}")
        ok = ok and passed
    print("\n全部通过 ✅" if ok else "\n存在失败项 ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
