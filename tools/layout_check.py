"""布局体检：多视图 × 多宽度，检查横向溢出、元素遮挡、过窄内容。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "tools" / "ui_probe.py"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")

VIEWS = ["login", "launcher", "overview", "data", "skills", "workflows", "runs", "files", "settings/models"]
WIDTHS = [1440, 1180, 960, 560]

JS_TMPL = r"""
(async () => {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  if (!window.__entered && '__VIEW__' !== 'login') {
    const card = document.querySelector('.launch-card[data-id]');
    if (card) { card.click(); await wait(1100); }
    window.__entered = true;
  }
  location.hash = '#/__VIEW__';
  await wait(1700);
  const scroller = document.querySelector('main');
  if (scroller) scroller.scrollTop = scroller.scrollHeight;
  window.scrollTo(0, document.body.scrollHeight);
  await wait(400);
  const vw = window.innerWidth;
  const doc = document.documentElement;
  const overflowX = Math.max(0, doc.scrollWidth - vw);
  const lastPanel = (() => {
    const ps = [...document.querySelectorAll('main .panel, main .launch-card, main .asset-card')];
    return ps.length ? ps[ps.length - 1].getBoundingClientRect() : null;
  })();
  const composer = document.getElementById('composer');
  const cRect = composer ? composer.getBoundingClientRect() : null;
  const visible = composer && getComputedStyle(composer).display !== 'none';
  const overlap = visible && lastPanel ? Math.max(0, lastPanel.bottom - cRect.top) : 0;
  const narrow = [...document.querySelectorAll('main .panel h2, main .panel h3, main .panel td, main .panel b')]
    .filter((e) => getComputedStyle(e).textOverflow !== 'ellipsis'
                && e.scrollWidth > e.clientWidth + 2 && e.clientWidth > 0).length;
  return { view: (document.querySelector('.view.active') || {}).id, vw, overflowX,
           overlap: Math.round(overlap), narrow,
           pageH: doc.scrollHeight, vh: window.innerHeight };
})()
"""


def _login_args() -> list[str]:
    """有初始管理员密码文件时自动带 --login，保证能进工作台。"""
    note = ROOT / "config" / "initial_admin_password.txt"
    if note.is_file():
        import re

        m = re.search(r"密码：(.+)", note.read_text(encoding="utf-8"))
        if m:
            return ["--login", "admin:" + m.group(1).strip()]
    return []


def probe(url: str, width: int, view: str) -> dict:
    expr = JS_TMPL.replace("__VIEW__", view)
    login = [] if view == "login" else _login_args()
    out = subprocess.run(
        [str(PY), str(PROBE), "--url", url, "--width", str(width), "--height", "900",
         "--wait", "2.0", *login, "--eval", expr],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    for line in (out.stdout or "").splitlines():
        if " => " in line:
            payload = line.rsplit(" => ", 1)[1].strip()
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data
    return {"error": (out.stdout or "")[-300:] + (out.stderr or "")[-300:]}


def main() -> None:
    base = "http://127.0.0.1:8771/?theme=light&motion=off"
    rows = []
    for view in VIEWS:
        for width in WIDTHS:
            url = base + "#/" + view
            r = probe(url, width, view)
            bad = r.get("overflowX", 0) > 0 or r.get("overlap", 0) > 8 or r.get("narrow", 0) > 0
            rows.append((view, width, r, bad))
    print(f"{'view':16} {'w':>5}  {'ovfX':>4} {'overlap':>7} {'narrow':>6}  page/vh")
    for view, width, r, bad in rows:
        print(f"{view:16} {width:>5}  {r.get('overflowX', 0):>4} {r.get('overlap', 0):>7} "
              f"{r.get('narrow', 0):>6}  {r.get('pageH', 0)}/{r.get('vh', 0)}  {'✗' if bad else '✓'}"
              + (f"  {r['error'][:120]}" if r.get("error") else ""))


if __name__ == "__main__":
    sys.exit(main())
