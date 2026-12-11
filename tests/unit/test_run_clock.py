"""运行计时（秒表）的行为契约：纯函数用 node 直接跑，DOM 挂钩用静态断言。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[2] / "src" / "visionagent" / "server" / "static"
NODE = shutil.which("node")

SCRIPT = """
import { fmtElapsed, elapsedSince, clockSpan } from './run-monitor.js';
const out = {
  fmt: [0, 0.44, 1.5, 59.94, 60, 125.4, -1, null].map((v) => fmtElapsed(v)),
  since: [
    elapsedSince('2026-12-03T00:00:00.000+00:00', '2026-12-03T00:00:02.500+00:00'),
    elapsedSince('2026-12-03T00:00:02.000+00:00', '2026-12-03T00:00:00.000+00:00'),
    elapsedSince(null, ''),
    elapsedSince('not-a-date', ''),
  ],
  live: clockSpan('2026-12-03T00:00:00.000+00:00', ''),
  frozen: clockSpan('2026-12-03T00:00:00.000+00:00', '2026-12-03T00:00:03.000+00:00'),
  pending: clockSpan(null, ''),
};
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def clock_bundle() -> dict:
    if not NODE:
        pytest.skip("需要 node 运行前端模块")
    result = subprocess.run(
        [NODE, "--input-type=module", "-e", SCRIPT],
        cwd=STATIC, capture_output=True, text=True, encoding="utf-8", timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_fmt_elapsed_reads_like_a_stopwatch(clock_bundle):
    fmt = clock_bundle["fmt"]
    assert fmt[0] == "0.0s"
    assert fmt[1] == "0.4s"
    assert fmt[3] == "59.9s"
    assert fmt[4] == "1m00s"
    assert fmt[5] == "2m05s"
    assert fmt[6] == "—" and fmt[7] == "—"


def test_elapsed_since_handles_reverse_and_bad_input(clock_bundle):
    since = clock_bundle["since"]
    assert since[0] == 2.5
    assert since[1] == 0          # 时钟回拨不应产生负时长
    assert since[2] is None       # 缺开始时间
    assert since[3] is None       # 无法解析


def test_clock_span_marks_live_only_when_unfinished(clock_bundle):
    live = clock_bundle["live"]
    assert "is-live" in live and 'data-clock-since="2026-12-03T00:00:00.000+00:00"' in live
    frozen = clock_bundle["frozen"]
    assert "is-live" not in frozen and "3.0s" in frozen
    assert "—" in clock_bundle["pending"]


def test_app_wires_ticker_and_cleans_up():
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "function startClockTicker()" in app
    assert "function stopClockTicker()" in app
    assert "data-clock-since" in app
    # 秒表必须随视图/轮询停止，避免后台空转
    assert "clearInterval(clockTimer)" in app
    assert app.count("startClockTicker();") >= 2  # 运行列表 + 运行详情


def test_clock_symbols_do_not_collide_with_ui_kit():
    """曾因 fmtClock 与 ui-kit 同名导致整站白屏，这里守住命名边界。"""
    ui_kit = (STATIC / "ui-kit.js").read_text(encoding="utf-8")
    monitor = (STATIC / "run-monitor.js").read_text(encoding="utf-8")
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "export function fmtClock" in ui_kit
    assert "export function fmtClock" not in monitor
    import_line = next(line for line in app.splitlines() if "run-monitor.js" in line)
    assert "fmtElapsed" in import_line and "fmtClock" not in import_line
