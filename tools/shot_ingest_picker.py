"""验证 dataset.ingest 的输入框现在能直接选项目里现有数据集。"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v35-ingest-dataset-picker.png")

STATE = """(() => {
  const sel = document.querySelector('.ds-pick');
  const input = document.querySelector('#skill-inputs input[data-port="images"]');
  return {
    hasSelect: Boolean(sel),
    options: sel ? [...sel.options].map(o => o.textContent) : [],
    value: input ? input.value : null,
  };
})()"""


async def main() -> int:
    b = Browser(width=1500, height=980, port=9880)
    await b.start()
    try:
        await b.goto(f"{BASE}/?theme=dark&motion=off", 3.0)
        await b.eval("""(() => {
          const p = document.querySelector('[data-id="p-cce8a3"]') || document.querySelector('[data-action="project-open"]');
          if (p) p.click(); return true; })()""")
        await asyncio.sleep(3.0)

        await b.eval("(() => { location.hash = '#/skills'; return true; })()")
        await asyncio.sleep(2.0)
        await b.eval("""(() => {
          const card = [...document.querySelectorAll('[data-action="skill-open"]')]
            .find(c => c.textContent.includes('建立数据集版本'));
          if (card) card.click();
          return Boolean(card);
        })()""")
        await asyncio.sleep(2.5)

        before = await b.eval(STATE)
        print("打开时:", json.dumps(before, ensure_ascii=False))

        picked = await b.eval("""(() => {
          const sel = document.querySelector('.ds-pick');
          if (!sel) return 'no-select';
          sel.value = 'demo-dataset';
          sel.dispatchEvent(new Event('change', { bubbles: true }));
          return 'ok';
        })()""")
        await asyncio.sleep(0.6)
        after = await b.eval(STATE)
        print("选择后:", json.dumps(after, ensure_ascii=False))
        print("dispatch:", picked)

        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        ok = after.get("hasSelect") and after.get("value", "").endswith("datasets/demo-dataset")
        print("[ok] 选数据集即填好路径" if ok else "[x] 没生效")
        return 0 if ok else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
