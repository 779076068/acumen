"""验证 train.yolo 的 base_model 现在是「可选已有模型」的下拉。"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_probe import Browser  # noqa: E402

BASE = "http://127.0.0.1:8770"
OUT = Path("docs/shots/v39-model-picker.png")

STATE = """(() => {
  const sel = document.querySelector('.ds-pick[data-model-for="base_model"]');
  const input = document.querySelector('#skill-inputs input[data-port="base_model"]');
  return {
    hasSelect: Boolean(sel),
    options: sel ? [...sel.options].map(o => o.textContent) : [],
    value: input ? input.value : null,
  };
})()"""


async def main() -> int:
    b = Browser(width=1500, height=980, port=9920)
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
            .find(c => c.textContent.includes('YOLO 训练'));
          if (card) card.click();
          return Boolean(card);
        })()""")
        await asyncio.sleep(2.5)

        before = await b.eval(STATE)
        print("下拉选项:")
        for o in before.get("options", []):
            print("   ", o)

        picked = await b.eval("""(() => {
          const sel = document.querySelector('.ds-pick[data-model-for="base_model"]');
          if (!sel || sel.options.length < 2) return 'no-select';
          const pick = [...sel.options].find(o => o.textContent.includes('项目'));
          if (!pick) return 'no-project-model';
          sel.value = pick.value;
          sel.dispatchEvent(new Event('change', { bubbles: true }));
          return pick.textContent;
        })()""")
        await asyncio.sleep(0.6)
        after = await b.eval(STATE)
        print("选中:", picked)
        print("填进输入框:", after.get("value"))

        OUT.parent.mkdir(parents=True, exist_ok=True)
        await b.shot(str(OUT))
        ok = len(before.get("options", [])) >= 3 and (after.get("value") or "").lower().endswith(".onnx")
        print("[ok] 下拉有多个模型且选择生效" if ok else "[x] 不对")
        return 0 if ok else 1
    finally:
        await b.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
