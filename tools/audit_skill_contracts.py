"""统计一下：这些「skill」的契约到底有多实，还是只是个带元数据的脚本。

输出：每个 skill 的端口类型分布、参数个数、代码行数、是否真的被工作流用过。
"""

from __future__ import annotations

import inspect
from pathlib import Path

from visionagent.kernel.registry import SkillRegistry

NARROW = {"json", "file", "dir", "any", "text"}
CONCRETE = {"image_dir", "image_set", "label_set", "dataset", "model", "table", "report"}


def main() -> int:
    reg = SkillRegistry()
    ids = sorted(reg.ids()) if hasattr(reg, "ids") else sorted(s.name for s in reg.all())
    rows = []
    for sid in ids:
        skill = reg.get(sid)
        cls = type(skill)
        src = inspect.getsourcefile(cls) or ""
        try:
            lines = len(Path(src).read_text(encoding="utf-8").splitlines())
        except OSError:
            lines = 0

        ins = getattr(cls, "Inputs", {}) or {}
        outs = getattr(cls, "Outputs", {}) or {}
        types = [p.type for p in list(ins.values()) + list(outs.values())]
        narrow = sum(1 for t in types if t in NARROW)
        concrete = sum(1 for t in types if t in CONCRETE)

        params_cls = getattr(cls, "Params", None)
        nparams = len(getattr(params_cls, "model_fields", {}) or {}) if params_cls else 0

        rows.append({
            "id": sid,
            "lines": lines,
            "in": len(ins),
            "out": len(outs),
            "narrow": narrow,
            "concrete": concrete,
            "params": nparams,
        })

    rows.sort(key=lambda r: (r["concrete"] == 0, -r["lines"]))
    print(f"{'skill':32} {'行数':>5} {'入':>3} {'出':>3} {'具体类型':>6} {'万能类型':>6} {'参数':>4}")
    for r in rows:
        print(f"{r['id']:32} {r['lines']:5} {r['in']:3} {r['out']:3} "
              f"{r['concrete']:6} {r['narrow']:6} {r['params']:4}")

    total = len(rows)
    no_concrete = [r["id"] for r in rows if r["concrete"] == 0]
    thin = [r["id"] for r in rows if r["lines"] < 120]
    print()
    print(f"总数 {total}")
    print(f"没有任何具体端口类型（纯 file/json 进出）：{len(no_concrete)} → {no_concrete}")
    print(f"代码不足 120 行：{len(thin)} → {thin}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
