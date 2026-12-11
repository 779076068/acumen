"""量一下：自然说法里，规则能独立撑起来多少，剩下的才轮到模型。

只调规则层（_rule_action），不调 LLM。
为了让结果只反映"规则会不会读这句话"，项目上下文用假的固定值喂进去：
数据集 mask / mask-demo，权重 yolo26s.pt 与 mask-demo-pt。

结论口径：
- pipeline / task = 规则能自己排出可执行流程（模型只能沿用）
- answer         = 规则读不懂或参数不全（这时才真正依赖模型）
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from visionagent.server.app import create_app  # noqa: E402
from visionagent.server.routers import chat as chat_mod  # noqa: E402

PROJECT = "p-demo"

SENTENCES = [
    ("训练 mask-demo，epoch 设置为 10", "规范"),
    ("用 yolo26s 对 mask-demo 训练 20 个 epoch，按 8:2 划分", "规范"),
    ("把 mask-demo-pt 转换成 onnx 格式", "规范"),
    ("从 mask 抽 30 张图片，用 vlm-4b 标注，另存为 mask-x", "规范"),
    ("用 yolo26s 跑一遍 mask，另存为 mask-demo", "规范"),
    ("mask-demo 练一下呗，十轮就行", "口语"),
    ("帮我训个模型，数据用 mask-demo", "省略"),
    ("分辨率调低点，先跑两三轮看看", "省略"),
    ("刚才那个跑得怎么这么慢", "代词"),
    ("mask-demo 那个 pt 能不能转成 onnx", "口语"),
    ("标一下 mask 里随便五十张", "汉字数字"),
    ("mask-demo 精度太差了，重新练练", "口语"),
    ("把它转成 onnx 存项目里", "代词"),
    ("顺手把 mask-demo 导一份 onnx", "口语"),
    ("mask-demo 划分九比一再训", "汉字数字"),
    ("现在有哪些工作流", "查询"),
    ("上个运行为什么失败", "查询"),
    ("mask 里有多少张图", "查询"),
]


def main() -> int:
    app = create_app(None)
    state = app.state.va

    tmp = Path(tempfile.mkdtemp())
    fake_weights = {
        "yolo26s.pt": Path("data/models/yolo26s.pt").resolve(),
        "mask-demo-pt": tmp / "mask-demo-pt" / "best.pt",
    }
    fake_weights["mask-demo-pt"].parent.mkdir(parents=True, exist_ok=True)
    fake_weights["mask-demo-pt"].write_bytes(b"x" * 64)

    chat_mod._project_datasets = lambda *a, **k: ["mask", "mask-demo"]
    chat_mod._local_weights = lambda *a, **k: list(fake_weights.items())
    chat_mod._local_weight_names = lambda *a, **k: list(fake_weights)

    counts: dict[str, int] = {}
    for text, kind in SENTENCES:
        act = chat_mod._rule_action(text, state, PROJECT) or {}
        t = act.get("type", "none")
        counts[t] = counts.get(t, 0) + 1

        detail = ""
        if t == "pipeline":
            detail = " → ".join(s.split(".")[-1] for s in (act.get("steps") or []))
        elif t == "task":
            detail = str(((act.get("data") or {}).get("task") or {}).get("dataset") or "")
        elif t == "answer":
            detail = str(act.get("reply") or "")[:34]
        print(f"[{kind}] {t:8} {text:34} {detail}")

    print()
    print("统计:", counts)
    executable = counts.get("pipeline", 0) + counts.get("task", 0)
    print(f"规则能自己排出流程: {executable}/{len(SENTENCES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
