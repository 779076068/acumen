"""把一句话解析成「多步训练/导出管线」的结构化计划。

为什么单独一个模块：
助手原来只有两种走向——「自动标注并另存数据集」和「跑某个已有工作流」。
于是「8:2 划分 + 训练 1 个 epoch + 导出 onnx + 存进项目模型」这种请求会被
硬塞进自动标注，因为那条路只要看到「数据集 + 权重」就命中。

这里做的是**只解析、不执行**：从中文里抠出数据集、权重、比例、尺寸、轮次、
导出格式和落点，拼成一份 WorkflowSpec。执行交给 state.start_run，
校验交给 skill 自己的端口契约——解析器不猜路径，也不自己跑训练。

解析失败时返回 reason，让上层用 LLM 补，而不是硬猜。
"""

from __future__ import annotations

import re
from typing import Any

# 意图关键词
TRAIN_WORDS = ("训练", "训一遍", "微调", "fine-tune", "finetune", "train", "epoch", "轮次", "迭代")
SPLIT_WORDS = ("划分", "切分", "分割成", "分成", "train/val", "训练集和验证集", "训练集与验证集", "8：2", "8:2", "9：1", "9:1", "7：3", "7:3", "8比2", "9比1")
EXPORT_WORDS = ("导出", "onnx", "torchscript", "openvino", "转成", "转换成")
SAVE_WORDS = ("保存到项目", "存到项目", "保存模型", "存到模型库", "保存到模型库", "存进项目", "放到项目模型")
# 「保存 pt 到项目模型」「把权重存进项目」这类中间夹了别的词的说法也要认
_SAVE_RE = re.compile(r"(?:保存|存|放|归档)[^，。；,;]{0,12}?(?:项目模型|项目里|模型库|项目目录)")

FORMAT_ALIASES = {
    "onnx": "onnx",
    "torchscript": "torchscript",
    "torch script": "torchscript",
    "openvino": "openvino",
    "tensorrt": "engine",
}


def _has(text: str, words: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(w in low for w in words)


def _find_dataset(text: str, datasets: list[str]) -> str:
    """数据集名按长度倒序匹配，避免 `demo-dataset` 抢先命中 `demo-dataset-v2`。"""
    low = text.lower()
    for name in sorted(datasets, key=len, reverse=True):
        if name and name.lower() in low:
            return name
    return ""


def parse_ratio(text: str) -> float | None:
    """「8比2」→ 0.2（验证集占比）。

    支持 8比2 / 8:2 / 8：2 / 8/2 / 「验证集 20%」/ val_ratio=0.2。
    """
    low = text.lower()

    match = re.search(r"(?:val_ratio|验证集比例|验证比例)\s*[=:：]?\s*(0?\.\d+)", low)
    if match:
        try:
            value = float(match.group(1))
        except ValueError:
            value = -1.0
        if 0 < value < 1:
            return round(value, 4)

    match = re.search(r"验证集\s*(\d{1,2})\s*%", low)
    if match:
        return round(int(match.group(1)) / 100, 4)

    match = re.search(r"(\d{1,2})\s*[比:：/]\s*(\d{1,2})", text)
    if match:
        a, b = int(match.group(1)), int(match.group(2))
        if a + b > 0 and a + b <= 10 and a > 0 and b > 0:
            return round(b / (a + b), 4)

    match = re.search(r"([一二三四五六七八九]|\d)\s*成\s*(?:做|作为|当)?\s*验证", text)
    if match:
        value = _cn_or_digit(match.group(1))
        if value is not None:
            return round(value / 10, 4)
    return None


def parse_imgsz(text: str) -> int | None:
    match = re.search(r"(?:输入尺寸|尺寸|imgsz|图像尺寸|分辨率)\s*(?:为|是|改成|=|:|：)?\s*(\d{3,4})", text, re.I)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d{3,4})\s*[x×*]\s*(\d{3,4})", text)
    if match and match.group(1) == match.group(2):
        return int(match.group(1))
    return None


_CN_DIGITS = {
    "零": 0, "一": 1, "两": 2, "二": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def _cn_or_digit(token: str) -> int | None:
    token = str(token or "").strip()
    if token.isdigit():
        return int(token)
    if token in _CN_DIGITS:
        return _CN_DIGITS[token]
    return None


def parse_epochs(text: str) -> int | None:
    # 「训练一个 epoch」「跑三轮」这种中文数量词也要认
    match = re.search(r"(\d{1,4}|[零一两二三四五六七八九十])\s*(?:个)?\s*(?:epoch|epochs|轮|次迭代|次训练)", text, re.I)
    if match:
        value = _cn_or_digit(match.group(1))
        if value is not None:
            return value
    # 「epoch 设置为 10」「轮次改成 5」这种中间夹字的说法
    match = re.search(
        r"(?:epochs?|轮次|训练轮数)\s*(?:设置为|设为|设置成|改成|改到|定为|为|是)?\s*[=:：]?\s*(\d{1,4})",
        text, re.I,
    )
    if match:
        return int(match.group(1))
    return None


def parse_batch(text: str) -> int | None:
    match = re.search(r"batch(?:\s*size)?\s*[=:：]?\s*(\d{1,3})", text, re.I)
    return int(match.group(1)) if match else None


def parse_format(text: str) -> str | None:
    low = text.lower()
    for alias, value in FORMAT_ALIASES.items():
        if alias in low:
            return value
    return None


def classify(text: str) -> dict[str, bool]:
    """这句话里出现了哪些意图。"""
    return {
        "train": _has(text, TRAIN_WORDS),
        "split": _has(text, SPLIT_WORDS),
        "export": _has(text, EXPORT_WORDS),
        "save": _has(text, SAVE_WORDS) or bool(_SAVE_RE.search(text)),
        # 「用 vlm 标注一遍再训练」这种两段式请求，标注也跟着训练一起走同一条管线
        "autolabel": _has(text, ("自动标注", "预标注", "伪标签", "打标", "标注并", "标注后",
                                 "批量标注", "标注一遍", "标一遍")),
    }


def parse_vlm_model(text: str) -> str:
    """从话里找 VLM 型号：vlm-4b / vlm-2b / vlm1-4b 之类。"""
    match = re.search(r"vlm[\s_\-]?(\d{0,2})[\s_\-]?(b|B)\b", text)
    if match:
        size = match.group(1) or "4"
        return f"vlm-{size}b"
    return ""


def build_plan(
    message: str,
    datasets: list[str],
    model: str = "",
    *,
    fallback_model: str = "",
) -> dict[str, Any]:
    """把一句话变成多步计划。

    返回 {"ok": bool, "reason": str, "dataset": str, "model": str,
          "intents": {...}, "steps": [...], "params": {...}}
    """
    text = str(message or "")
    intents = classify(text)
    dataset = _find_dataset(text, datasets)

    steps: list[str] = []
    params: dict[str, Any] = {}

    info: dict[str, Any] = {
        "ok": False,
        "reason": "",
        "dataset": dataset,
        "model": model or fallback_model,
        "intents": intents,
        "steps": steps,
        "params": params,
    }

    # 只有「训练 / 导出 / 划分」算这条管线；纯自动标注走原来的 task 分支
    if not (intents["train"] or intents["export"] or intents["split"]):
        info["reason"] = "没有训练/导出/划分意图"
        return info
    if intents["autolabel"] and not (intents["train"] or intents["split"] or intents["export"]):
        info["reason"] = "是自动标注请求，不是训练管线"
        return info
    if not dataset and (intents["train"] or intents["split"] or intents["autolabel"]):
        info["reason"] = "没点名已知数据集"
        return info

    # 两段式：先 VLM 零样本标注，再拿标好的数据训练。缺一段整句就落一半，
    # 所以这里把它们接成一条管线，而不是只挑训练那半截。
    if intents["autolabel"] and intents["train"]:
        params["vlm_model"] = parse_vlm_model(text) or "vlm-4b"
        params["autolabel_name"] = f"{dataset}-autolabel"
        steps.extend(["autolabel.ultralytics", "label.validate", "dataset.ingest"])

    if intents["split"]:
        ratio = parse_ratio(text)
        if ratio is None:
            info["reason"] = "说要划分，但没给比例"
            return info
        params["val_ratio"] = ratio
        steps.append("dataset.split")

    if intents["train"]:
        if not info["model"]:
            info["reason"] = "要训练，但没有权重"
            return info
        steps.append("train.yolo")
        epochs = parse_epochs(text)
        if epochs is not None:
            params["epochs"] = epochs
        imgsz = parse_imgsz(text)
        if imgsz is not None:
            params["imgsz"] = imgsz
        batch = parse_batch(text)
        if batch is not None:
            params["batch"] = batch

    if intents["export"]:
        # 没训练也要导出，就得有现成的模型（交给上层解析）
        steps.append("export.onnx")
        fmt = parse_format(text) or "onnx"
        params["format"] = fmt
        if "save" in intents and intents["save"]:
            steps.append("model.save")
    elif intents["save"] and "train.yolo" in steps:
        # 「训练完把 pt 存进项目模型」：不导出也要能存档
        steps.append("model.save")
        params["format"] = "pt"

    if not steps:
        info["reason"] = "没解析出可执行的步骤"
        return info

    info["ok"] = True
    return info



# --------------------------------------------------------------------------- #
# 生成工作流
# --------------------------------------------------------------------------- #
# 步骤 id → 名字里的短标签，用于给"同一套技能组合"起一个稳定的工作流名。
_STEP_SHORT = {
    "autolabel.ultralytics": "vlm",
    "label.validate": "check",
    "dataset.ingest": "pack",
    "dataset.split": "split",
    "train.yolo": "train",
    "eval.detect": "eval",
    "export.onnx": "exp",
    "model.save": "save",
}


def pipeline_name(steps: list[str]) -> str:
    """按技能组合生成稳定名字：同一套步骤永远得到同一个名字。

    这样「划分+训练」不管跑多少遍、参数怎么变，都只会有一个工作流文件。
    """
    parts = [_STEP_SHORT.get(s, str(s).split(".")[0]) for s in steps]
    name = "wf-" + "-".join(parts)
    if len(name) > 40:                      # 与 workflow_persist 的名字上限对齐，太长退化成哈希
        import hashlib

        name = "wf-" + hashlib.sha1("-".join(steps).encode("utf-8")).hexdigest()[:10]
    return name


def to_workflow_yaml(plan: dict[str, Any], *, name: str | None = None) -> str:
    """把计划拼成 workflow YAML 文本。

    关键：**参数不写进文件**。轮次、尺寸、比例这些全部走 `${params.*}`，
    数据集/权重/评估集走 `${inputs.*}`。所以同一套步骤生成的 YAML 完全一致，
    换个数据集或改个 epoch 只会复用同一个工作流，不会堆出一串 -v2/-v3。
    """
    steps = list(plan["steps"])
    wf_name = name or pipeline_name(steps)
    params = plan.get("params") or {}

    chain = "dataset.ingest" in steps
    # 只做格式转换（导出）时用不到数据集，别硬要求填
    needs_dataset = any(s in steps for s in ("dataset.split", "train.yolo", "dataset.ingest"))
    lines: list[str] = [
        "apiVersion: visionagent/v1",
        "kind: Workflow",
        f"name: {wf_name}",
        "title: 训练管线（助手生成）",
        "group: 训练交付",
        "description: 划分 → 训练 → 评估 → 导出 → 存档；具体参数在运行时给，文件本身不变。",
        "inputs:",
        "  dataset:",
        "    type: dataset",
        # 两段式里数据是现场标出来的；只导出时更是用不上
        "    required: true" if (needs_dataset and not chain) else "    required: false",
        "  base_model:",
        "    type: model",
        "    required: false",
        "  gt:",
        "    type: label_set",
        "    required: false",
        "    description: 评估用真值；不传就跳过评估",
        "  images:",
        "    type: image_set",
        "    required: false",
    ]
    if "autolabel.ultralytics" in steps:
        # 两段式需要原图目录和类别名：VLM 零样本标注靠类别描述决定标什么
        lines += [
            "  classes:",
            "    type: json",
            "    required: false",
            "    description: 类别名列表；不传就从数据集 classes.txt 读",
        ]
    # 默认值固定：这是模板，不跟着这次的具体要求变，否则每次都会生成新文件
    lines += [        "params:",
        "  val_ratio: 0.2",
        "  epochs: 10",
        "  imgsz: 640",
        "  batch: 8",
        "  export_format: onnx",
        "  export_dynamic: true",
        "  min_map50: 0",
        "  on_low_map: warn",
        '  save_name: ""',
        "  vlm_model: vlm-4b",
        '  autolabel_name: ""',
        "steps:",
    ]

    prev = ""
    # -- 第一段：VLM 零样本标注 → 校验 → 打成数据集 ----------------------
    if "autolabel.ultralytics" in steps:
        lines += [
            "  - id: autolabel",
            "    skill: autolabel.ultralytics",
            "    name: VLM 批量标注",
            "    needs: []",
            "    with:",
            '      images: "${inputs.images}"',
            '      class_names: "${inputs.classes}"',
            "    params:",
            '      model: "${params.vlm_model}"',
        ]
    if "label.validate" in steps:
        lines += [
            "  - id: check",
            "    skill: label.validate",
            "    name: 标签校验",
            "    needs: [autolabel]",
            "    continue_on_error: true",
            "    with:",
            '      labels: "${steps.autolabel.outputs.labels}"',
        ]
    if "dataset.ingest" in steps:
        lines += [
            "  - id: pack",
            "    skill: dataset.ingest",
            "    name: 标注入库",
            "    needs: [autolabel]",
            "    with:",
            '      images: "${inputs.images}"',
            '      labels: "${steps.autolabel.outputs.labels}"',
            "    params:",
            '      name: "${params.autolabel_name}"',
            "      link_mode: hardlink",
        ]
        prev = "pack"

    if "dataset.split" in steps:
        lines += [
            "  - id: split",
            "    skill: dataset.split",
            "    name: 划分数据集",
            f"    needs: [{prev}]" if prev else "    needs: []",
            "    with:",
            '      dataset: "${steps.pack.outputs.dataset}"' if prev == "pack"
            else '      dataset: "${inputs.dataset}"',
            "    params:",
            '      val_ratio: "${params.val_ratio}"',
        ]
        prev = "split"

    if "train.yolo" in steps:
        lines += [
            "  - id: train",
            "    skill: train.yolo",
            "    name: YOLO 训练",
            f"    needs: [{prev}]" if prev else "    needs: []",
            "    with:",
            '      dataset: "${steps.split.outputs.dataset}"' if prev == "split"
            else ('      dataset: "${steps.pack.outputs.dataset}"' if prev == "pack"
                  else '      dataset: "${inputs.dataset}"'),
            '      base_model: "${inputs.base_model}"',
            "    params:",
            '      epochs: "${params.epochs}"',
            '      imgsz: "${params.imgsz}"',
            '      batch: "${params.batch}"',
        ]
        prev = "train"

    if "eval.detect" in steps:
        chain = "dataset.ingest" in steps
        if chain:
            # 两段式里数据集是现场标出来的，评估直接吃上一步的产物：
            # eval.detect 会自动落到 labels/val 与 images/val
            eval_gt = "${steps.pack.outputs.dataset}"
            eval_images = "${steps.pack.outputs.dataset}"
        else:
            eval_gt = "${inputs.gt}"
            eval_images = "${inputs.images}"
        lines += [
            "  - id: evaluate",
            "    skill: eval.detect",
            "    name: 检测评估",
            f"    needs: [{prev}]" if prev else "    needs: []",
        ]
        if not chain:
            lines.append('    when: "${inputs.gt is not none}"')
        lines += [
            "    with:",
            f'      gt: "{eval_gt}"',
            f'      images: "{eval_images}"',
            '      model: "${steps.train.outputs.model}"',
            "    params:",
            "      iou_threshold: 0.5",
            '      min_map50: "${params.min_map50}"',
            '      on_low_map: "${params.on_low_map}"',
        ]
        # 评估不产出模型，prev 不挪：导出仍然吃 train 的权重

    if "export.onnx" in steps:
        lines += [
            "  - id: export",
            "    skill: export.onnx",
            "    name: 导出模型",
            f"    needs: [{prev}]" if prev else "    needs: []",
            "    with:",
            '      model: "${steps.train.outputs.model}"' if "train.yolo" in steps
            else '      model: "${inputs.base_model}"',
            "    params:",
            '      format: "${params.export_format}"',
            '      imgsz: "${params.imgsz}"',
            '      dynamic: "${params.export_dynamic}"',
        ]
        prev = "export"

    if "model.save" in steps:
        lines += [
            "  - id: save",
            "    skill: model.save",
            "    name: 存入项目模型",
            f"    needs: [{prev}]" if prev else "    needs: []",
            "    with:",
            '      model: "${steps.export.outputs.model}"' if "export.onnx" in steps
            else '      model: "${steps.train.outputs.model}"',
            "    params:",
            '      name: "${params.save_name}"',
        ]
        prev = "save"

    outputs = []
    if "train.yolo" in steps:
        outputs.append('  model: "${steps.train.outputs.model}"')
    if "eval.detect" in steps:
        outputs.append('  metrics: "${steps.evaluate.outputs.metrics if inputs.gt is not none else null}"')
    if "export.onnx" in steps:
        outputs.append('  exported: "${steps.export.outputs.model}"')
    if "model.save" in steps:
        outputs.append('  saved: "${steps.save.outputs.summary}"')
    if outputs:
        lines.append("outputs:")
        lines.extend(outputs)

    return "\n".join(lines) + "\n"
