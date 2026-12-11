"""VLM 自动标注提示词：中文/英文两套，独立成模块便于迭代。

占位符（内置模板与自定义模板同样支持，纯字符串替换，不经过 str.format，
因此模板里可以自由书写 JSON 花括号）：

    {classes}             类别清单文本（形如 "0: cat\\n1: dog"）
    {image_note}          当前图片说明（文件名 + 原图尺寸）
    {extra_instructions}  附加要求；模板未包含该占位符时自动追加到末尾

设计要点：
    - system 只声明"视觉标注助手 + 只输出 JSON"，屏蔽解释性文字；
    - user 里明确坐标系（归一化中心点 cx,cy,w,h，0~1）、字段 schema、
      confidence 语义、禁止编造、空目标输出空数组。
"""

from __future__ import annotations

from typing import Sequence

SYSTEM_ZH = (
    "你是视觉标注助手。你只根据图片中真实可见的内容做目标检测标注，"
    "并且只输出一个 JSON 对象，不输出解释、Markdown 代码块或任何多余文字。"
    "看不清或不确定的目标不要编造。"
)

SYSTEM_EN = (
    "You are a visual annotation assistant. Annotate only objects that are actually "
    "visible in the image, and output exactly one JSON object with no explanation, "
    "no markdown fences, and no extra text. Never invent objects you cannot see."
)

TEMPLATE_ZH = """请对这张图片做目标检测标注，只返回 JSON。

【类别清单】（label 必须来自下列名称或对应 id，不得新造类别）
{classes}

【图片信息】
{image_note}

【坐标约定】
- bbox 使用归一化中心点格式 [cx, cy, w, h]，取值范围 0~1（相对图片宽高）。
- cx、cy 是目标框中心点，w、h 是目标框的宽和高。
- 禁止输出像素坐标；框必须落在图片范围内。

【输出 JSON 结构】
{"objects": [{"label": "类别名或类别 id", "bbox": [cx, cy, w, h], "confidence": 0.93}]}

【字段说明】
- label：类别名或类别 id，必须来自类别清单。
- bbox：[cx, cy, w, h]，归一化到 0~1。
- confidence：0~1 的浮点数，表示"类别正确且框贴合"的把握程度；看不清或不确定时给低分。

【硬性要求】
1. 只标注图片中真实可见的目标，禁止编造，禁止根据类别清单脑补不存在的目标。
2. 同一目标只输出一次，避免重复框；被遮挡目标只标可见部分的外接框。
3. 图片中没有目标时，输出 {"objects": []}。
4. 只输出 JSON 本身，不要解释文字、不要注释、不要代码块以外的内容。
{extra_instructions}"""

TEMPLATE_EN = """Annotate the given image for object detection and return JSON only.

[CLASS LIST] (label must be one of the names below or its id; never invent a class)
{classes}

[IMAGE INFO]
{image_note}

[COORDINATES]
- bbox uses normalized center format [cx, cy, w, h] with values in 0..1 (relative to image size).
- cx, cy is the box center; w, h is the box width and height.
- Never output pixel coordinates; every box must lie inside the image.

[OUTPUT JSON SCHEMA]
{"objects": [{"label": "class name or id", "bbox": [cx, cy, w, h], "confidence": 0.93}]}

[FIELDS]
- label: class name or class id, must come from the class list.
- bbox: [cx, cy, w, h] normalized to 0..1.
- confidence: float in 0..1, how sure you are that both the class and the box are correct;
  use a low score when the object is unclear or partially visible.

[STRICT RULES]
1. Annotate only objects that are actually visible; never invent objects to fill the class list.
2. Output each object exactly once; for occluded objects use the bounding box of the visible part.
3. If there is no target object, output {"objects": []}.
4. Output the JSON only: no explanation, no comments, no markdown text.
{extra_instructions}"""

_TEMPLATES = {"zh": TEMPLATE_ZH, "en": TEMPLATE_EN}
_SYSTEMS = {"zh": SYSTEM_ZH, "en": SYSTEM_EN}

_NO_CLASSES_ZH = "（未限定类别，请按图片内容给出简洁、通用的类别名）"
_NO_CLASSES_EN = "(open vocabulary: use short, generic class names based on the image)"


def template_for(language: str) -> str:
    """取内置模板；未知语言回退中文。"""
    return _TEMPLATES.get(str(language).lower(), TEMPLATE_ZH)


def system_for(language: str) -> str:
    """取 system 提示词；未知语言回退中文。"""
    return _SYSTEMS.get(str(language).lower(), SYSTEM_ZH)


def render_classes(class_names: Sequence[str], language: str = "zh") -> str:
    """把类别表渲染成"紧凑一行 + id 编号多行"；空表时给开放式标注提示。

    紧凑一行既是给真实模型看的类别摘要，也让 mock provider 的
    `_guess_first_class` 能猜到一个合法类别（离线演示不至于全空）。
    """
    names = [str(n) for n in class_names]
    if not names:
        return _NO_CLASSES_ZH if str(language).lower() != "en" else _NO_CLASSES_EN
    if str(language).lower() == "en":
        header = f"Classes: {', '.join(names)}"
    else:
        header = f"类别：{', '.join(names)}"
    numbered = "\n".join(f"{i}: {name}" for i, name in enumerate(names))
    return f"{header}\n{numbered}"


def build_image_note(name: str, width: int, height: int, language: str = "zh") -> str:
    """当前图片说明：文件名 + 原图尺寸（坐标是归一化的，尺寸只作参考）。"""
    if str(language).lower() == "en":
        return f"File: {name} (original size {width}x{height} px)"
    return f"文件：{name}（原图 {width}×{height} 像素）"


def build_prompt(
    class_names: Sequence[str],
    *,
    language: str = "zh",
    image_note: str = "",
    extra_instructions: str = "",
    template: str | None = None,
) -> str:
    """渲染 user 提示词。

    template 为空时用内置中/英文模板；自定义模板只需保证包含 {classes}
    即可，{image_note} 缺失时不注入图片信息，{extra_instructions} 缺失时
    在末尾追加"附加要求"段落。
    """
    tpl = template if (template and template.strip()) else template_for(language)
    extra = (extra_instructions or "").strip()
    if extra:
        extra_block = (
            f"\n[EXTRA INSTRUCTIONS]\n{extra}\n"
            if str(language).lower() == "en"
            else f"\n【附加要求】\n{extra}\n"
        )
    else:
        extra_block = ""

    prompt = tpl.replace("{classes}", render_classes(class_names, language))
    prompt = prompt.replace("{image_note}", image_note or "")
    has_extra_slot = "{extra_instructions}" in tpl
    prompt = prompt.replace("{extra_instructions}", extra_block)
    if extra_block and not has_extra_slot:
        # 自定义模板没留占位符时，附加要求追加到末尾，避免被静默丢弃
        prompt = prompt.rstrip() + "\n" + extra_block
    return prompt.strip() + "\n"


def build_system(language: str = "zh") -> str:
    """渲染 system 提示词。"""
    return system_for(language)
