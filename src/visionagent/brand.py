"""品牌信息：产品名集中在这里，界面、报告、交付包与命令行共用同一份。

注意：Python 包名与 CLI 仍是 `visionagent` / `va`（技术标识，不改），
这里只维护**对外展示**的名字。
"""

from __future__ import annotations

# 产品名（英文，界面主用）
PRODUCT_NAME = "Acumen"
# 词源注释用：acumen = 敏锐的洞察力
PRODUCT_NAME_NOTE = "敏锐的洞察"
# 一句话定位
PRODUCT_TAGLINE = "视觉智能工作台"
# 完整署名（报告/交付包的作者）
PRODUCT_AUTHOR = PRODUCT_NAME
# 组合展示：用于标题栏、说明书页
PRODUCT_TITLE = f"{PRODUCT_NAME} · {PRODUCT_TAGLINE}"
# 归属方
PRODUCT_VENDOR = "Acumen"

__all__ = [
    "PRODUCT_NAME",
    "PRODUCT_NAME_NOTE",
    "PRODUCT_TAGLINE",
    "PRODUCT_AUTHOR",
    "PRODUCT_TITLE",
    "PRODUCT_VENDOR",
]
