"""可视化能力包：叠框预览、九宫格总览、双标签对比、类别分布图、HTML 报告。"""

from __future__ import annotations

from .compare import SKILLS as _COMPARE
from .contact_sheet import SKILLS as _CONTACT_SHEET
from .histogram import SKILLS as _HISTOGRAM
from .overlay import SKILLS as _OVERLAY
from .report import SKILLS as _REPORT

SKILLS = [*_OVERLAY, *_CONTACT_SHEET, *_COMPARE, *_HISTOGRAM, *_REPORT]

__all__ = ["SKILLS"]
