"""VLM 自动标注能力包：`autolabel.vlm`（多模态大模型批量打伪标签）。"""

from __future__ import annotations

from .skill import SKILLS as _SKILLS

SKILLS = [*_SKILLS]

__all__ = ["SKILLS"]
