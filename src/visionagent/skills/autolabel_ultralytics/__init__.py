"""autolabel.ultralytics：Ultralytics Platform 托管 VLM1 零样本标注。"""

from .skill import SKILLS as _SKILLS

SKILLS = [*_SKILLS]

__all__ = ["SKILLS"]
