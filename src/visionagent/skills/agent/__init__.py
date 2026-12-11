"""Agent 能力包：把 planner / reviewer / explainer 暴露成可编排的 skill。

这三个 skill 让「Agent 辅助层」本身也能进工作流：自然语言建图 → 审阅标注 → 解释失败，
每一步都有产物、可回放、可单测。
"""

from .explain import SKILLS as _EXPLAIN
from .plan import SKILLS as _PLAN
from .review import SKILLS as _REVIEW

SKILLS = [*_PLAN, *_REVIEW, *_EXPLAIN]

__all__ = ["SKILLS"]
