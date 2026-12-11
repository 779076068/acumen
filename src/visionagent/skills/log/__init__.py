"""日志能力包：结构化审计事件、环境/版本快照、运行日志总结、交付包。"""

from __future__ import annotations

from .delivery import SKILLS as _DELIVERY
from .event import SKILLS as _EVENT
from .report import SKILLS as _REPORT
from .snapshot import SKILLS as _SNAPSHOT

SKILLS = [*_EVENT, *_SNAPSHOT, *_REPORT, *_DELIVERY]

__all__ = ["SKILLS"]
