"""VisionAgent：工作流优先的视觉数据平台。"""

__version__ = "0.1.0"

from .kernel.contracts import PortSpec, SkillResult
from .kernel.registry import SkillRegistry, get_registry
from .kernel.skill import Skill

__all__ = ["Skill", "SkillRegistry", "PortSpec", "SkillResult", "get_registry", "__version__"]
