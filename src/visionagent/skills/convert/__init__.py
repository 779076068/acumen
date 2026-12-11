"""转换类 skill 包：数据集格式转换与模型格式转换。"""

from .dataset import SKILLS as _DATASET_SKILLS
from .model import SKILLS as _MODEL_SKILLS

SKILLS = [*_DATASET_SKILLS, *_MODEL_SKILLS]
