"""评估类 skill 包：`eval.detect`（检测评估）与纯函数 `metrics`。"""

from .detect import SKILLS as _EVAL_SKILLS

SKILLS = [*_EVAL_SKILLS]
