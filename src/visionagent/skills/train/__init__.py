"""训练类 skill 包：目前提供 `train.yolo`（Ultralytics YOLO 训练）。

`_runner.py` 是训练子进程入口，不带 `SKILLS`，注册表按 `_` 前缀跳过它。
"""

from .yolo import SKILLS as _TRAIN_SKILLS

SKILLS = [*_TRAIN_SKILLS]
