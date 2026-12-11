"""autolabel.yolo 技能包：用已有 YOLO 权重做批量自动标注（标签 + 预览 + 复核清单）。

模块职责：
- ``detector``：权重定位 / 模型缓存 / ultralytics 推理 / mock 检测（不写产物）
- ``skill``：参数契约与主流程，把检测结果落成 YOLO 标签集、预览图与统计摘要
"""

from .skill import SKILLS as _SKILLS

SKILLS = [*_SKILLS]

__all__ = ["SKILLS"]
