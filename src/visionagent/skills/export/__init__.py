"""导出类 skill 包：`export.onnx`（ONNX / TorchScript / OpenVINO）。"""

from .onnx import SKILLS as _EXPORT_SKILLS

SKILLS = [*_EXPORT_SKILLS]
