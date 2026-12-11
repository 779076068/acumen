"""内核示例 skill：用于自测、文档示例与工作流冒烟。

- `core.echo`：回显 + 可控延时/失败，测试重试与超时
- `core.save_text`：落盘一段文本并登记产物，测试产物与下游绑定
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import ExternalServiceError
from ...kernel.skill import Skill


class EchoParams(BaseModel):
    message: str = Field("hello", description="要回显的文本")
    sleep_s: float = Field(0.0, ge=0.0, le=60.0, description="故意延时，用于超时测试")
    fail_times: int = Field(0, ge=0, le=10, description="前 N 次调用抛错，用于重试测试")
    fail_message: str = Field("故意失败", description="抛错信息")


class Echo(Skill):
    """把输入原样返回，可选延时/失败注入。"""

    id = "core.echo"
    name = "回显（内核示例）"
    category = "core"
    summary = "原样返回输入，支持延时与失败注入，用于测试工作流控制流"
    Inputs = {"value": PortSpec(type="any", required=False, default=None, description="任意值")}
    Outputs = {"value": PortSpec(type="any"), "length": PortSpec(type="number")}
    Params = EchoParams
    Tags = ["core", "test"]
    _calls: dict[str, int] = {}

    def run(self, ctx, inputs: dict[str, Any], params: EchoParams) -> SkillResult:
        key = f"{ctx.run_id}:{ctx.step_id}"
        n = Echo._calls.get(key, 0) + 1
        Echo._calls[key] = n
        if params.sleep_s:
            time.sleep(params.sleep_s)
        if params.fail_times and n <= params.fail_times:
            raise ExternalServiceError(params.fail_message)
        ctx.info(f"echo: {params.message}")
        value = inputs.get("value")
        try:
            length = len(value)
        except TypeError:
            length = 0
        return SkillResult(
            outputs={"value": value, "length": length},
            metrics={"length": float(length)},
            message=params.message,
        )


class SaveTextParams(BaseModel):
    text: str = Field("hello visionagent", description="要保存的文本")
    filename: str = Field("note.txt", description="文件名")


class SaveText(Skill):
    """把一段文本写成产物文件。"""

    id = "core.save_text"
    name = "保存文本"
    category = "core"
    summary = "把文本写入步骤产物目录并登记为 Artifact"
    Inputs = {"prefix": PortSpec(type="text", required=False, default="", description="拼在文件名前的前缀")}
    Outputs = {"file": PortSpec(type="file")}
    Params = SaveTextParams
    Tags = ["core", "test"]

    def run(self, ctx, inputs: dict[str, Any], params: SaveTextParams) -> SkillResult:
        prefix = str(inputs.get("prefix") or "")
        name = f"{prefix}{params.filename}" if prefix else params.filename
        path = ctx.out_dir() / name
        path.write_text(params.text, encoding="utf-8")
        art = ctx.save_artifact(path, kind="file", meta={"lines": params.text.count("\n") + 1})
        return SkillResult(outputs={"file": art}, metrics={"bytes": len(params.text)},
                           message=f"已写入 {name}")


SKILLS = [Echo, SaveText]
