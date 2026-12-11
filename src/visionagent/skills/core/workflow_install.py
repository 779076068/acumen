"""把生成的工作流 YAML 安装到平台工作流目录（`config/workflows/`）。

用途：Agent 规划/手工粘贴得到的草案，跑完就能在「工作流」页看到并直接运行。
校验不过不落盘；重名默认改名，可覆盖。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.registry import get_registry
from ...kernel.skill import Skill
from ...workflow.install import install_workflow


class InstallParams(BaseModel):
    name: str | None = Field(None, description="文件名（不含 .yaml）；留空用工作流内 name")
    on_conflict: str = Field("rename", description="重名处理：rename（加 -2）/ overwrite / error")
    dry_run: bool = Field(False, description="只校验不写盘")


class InstallWorkflow(Skill):
    """把工作流 YAML 写入 config/workflows/，让它出现在平台工作流列表里。"""

    id = "workflow.install"
    name = "安装工作流"
    category = "core"
    summary = "校验并把工作流 YAML 写入 config/workflows/，重名自动改名"
    description = (
        "读取 YAML → parse_workflow + compile_workflow 校验 → 写入 config/workflows/<name>.yaml。"
        "安装后即可在「工作流」页看到并运行，也可用 `va run <name>`。"
    )
    Inputs = {
        "workflow": PortSpec(type="file", required=False, description="YAML 文件（agent.plan 的输出）"),
        "yaml": PortSpec(type="text", required=False, description="直接给 YAML 文本（与 workflow 二选一）"),
    }
    Outputs = {
        "path": PortSpec(type="file", description="写入后的绝对路径"),
        "name": PortSpec(type="text", description="工作流名（文件名去扩展名）"),
        "spec": PortSpec(type="json", description="解析后的 WorkflowSpec"),
    }
    Params = InstallParams
    Tags = ["core", "workflow", "install"]
    Deterministic = True

    def run(self, ctx, inputs: dict[str, Any], params: InstallParams) -> SkillResult:
        text = inputs.get("yaml")
        if not text:
            ref = inputs.get("workflow")
            if ref is None:
                raise ValueError("需要 workflow（YAML 文件）或 yaml（文本）之一")
            path = ctx.as_path(ref)
            if not path.exists():
                raise FileNotFoundError(f"工作流文件不存在：{path}")
            text = path.read_text(encoding="utf-8")

        workflows_dir = ctx.config.workflows_dir
        if workflows_dir is None:
            raise ValueError("平台未配置 workflows_dir")

        out = install_workflow(
            text, workflows_dir, get_registry(),
            name=params.name, on_conflict=params.on_conflict, dry_run=params.dry_run,
        )
        spec = out["spec"]
        verb = "校验通过" if params.dry_run else "已安装"
        ctx.info(f"{verb}：{out['name']} → {out['path']}")
        return SkillResult(
            outputs={
                "path": out["path"],
                "name": out["name"],
                "spec": spec.model_dump(mode="json"),
            },
            metrics={"steps": len(spec.steps)},
            message=f"{verb} `{out['name']}`（{len(spec.steps)} 步）",
        )


SKILLS = [InstallWorkflow]
