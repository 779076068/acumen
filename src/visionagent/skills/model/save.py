"""模型归档技能：`model.save`。

把训练/导出的产物收进「项目模型」或平台模型库，供后续直接引用。

为什么需要单独一个 skill：`export.onnx` 只把产物写到本次运行的 out/ 里，
运行结束后模型就困在 run 目录里。用户说「保存到项目模型当中」时，
需要的是"落到项目里、能在模型页看到、下次能被别的流程当输入"。

两种落点：
- target=project：`projects/<pid>/models/<名字>/`（目录 + asset.json，项目模型页就是这么找的）
- target=repo   ：`data/models/<文件名>`（平台模型库，/api/models 扫的是这里）

注意：产物登记（Artifact）只能指向本次 run 目录内的文件，
所以这里不把外部路径硬塞成 artifact，而是写一份 save.json 记录落点。
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ...kernel.artifacts import as_path, human_size, sha256_file
from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill


def _pick_name(src: Path, name: str, origin: str = "") -> str:
    """决定资产名：优先用户给的，其次跟着来源模型叫，最后才用文件名。

    `origin` 是这次运行输入的原始模型（可能是 `mask-demo-pt/best.pt` 这种资产引用）：
    把它转成 onnx 后，叫 `mask-demo-pt-onnx` 比叫 `best` 有用得多。
    """
    raw = str(name or "").strip()
    if raw:
        if "/" in raw or "\\" in raw or raw in (".", ".."):
            raise InvalidInputError(f"模型名不能包含路径分隔符：{name!r}")
        return raw[:64]
    stem = src.stem or src.name
    origin_name = Path(str(origin).replace("\\", "/")).parent.name if origin else ""
    if origin_name and origin_name not in (".", "", "best", "models"):
        suffix = src.suffix.lstrip(".").lower() or stem
        return f"{origin_name}-{suffix}"[:64]
    return stem[:64]


def _unique_dir(root: Path, name: str) -> Path:
    """同名不覆盖：foo → foo-2。"""
    target = root / name
    if not target.exists():
        return target
    i = 2
    while (root / f"{name}-{i}").exists():
        i += 1
    return root / f"{name}-{i}"


def _tree_stats(path: Path) -> tuple[int, int]:
    if path.is_file():
        return path.stat().st_size, 1
    size = files = 0
    for f in path.rglob("*"):
        if f.is_file():
            size += f.stat().st_size
            files += 1
    return size, files


def _run_info(ctx) -> dict[str, str]:
    """skill 本身不知道项目/工作流，从运行记录里读（run.json 在运行根目录）。"""
    try:
        run_json = Path(ctx.run_dir) / "run.json"
        if not run_json.is_file():
            return {}
        data = json.loads(run_json.read_text(encoding="utf-8"))
        return {
            "project": str(data.get("project") or ""),
            "workflow": str(data.get("workflow") or ""),
            "run_id": str(data.get("run_id") or ctx.run_id),
            # 这次运行输入的原始模型：用来给产物起一个说得出口的名字
            "origin_model": str((data.get("inputs") or {}).get("model") or ""),
        }
    except Exception:  # noqa: BLE001 - 读不到就按没有处理
        return {}


class SaveParams(BaseModel):
    name: str = Field("", description="保存后的模型名；留空沿用原文件名，同名自动加 -2")
    target: Literal["project", "repo"] = Field(
        "project", description="project=存进当前项目的 models/；repo=存进平台模型库"
    )
    project: str = Field("", description="项目 id；留空时从本次运行的 run.json 里取")


class ModelSave(Skill):
    """把模型产物收进项目模型库或平台模型库。"""

    id = "model.save"
    name = "存入模型库"
    category = "model"
    summary = "把训练/导出的模型收进项目 models/ 或平台模型库，写 asset.json 并记录 sha256"
    Inputs = {
        "model": PortSpec(type="model", required=True, description="要归档的模型（.pt/.onnx/导出目录）"),
    }
    Outputs = {
        "saved": PortSpec(type="json", description="归档结果：落点、名字、大小、sha256"),
        "summary": PortSpec(type="json", description="与 saved 相同的摘要，便于直接看"),
    }
    Params = SaveParams
    Tags = ["model", "archive", "project"]
    Deterministic = True
    TimeoutS = 600

    def run(self, ctx, inputs: dict[str, Any], params: SaveParams) -> SkillResult:  # type: ignore[override]
        src = as_path(inputs["model"])
        if not src.exists():
            raise InvalidInputError(f"模型不存在：{src}")

        name = _pick_name(src, params.name, str(_run_info(ctx).get("origin_model") or ""))
        size, files = _tree_stats(src)
        digest = "" if src.is_dir() else sha256_file(src)

        if params.target == "repo":
            root = Path(ctx.config.data_dir) / "models"
            root.mkdir(parents=True, exist_ok=True)
            target_file = root / (name + src.suffix if not name.endswith(src.suffix) else name)
            if target_file.exists():
                target_file = root / f"{target_file.stem}-2{target_file.suffix}"
            if src.is_dir():
                shutil.copytree(src, root / name)
                saved_path = root / name
            else:
                shutil.copy2(src, target_file)
                saved_path = target_file
            saved_name = saved_path.name
        else:
            info = _run_info(ctx)
            project = str(params.project or "").strip() or info.get("project", "")
            if not project:
                raise InvalidInputError(
                    "不知道要存进哪个项目：请在项目里运行、显式传 project，"
                    "或把 target 改成 repo 存进平台模型库"
                )
            root = Path(ctx.config.projects_dir) / project / "models"
            root.mkdir(parents=True, exist_ok=True)
            target_dir = _unique_dir(root, name)
            target_dir.mkdir(parents=True, exist_ok=True)
            dst = target_dir / src.name
            if src.is_dir():
                for item in src.rglob("*"):
                    if item.is_file():
                        rel = item.relative_to(src)
                        (target_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(item, target_dir / rel)
            else:
                shutil.copy2(src, dst)
            # 项目模型页按「目录 + asset.json」识别
            workflow = info.get("workflow", "")
            run_id = info.get("run_id", "") or ctx.run_id
            asset = {
                "name": target_dir.name,
                "type": "model",
                "path": str(target_dir),
                "size": size,
                "files": files,
                # 记清是哪个流程产出的：一堆 best.onnx 光看名字分不出来
                "note": f"来自 {workflow or '运行'} {run_id}",
                "workflow": workflow,
                "run_id": run_id,
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "sha256": digest,
            }
            (target_dir / "asset.json").write_text(
                json.dumps(asset, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            saved_path = target_dir
            saved_name = target_dir.name

        summary = {
            "target": params.target,
            "name": saved_name,
            "path": str(saved_path),
            "size": size,
            "size_human": human_size(size),
            "files": files,
            "sha256": digest,
            "source": str(src),
        }
        # 只登记 run 目录内的文件（save.json），外部路径写进摘要
        art = ctx.save_json("save.json", summary)
        ctx.info(f"已存入{'项目模型' if params.target == 'project' else '模型库'}："
                 f"{saved_name}（{human_size(size)}）")
        return SkillResult(
            outputs={"saved": summary, "summary": summary},
            metrics={"size": float(size)},
            artifacts=[art],
            data=summary,
            message=f"已存入 {saved_name}（{human_size(size)}）",
        )


SKILLS = [ModelSave]
