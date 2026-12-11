"""常驻助手：一句话指挥平台干活。

请求：POST /api/agent/chat
    {"message": "...", "history": [{"role": "user"|"assistant", "content": "..."}],
     "provider": "example"?, "allow_run": true}

返回：
    {"reply": "...", "actions": [ {...} ], "provider": "...", "used_fallback": false,
     "error": "模型调用失败的原因，成功时为 null"}

动作类型（actions[i].type）：
    answer  纯回答
    plan    生成工作流（带 yaml / spec）
    run     启动运行（带 run_id / workflow / status）
    status  查询运行（带 run_id / status / steps）
    explain 解释失败（带 root_cause / suggestions）
    list    列表（workflows / skills / runs）

没有可用 LLM 时按关键词规则降级，仍然能"跑工作流 / 看状态 / 列清单"。
**降级必须让用户知道**：返回里带 `error`，前端会明确标出「模型调用失败」，
否则用户会把规则兜底的回答当成模型答复，看起来就像"胡乱答"。
"""

from __future__ import annotations

from ...brand import PRODUCT_NAME

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from ...kernel.errors import InvalidInputError, VisionAgentError
from ..state import ApiError, ServerState
from . import get_state

LOGGER = logging.getLogger(__name__)

router = APIRouter(tags=["agent"])

MAX_HISTORY = 8

# 能当权重用的后缀（与 /api/models 的 MODEL_EXTS 保持一致）
_WEIGHT_SUFFIXES = (".pt", ".pth", ".onnx", ".engine", ".mlpackage", ".tflite", ".onnxruntime")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"] = "user"
    content: str = ""


class ChatBody(BaseModel):
    message: str = ""
    history: list[ChatMessage] = Field(default_factory=list)
    provider: str | None = None
    allow_run: bool = True
    project: str | None = Field(None, description="归属项目 id（可空）")


# --------------------------------------------------------------------------- #
# 上下文摘要（喂给模型，控制长度）
# --------------------------------------------------------------------------- #
def _workflow_brief(state: ServerState, limit: int = 12) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in state.list_workflows()[:limit]:
        if not item.get("valid"):
            continue
        spec = None
        try:
            spec = state.resolve_workflow(item["name"])
        except Exception:  # noqa: BLE001
            pass
        out.append({
            "name": item.get("name"),
            "title": item.get("title"),
            "steps": [s.skill for s in spec.steps] if spec else [],
            "inputs": {k: {"type": v.type, "required": v.required} for k, v in (spec.inputs.items() if spec else {})},
        })
    return out


def _recent_runs(state: ServerState, limit: int = 3, *, project: str = "") -> list[dict[str, Any]]:
    rows = []
    for r in state.list_runs(limit=limit, project=project or None):
        rows.append({
            "run_id": r.get("run_id"),
            "workflow": r.get("workflow"),
            "status": r.get("status"),
            "duration_s": r.get("duration_s"),
        })
    return rows


def _skill_brief(state: ServerState) -> list[dict[str, str]]:
    """给模型看的技能清单（id + 一句话），否则它不知道有哪些能力可用。"""
    out: list[dict[str, str]] = []
    try:
        for item in state.registry.catalog():
            out.append({
                "id": str(item.get("id") or ""),
                "name": str(item.get("name") or ""),
                "summary": str(item.get("summary") or "")[:60],
            })
    except Exception:  # noqa: BLE001 - 目录导出失败不影响对话
        return []
    return out


def _system_prompt(brief: list[dict[str, Any]], runs: list[dict[str, Any]], allow_run: bool,
                   datasets: list[str] | None = None, models: list[str] | None = None,
                   skills: list[dict[str, str]] | None = None) -> str:
    wf = json.dumps(brief, ensure_ascii=False)
    recent = json.dumps(runs, ensure_ascii=False)
    names = json.dumps(datasets or [], ensure_ascii=False)
    weights = json.dumps(models or [], ensure_ascii=False)
    skill_ids = [str(s.get("id") or "") for s in (skills or [])]
    skill_line = json.dumps(skill_ids, ensure_ascii=False) if skill_ids else "[]"
    run_rule = "可以启动运行" if allow_run else "不要启动运行，只给出建议"
    weight_rule = (
        f"本地真实存在的权重文件：{weights}\n"
        "model 字段只能填上面这几个名字、用户明确给出的权重路径，或 vlm-2b / vlm-4b。\n"
        "列表里没有的，不要自己拼版本号（本地没有 yolovXX 这类名字），"
        "直接在 reply 里说明本地可用的是哪些。"
    )
    return f"""你是{PRODUCT_NAME}平台的常驻助手。平台把视觉数据流程做成「工作流 + Skill」，你可以直接帮用户执行。

当前项目已有数据集：{names}

{weight_rule}

可用工作流（name / title / 步骤 / 输入）：
{wf}

已注册技能（id）：{skill_line}

最近运行：{recent}

你的输出必须是**一个 JSON 对象**，不要 markdown 代码块，不要解释：
{{"reply": "给用户看的中文回答（简短，可分行）",
  "action": {{"type": "answer|task|plan|run|status|explain|list", ...}}或 null}}

动作参数：
- task:   {{"type":"task","dataset":"当前项目里已有的数据集名","model":"yolo26s.pt","save_as":"结果数据集名，可为空","params":{{"conf":0.25}}}}
- pipeline:{{"type":"pipeline"}}　← 平台已按用户要求编排成多步流程（如 划分+训练+导出+存档）。
            这类请求**不要**改成 run 或 plan；技能库里已有的步骤平台自己会调。
- plan:   {{"type":"plan","text":"用自然语言描述要做什么"}}
- run:    {{"type":"run","workflow":"工作流name","inputs":{{...}},"params":{{...}}}}
- status: {{"type":"status","run_id":"可选，缺省为最近一次"}}
- explain:{{"type":"explain","run_id":"可选"}}
- review: {{"type":"review","dataset":"可选，当前项目里的数据集名（不填则选最近标注运行）"}}
- list:   {{"type":"list","what":"workflows|skills|runs"}}

规则：
1. 用户说「用某模型跑某个数据集」「跑完另存为某数据集」「跑完给报告」→ 用 task：
   - dataset 必须是上面列出的已有数据集名，不要编造；
   - **如果用户要的是「划分 / 训练 / 导出 / 存模型」这类多步动作，不要用 task**（task 只做自动标注）；
     这种情况用 pipeline。
   - save_as 是用户指定的新名字（去掉“数据集”三个字），没指定就留空；
   - model 必须来自上面的权重列表、托管的 vlm-2b / vlm-4b，或用户给的路径；不要编造；
   - 托管 VLM 会自动读取数据集的 classes.txt 作为类别描述；数据集没有 classes.txt 时会提示先补类别；
   - task 会自动执行四步：批量标注 → 标签校验 → 另存数据集 → 生成 HTML 报告；不要再用 plan。
2. 用户想跑已有流程时用 run；需要新组合但没说清数据集时用 plan；问"怎么样/进度"用 status；问"为什么失败"用 explain；问清单用 list。
3. run 的 inputs 必须是用户给的真实路径；拿不到必需输入时用 answer 说明缺什么。
4. 参数语义（很重要）：
   - 「没有权重/演示/先用 mock 跑通」→ 放到 params: {{"backend": "mock"}}，**绝对不要**写成 inputs.model。
   - model 只放真实的 .pt/.onnx 路径或上面列表里的文件名。
   - 只改阈值/尺寸时（conf/iou/imgsz/epochs/device）放 params。
5. {run_rule}。
6. 不要编造路径、run_id、工作流名、数据集名；不确定就回答并给建议。
7. reply 用中文，简洁（≤120 字），可以带 1-3 个要点。

示例：用户说「使用 yolo26s 跑一遍 demo-dataset，然后把跑完的数据集另存为 demo-dataset-autolab」
→ {{"reply":"好的，用 yolo26s 自动标注 demo-dataset，完成后另存为 demo-dataset-autolab 并出报告。","action":{{"type":"task","dataset":"demo-dataset","model":"yolo26s.pt","save_as":"demo-dataset-autolab"}}}}

示例：用户说「用 yolov26s 跑一下 demo-dataset」，但权重列表里没有 yolov26s
→ {{"reply":"本地没有 yolov26s.pt，可用的是 yolo26s.pt。要我改成 yolo26s 跑吗？","action":null}}

示例：用户说「跑 quick-prelabel，图片在 D:\\data\\demo\\images，没有权重先用 mock」
→ {{"reply":"好的，用 quick-prelabel 跑一遍（mock 后端，不加载权重）","action":{{"type":"run","workflow":"quick-prelabel","inputs":{{"images":"D:\\\\data\\\\demo\\\\images"}},"params":{{"backend":"mock"}}}}}}"""


# --------------------------------------------------------------------------- #
# 规则降级（无 LLM）
# --------------------------------------------------------------------------- #
_WF_HINT = re.compile(r"(quick-prelabel|vlm-bootstrap|audit-labels|dataset-audit|train-from-labels|agent-plan|hello)", re.I)
_STATUS_Q = re.compile(
    r"(上次|刚才|这次|当前|现在|最近|刚才那).{0,8}(怎么样|状态|进度|跑到哪|完成了吗)"
    r"|^(状态|进度)[？?]?$"
    r"|运行(状态|进度)|执行(状态|进度)|跑到哪"
)


def _project_datasets(state: ServerState, project: str) -> list[str]:
    if not project:
        return []
    try:
        return [str(item.get("name") or "") for item in state.projects.assets(project).get("datasets", [])]
    except Exception:  # noqa: BLE001 - 项目不存在时按没有数据集处理
        return []


def _local_weights(state: ServerState, project: str = "") -> list[tuple[str, Path]]:
    """本地真实存在的权重：(可引用的名字, 绝对路径)。

    和 `/api/models` 扫的是同一批目录：模型库 + 缓存 + home，**外加当前项目的模型**。
    项目模型按「资产名」登记（`mask-demo-pt` → `.../models/mask-demo-pt/best.pt`），
    否则用户说「把 mask-demo-pt 转成 onnx」，助手会误以为本地没有这个权重。
    """
    dirs = [
        Path(state.config.data_dir) / "models",
        Path(state.config.cache_dir) / "models",
        Path(state.config.home) / "models",
        Path(state.config.home),
    ]
    found: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for folder in dirs:
        try:
            if not folder.is_dir():
                continue
            entries = sorted(folder.iterdir())
        except OSError:
            continue
        for entry in entries:
            try:
                if not entry.is_file():
                    continue
            except OSError:
                continue
            if entry.suffix.lower() not in _WEIGHT_SUFFIXES:
                continue
            if entry.name in seen:
                continue
            seen.add(entry.name)
            found.append((entry.name, entry.resolve()))

    # 项目模型：目录名是资产名，里面可能叫 best.pt / best.onnx
    if (project or "").strip():
        try:
            root = state.projects.project_dir(project.strip()) / "models"
            assets = sorted(root.iterdir()) if root.is_dir() else []
        except Exception:  # noqa: BLE001
            assets = []
        for asset in assets:
            try:
                if not asset.is_dir():
                    continue
                files = sorted(p for p in asset.rglob("*")
                               if p.is_file() and p.suffix.lower() in _WEIGHT_SUFFIXES)
            except OSError:
                continue
            for weight in files:
                if asset.name not in seen:
                    seen.add(asset.name)
                    found.append((asset.name, weight.resolve()))
                alias = f"{asset.name}/{weight.name}"
                if alias not in seen:
                    seen.add(alias)
                    found.append((alias, weight.resolve()))
    return found


def _local_weight_names(state: ServerState, project: str = "") -> list[str]:
    return [name for name, _ in _local_weights(state, project)]


def _norm_model(raw: str) -> str:
    """把模型名规范化到可比较的形式。

    用户和模型对同一个权重的叫法差很多，这些都应该认成同一个：
        yolov26s / YOLO26S / yolo-26s / yolo26s.pt / yolo_26_s.pt
    规范化后都变成 `yolo26s`。
    """
    text = str(raw or "").strip().strip('"').strip("'")
    if not text:
        return ""
    name = Path(text).name.lower()
    for suffix in _WEIGHT_SUFFIXES:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    # 分隔符无关：yolo_26-s == yolo26s
    name = re.sub(r"[\s_\-.]+", "", name)
    # yolo + v 是版本前缀的两种写法：yolov26s == yolo26s
    name = re.sub(r"^yolov(\d)", r"yolo\1", name)
    return name


def _resolve_local_model(
    state: ServerState, ref: str, params: dict[str, Any], project: str = ""
) -> dict[str, Any]:
    """把用户/模型给的权重引用解析成本地真实文件。

    返回 {"ok": bool, "path": Path|None, "label": 用户原话, "note": 说明, "missing": 原名}
    - ok 且 path 为 None：不需要本地文件（mock / 托管 VLM / 空值）
    - ok 且 path：解析到了（可能是容错匹配）
    """
    raw = str(ref or "").strip()
    if not raw:
        return {"ok": True, "path": None, "label": raw, "note": None}
    if str((params or {}).get("backend") or "").lower() == "mock":
        return {"ok": True, "path": None, "label": raw, "note": None}
    if re.search(r"vlm-\d+b", raw, re.I):
        return {"ok": True, "path": None, "label": raw, "note": None}

    weights = _local_weights(state, project)
    by_name = {name: path for name, path in weights}

    # 1) 精确：就是这个名字
    if raw in by_name:
        return {"ok": True, "path": by_name[raw], "label": raw, "note": None}

    # 1.5) 大小写不同但指的是同一个文件（Windows 上 YOLO26S.pt 就是 yolo26s.pt）
    lowered = raw.lower()
    for name, path in weights:
        if name.lower() == lowered:
            note = None if name == raw else f"已把 `{raw}` 理解为本地权重 `{name}`"
            return {"ok": True, "path": path, "label": raw, "note": note}

    # 2) 精确：绝对/相对路径存在
    direct = Path(raw)
    try:
        if direct.is_file():
            return {"ok": True, "path": direct.resolve(), "label": raw, "note": None}
    except OSError:
        pass
    from ...skills.autolabel_yolo.detector import resolve_weight

    resolved = resolve_weight(raw, state.config.cache_dir, state.config.home)
    if resolved is not None:
        return {"ok": True, "path": Path(resolved), "label": raw, "note": None}

    # 3) 容错：规范化后同名（yolov26s → yolo26s.pt）
    want = _norm_model(raw)
    if want:
        exact_alias = [(n, p) for n, p in weights if _norm_model(n) == want]
        if len(exact_alias) == 1:
            name, path = exact_alias[0]
            note = None
            if name != raw:
                note = f"已把 `{raw}` 理解为本地权重 `{name}`"
            return {"ok": True, "path": path, "label": raw, "note": note}

    # 4) 容错：只给到位号（yolo26 → yolo26s），且候选唯一
    if want:
        prefixed = [(n, p) for n, p in weights if _norm_model(n).startswith(want)]
        if len(prefixed) == 1:
            name, path = prefixed[0]
            return {"ok": True, "path": path, "label": raw,
                    "note": f"已把 `{raw}` 理解为本地权重 `{name}`"}

    # 5) 近似名字：只有一个足够像的才认
    if want:
        import difflib

        scored = sorted(
            ((difflib.SequenceMatcher(None, want, _norm_model(n)).ratio(), n, p)
             for n, p in weights),
            reverse=True,
        )
        if scored and scored[0][0] >= 0.9:
            best = scored[0]
            # 第二名的差距太小就别猜了
            if len(scored) == 1 or scored[1][0] < best[0] - 0.05:
                return {"ok": True, "path": best[2], "label": raw,
                        "note": f"已把 `{raw}` 近似理解为本地权重 `{best[1]}`"}

    return {"ok": False, "path": None, "label": raw, "note": None, "missing": raw}


def _model_advice(state: ServerState, missing: str, project: str = "") -> str:
    names = _local_weight_names(state, project)
    if names:
        listed = "、".join(f"`{n}`" for n in names[:6])
        return (f"没有启动：本地找不到权重 `{missing}`，也没有近似的。\n"
                f"当前可用的权重：{listed}。\n"
                f"换一个名字重说，或者说「用 mock 跑一遍」做无权重演示。")
    return (f"没有启动：本地找不到权重 `{missing}`，而且模型库里一个权重都没有。\n"
            f"先到「设置 → 模型」上传 .pt/.onnx，或者说「用 mock 跑一遍」做无权重演示。")


def _task_action(state: ServerState, project: str, spec: dict[str, Any]) -> dict[str, Any]:
    from ..tasks import start_task

    params = spec.get("params") or {}
    model = str(spec.get("model") or "")

    # 权重名容错：`yolov26s` / `yolo-26s` / `YOLO26S` 都该认成 `yolo26s.pt`。
    # 只有真的找不到近似的才拒绝启动。
    resolved = _resolve_local_model(state, model, params, project)
    if not resolved["ok"]:
        return {"type": "answer", "reply": _model_advice(state, resolved["missing"], project),
                "data": {"rejected": "model_not_found", "model": resolved["missing"]}}

    # 解析到真实文件时传绝对路径，下游不用再猜
    model_for_run = str(resolved["path"]) if resolved.get("path") else model
    note = resolved.get("note")

    try:
        out = start_task(
            state,
            project=project,
            dataset=str(spec.get("dataset") or ""),
            model=model_for_run,
            save_as=str(spec.get("save_as") or ""),
            params=params,
        )
    except (ApiError, InvalidInputError, VisionAgentError) as exc:
        return {"type": "answer", "reply": f"任务没能启动：{exc}"}
    except Exception as exc:  # noqa: BLE001
        return {"type": "answer", "reply": f"任务没能启动：{type(exc).__name__}: {exc}"}

    if note and isinstance(out, dict):
        # 容错匹配要说出来，别让用户以为"它自己换了个模型"
        out["note"] = note
    return out


def _paths_in(text: str) -> list[str]:
    """从自然语言里粗提 Windows 路径。"""
    cands = re.findall(r"[A-Za-z]:\\[^\s，,。；;\"'）)]+", text)
    cands += re.findall(r"[A-Za-z]:/[^\s，,。；;\"'）)]+", text)
    return [c.rstrip("\\/") for c in cands]


def _rule_pipeline(msg: str, state: ServerState, project: str) -> dict[str, Any] | None:
    """把「训练 / 划分 / 导出」这类请求解析成多步管线；不是这类请求返回 None。

    解析要足够具体才认（比自动标注更严）：必须点名已知数据集，
    而且要出现训练/划分/导出意图。解析不出比例、轮次这类关键参数时
    返回一个带说明的 answer，告诉用户缺什么，而不是硬塞默认值。
    """
    from ..pipelines import build_plan, classify, pipeline_name, to_workflow_yaml

    if not project:
        return None
    datasets = _project_datasets(state, project)

    # 先粗筛：完全不沾训练/划分/导出就别解析，避免误伤普通提问
    intents = classify(msg)
    if not (intents["train"] or intents["split"] or intents["export"]):
        return None
    if intents["autolabel"] and not intents["train"]:
        return None
    # 纯格式转换不需要数据集，项目里一个数据集都没有也能做
    if not datasets and (intents["train"] or intents["split"]):
        return None

    model_ref = ""
    token = re.search(r"(?:yolo|yolov)[-_ ]?\d{1,3}[-_ ]?[a-z]?(?:\.pt|\.onnx)?", msg, re.I)
    if token:
        model_ref = token.group(0)
    resolved: dict[str, Any] = {"ok": True, "path": None}
    if model_ref:
        resolved = _resolve_local_model(state, model_ref, {}, project)
    else:
        # 没写 yoloXX，可能是直接点项目模型的名字（mask-demo-pt）。
        # 取命中的最长名字，避免 `mask-demo` 这种前缀先被匹配掉。
        hits = [(name, path) for name, path in _local_weights(state, project)
                if name and name.lower() in msg.lower()]
        if hits:
            name, path = max(hits, key=lambda item: len(item[0]))
            model_ref = name
            resolved = {"ok": True, "path": path, "label": name, "note": None}
    if model_ref and not resolved["ok"]:
        return {"type": "answer", "reply": _model_advice(state, resolved.get("missing") or model_ref)}

    model_path = str(resolved["path"]) if resolved.get("path") else model_ref
    plan = build_plan(msg, datasets, model_path)
    if not plan["ok"]:
        # 意图明确但参数不全：说清缺什么，别自己补
        if plan["intents"]["train"] and not plan["intents"]["autolabel"]:
            missing = []
            if not plan["dataset"]:
                missing.append("数据集名")
            if not plan["model"]:
                missing.append("权重")
            if plan["intents"]["split"] and "val_ratio" not in plan["params"]:
                missing.append("划分比例（例如 8:2）")
            if missing:
                return {"type": "answer",
                        "reply": "明白你要训练，但还缺：" + "、".join(missing) +
                                 "。补齐后我直接编排「划分 → 训练 → 导出 → 存档」。"}
        return None

    # 只做格式转换（导出）：产物直接存进项目模型，不然转完还得再点一次
    export_only = "export.onnx" in plan["steps"] and "train.yolo" not in plan["steps"]
    if export_only and not plan["model"]:
        # 转换必须有具体权重。定位不到就先问，别起一个注定失败的运行。
        available = [n for n in _local_weight_names(state, project)][:5]
        listed = "、".join(f"`{n}`" for n in available) if available else "（当前没有可用权重）"
        return {"type": "answer",
                "reply": "要转换得先点名一个权重，项目里现在有：" + listed +
                         "。例如「把 mask-demo-pt 转成 onnx」。"}
    if plan["steps"] == ["export.onnx"]:
        plan["steps"] = [*plan["steps"], "model.save"]
        plan["params"]["format"] = plan["params"].get("format", "onnx")

    # 训练完要能出 PR 曲线/混淆矩阵，就得带一个评估步骤；
    # 评估数据优先用划分出来的 val，没有 val 才退回整个 labels/images。
    chain = "dataset.ingest" in plan["steps"]      # 先 VLM 标注再训练的两段式
    try:
        ds_dir = state.projects.project_dir(project) / "datasets" / plan["dataset"]
    except Exception:  # noqa: BLE001
        ds_dir = Path(state.config.projects_dir) / project / "datasets" / plan["dataset"]
    has_val = (ds_dir / "labels" / "val").is_dir() or "dataset.split" in plan["steps"]
    sub = "val" if has_val else ""
    gt_dir = ds_dir / "labels" / sub if sub else ds_dir / "labels"
    img_dir = ds_dir / "images" / sub if sub else ds_dir / "images"
    # 两段式的评估吃现场标出来的数据集，不再依赖外部 gt
    plan["eval_gt"] = "" if chain else gt_dir.as_posix()
    plan["eval_images"] = "" if chain else img_dir.as_posix()
    plan["chain"] = chain
    # images / classes 只有两段式（要 VLM 标注）才会用到，别塞给普通训练管线：
    # 工作流没声明这两个输入，多传会被 validate_inputs 直接拒掉。
    plan["images_dir"] = (ds_dir / "images").as_posix() if chain else ""
    plan["classes"] = _dataset_classes(ds_dir) if chain else []

    # 评估步骤要进 steps（紧跟训练），工作流模板和名字都按这个顺序来
    steps = list(plan["steps"])
    if "train.yolo" in steps and "eval.detect" not in steps:
        steps.insert(steps.index("train.yolo") + 1, "eval.detect")
    plan["steps"] = steps

    # 没划分就直接训练：评估会拿训练用的同一批图，mAP 会明显偏高，得说清楚
    no_split_note = ""
    if "train.yolo" in steps and "dataset.split" not in steps:
        no_split_note = "；没要求划分，评估用的是同一批图片，mAP 会偏乐观"

    name = pipeline_name(steps)          # 同一套技能组合 → 同一个名字
    yaml_text = to_workflow_yaml(plan, name=name)
    return {
        "type": "pipeline",
        "name": name,
        "yaml": yaml_text,
        "dataset": plan["dataset"],
        "model": plan["model"],
        "steps": steps,
        "params": plan["params"],
        "eval_gt": plan["eval_gt"],
        "eval_images": plan["eval_images"],
        "images_dir": plan["images_dir"],
        "classes": plan["classes"],
        "chain": chain,
        "note": (f"已识别为{'两段式：VLM 标注 → ' if chain else ''}训练管线：{' → '.join(steps)}"
                 + (f"（验证集占比 {plan['params'].get('val_ratio')}）"
                    if plan["params"].get("val_ratio") else "")
                 + no_split_note),
    }


def _dataset_classes(ds_dir: Path) -> list[str]:
    """读数据集里的 classes.txt，VLM 零样本标注需要类别名。"""
    for name in ("classes.txt", "labels/classes.txt"):
        p = ds_dir / name
        try:
            if p.is_file():
                return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines()
                        if ln.strip()]
        except OSError:
            continue
    return []


def _rule_action(msg: str, state: ServerState, project: str = "") -> dict[str, Any]:
    low = msg.lower()
    paths = _paths_in(msg)
    if any(k in msg for k in ("帮助", "help", "怎么用", "能做什么")):
        return {
            "type": "answer",
            "reply": (
                "你可以直接说：\n"
                "· 「用 yolo26s 跑一遍 demo-dataset，另存为 demo-dataset-autolab」（会自动编排并执行）\n"
                "· 「跑 quick-prelabel，图片在 D:\\data\\demo\\images」\n"
                "· 「刚才那次为什么失败」\n"
                "· 「有哪些工作流」"
            ),
        }
    if any(k in msg for k in ("为什么失败", "失败原因", "报错原因", "解释")):
        return {"type": "explain", "run_id": None}
    if any(k in msg for k in ("审阅标注", "标注审阅", "检查标注", "标注质量", "查漏标", "审阅数据集")):
        ds_match = ""
        for ds in sorted(_project_datasets(state, project), key=len, reverse=True):
            if ds and ds.lower() in low:
                ds_match = ds
                break
        return {"type": "review", "dataset": ds_match}
    if any(k in msg for k in ("有哪些工作流", "工作流列表", "几个工作流")):
        return {"type": "list", "what": "workflows"}
    if any(k in msg for k in ("有哪些技能", "技能列表", "skill")):
        return {"type": "list", "what": "skills"}
    if any(k in msg for k in ("历史", "最近运行", "运行记录")):
        return {"type": "list", "what": "runs"}

    # 训练/导出管线优先于自动标注：一句话里出现「训练 / epoch / 导出 onnx / 划分」
    # 就是训练需求，不能因为同时提到数据集和权重就被当成自动标注。
    pipeline = _rule_pipeline(msg, state, project)
    if pipeline is not None:
        return pipeline

    from ..tasks import detect_task

    task = detect_task(msg, _project_datasets(state, project), project)
    if task:
        return {"type": "task", **task}

    if _STATUS_Q.search(msg):
        return {"type": "status", "run_id": None}

    m = _WF_HINT.search(msg)
    wants_run = any(k in low for k in ("跑", "运行", "执行", "run", "开始"))
    if m and wants_run:
        return {"type": "run", "workflow": m.group(1), "inputs": {}, "params": {}}
    if any(k in msg for k in ("预标注", "体检", "训练", "导出", "伪标签", "标注")):
        return {"type": "plan", "text": msg}
    return {
        "type": "answer",
        "reply": "我可以帮你跑工作流、生成流程草案、查运行状态或解释失败。说一句话试试，例如「用 yolo26s 跑一遍 demo-dataset，另存为 demo-dataset-autolab」。",
    }


# --------------------------------------------------------------------------- #
# 动作执行
# --------------------------------------------------------------------------- #
def _find_workflow(state: ServerState, name: str) -> Any:
    name = (name or "").strip()
    if not name:
        raise ApiError("缺少工作流名", 400)
    for item in state.list_workflows():
        if item.get("name") == name:
            return state.resolve_workflow(name)
    # 允许用文件名/标题模糊匹配
    lowered = name.lower()
    for item in state.list_workflows():
        if lowered in str(item.get("name", "")).lower() or lowered in str(item.get("title", "")).lower():
            return state.resolve_workflow(item["name"])
    raise ApiError(f"找不到工作流 `{name}`；可用：{', '.join(i['name'] for i in state.list_workflows()[:8])}", 404)


def _run_action(state: ServerState, action: dict[str, Any], project: str = "") -> dict[str, Any]:
    spec = _find_workflow(state, action.get("workflow") or "")
    inputs = dict(action.get("inputs") or {})
    params = dict(action.get("params") or {})
    # 纠错：把"MOCK/NONE/演示"误塞进 model 的情况改成 backend=mock
    model_val = str(inputs.get("model") or "").strip().lower()
    if model_val in ("mock", "none", "null", "demo", "no", "无", "无权重", "没有权重"):
        inputs.pop("model", None)
        params.setdefault("backend", "mock")
    if model_val and not model_val.endswith((".pt", ".onnx", ".engine")) and model_val not in ("", None):
        # 明显不是权重路径（比如 "yolo11n"）→ 保留但提示
        pass
    missing = [k for k, v in spec.inputs.items() if v.required and not inputs.get(k)]
    if missing:
        return {
            "type": "answer",
            "reply": f"「{spec.title or spec.name}」还需要这些输入：{', '.join(missing)}。"
                     f"把路径告诉我（例如 {missing[0]}=D:\\\\data\\\\demo\\\\images），或到「工作流」页填表运行。",
            "data": {"workflow": spec.name, "missing_inputs": missing},
        }
    handle = state.start_run(spec, inputs=inputs, params=params, project=project or "")
    return {
        "type": "run",
        "run_id": handle.run_id,
        "workflow": spec.name,
        "status": "running",
        "data": {"inputs": inputs, "params": params},
    }


def _pipeline_action(state: ServerState, action: dict[str, Any],
                     project: str = "") -> dict[str, Any]:
    """执行助手编排出来的多步管线（划分 → 训练 → 导出 → 存档）。"""
    yaml_text = str(action.get("yaml") or "")
    if not yaml_text.strip():
        return {"type": "answer", "reply": "管线是空的，没有可执行的步骤。"}
    try:
        spec = state.resolve_workflow(yaml_text)
        state.compile_spec(spec)
    except Exception as exc:  # noqa: BLE001 - 编排错了要能说清
        return {"type": "answer",
                "reply": f"管线编排校验失败：{exc}\n（可以直接到「工作流」页手动挨个跑）"}

    inputs: dict[str, Any] = {}
    if action.get("dataset"):
        inputs["dataset"] = f"projects/{project}/datasets/{action['dataset']}"
    if action.get("model"):
        inputs["base_model"] = str(action["model"])
    if action.get("eval_gt"):
        inputs["gt"] = str(action["eval_gt"])
    if action.get("eval_images"):
        inputs["images"] = str(action["eval_images"])
    elif action.get("images_dir"):
        # 两段式：`images` 是 VLM 要标注的原图目录
        inputs["images"] = str(action["images_dir"])
    if action.get("classes"):
        inputs["classes"] = list(action["classes"])

    # 只保留工作流声明过的输入：模板是按步骤组合生成的，多传一个未知输入
    # 会让 validate_inputs 直接把整条管线拒掉（以前「classes」就这么坑过）。
    declared = set(spec.inputs or {})
    dropped = sorted(k for k in inputs if k not in declared)
    inputs = {k: v for k, v in inputs.items() if k in declared}
    if dropped:
        LOGGER.debug("管线 %s 未声明输入 %s，已跳过", spec.name, dropped)

    # 参数走运行时：工作流文件是模板，换数据集/改轮次都复用同一个
    plan_params = action.get("params") or {}
    # 没导出步骤时存的是训练权重（.pt），名字别再带 onnx
    default_fmt = "onnx" if "export.onnx" in (action.get("steps") or []) else "pt"
    save_fmt = str(plan_params.get("format") or default_fmt)
    base_save = action["dataset"] or Path(str(action.get("model") or "model")).stem or "model"
    run_params = {
        "val_ratio": float(plan_params.get("val_ratio", 0.2)),
        "epochs": int(plan_params.get("epochs", 10)),
        "imgsz": int(plan_params.get("imgsz", 640)),
        "batch": int(plan_params.get("batch", 8)),
        "export_format": str(plan_params.get("format", "onnx")),
        "export_dynamic": bool(plan_params.get("dynamic", True)),
        "min_map50": float(plan_params.get("min_map50", 0)),
        "on_low_map": str(plan_params.get("on_low_map", "warn")),
        "save_name": str(plan_params.get("save_name") or f"{base_save}-{save_fmt}"),
        "vlm_model": str(plan_params.get("vlm_model", "vlm-4b")),
        "autolabel_name": str(plan_params.get("autolabel_name") or f"{base_save}-autolabel"),
    }

    # 把这次编排存进工作流库：否则运行记录里只有一个临时名字，
    # 事后「再跑一次」会报「找不到工作流」，用户也没法在工作流页复用。
    saved_name = ""
    try:
        from ..workflow_persist import save_generated_workflow

        saved = save_generated_workflow(state, yaml_text,
                                        preferred_name=str(action.get("name") or spec.name))
        saved_name = str(saved.get("name") or "")
        if saved_name and saved_name != spec.name:
            # 改名了（同名已存在）就按新名字重新解析，保证 run.json 里的 name 可查
            spec = state.resolve_workflow(saved_name)
    except Exception as exc:  # noqa: BLE001 - 存不进去不影响本次执行
        LOGGER.warning("管线保存到工作流库失败：%s", exc)

    try:
        handle = state.start_run(spec, inputs=inputs, params=run_params, project=project or "")
    except Exception as exc:  # noqa: BLE001
        return {"type": "answer", "reply": f"管线没能启动：{type(exc).__name__}: {exc}"}

    return {
        "type": "pipeline",
        "run_id": handle.run_id,
        "workflow": spec.name,
        "saved": bool(saved_name),
        "steps": action.get("steps") or [],
        "note": action.get("note"),
        "status": "running",
        "data": {"inputs": inputs, "params": run_params,
                 "steps": action.get("steps") or []},
    }


def _status_action(state: ServerState, run_id: str | None, project: str = "") -> dict[str, Any]:
    rid = run_id
    if not rid:
        runs = state.list_runs(limit=1, project=project or None)
        if not runs:
            return {"type": "answer", "reply": "还没有运行记录。要不要先跑一个 quick-prelabel？"}
        rid = runs[0]["run_id"]
    detail = state.run_detail(rid)
    if project and detail.get("project") != project:
        return {"type": "answer", "reply": "当前项目没有这条运行记录。"}
    steps = detail.get("steps") or []
    done = sum(1 for s in steps if s.get("status") in ("succeeded", "cached", "skipped"))
    return {
        "type": "status",
        "run_id": rid,
        "status": detail.get("status"),
        "data": {
            "workflow": detail.get("workflow"),
            "duration_s": detail.get("duration_s"),
            "steps_done": done,
            "steps_total": len(steps),
            "failed": [s.get("id") for s in steps if s.get("status") == "failed"],
        },
    }


def _explain_action(
    state: ServerState, run_id: str | None, project: str = "", client: Any = None
) -> dict[str, Any]:
    rid = run_id
    if not rid:
        runs = [r for r in state.list_runs(limit=10, project=project or None) if r.get("status") == "failed"]
        if not runs:
            return {"type": "answer", "reply": "最近没有失败的运行，暂时不需要排查。"}
        rid = runs[0]["run_id"]
    if project and state.run_detail(rid).get("project") != project:
        return {"type": "answer", "reply": "当前项目没有这条运行记录。"}
    from ...agent.explain import explain_run

    run_dir = state.run_dir_for(rid)
    info = explain_run(run_dir, client=client)
    return {
        "type": "explain",
        "run_id": rid,
        "data": {
            "summary": info.get("summary"),
            "root_cause": info.get("root_cause"),
            "suggestions": info.get("suggestions") or [],
            "used_llm": bool(info.get("used_llm")),
        },
    }


def _review_action(
    state: ServerState, dataset: str | None, project: str = "", provider: str | None = None
) -> dict[str, Any]:
    """调用 agent.reviewer 对项目数据集做标注质量审阅（支持规则 + 可选 VLM）。"""
    if not project:
        return {"type": "answer", "reply": "请先选择一个项目，再指定要审阅的数据集。"}
    ds_name = (dataset or "").strip()
    available = _project_datasets(state, project)
    if not ds_name:
        if len(available) == 1:
            ds_name = available[0]
        elif available:
            listed = "、".join(f"`{d}`" for d in available[:6])
            return {"type": "answer", "reply": f"请说明要审阅哪个数据集，当前项目有：{listed}。"}
        else:
            return {"type": "answer", "reply": "当前项目还没有数据集可供审阅。"}
    if ds_name not in available:
        listed = "、".join(f"`{d}`" for d in available[:6])
        return {"type": "answer", "reply": f"找不到数据集 `{ds_name}`，当前项目可用：{listed or '无'}。"}

    from ...agent.reviewer import review_labels
    from ...shared.labels import ClassMap, load_labels

    ds_dir = state.projects.project_dir(project) / "datasets" / ds_name
    labels_dir = ds_dir / "labels"
    images_dir = ds_dir / "images"
    if not labels_dir.is_dir():
        return {"type": "answer", "reply": f"数据集 `{ds_name}` 还没有标签目录，无法审阅。"}
    classes = _dataset_classes(ds_dir)
    store = load_labels(labels_dir, class_map=ClassMap(classes) if classes else None, allow_empty=True)
    report = review_labels(
        store,
        images_dir=images_dir if images_dir.is_dir() else None,
        sample_vlm=0,
        config=state.config,
        provider=provider,
    )
    issues_raw = [i.to_dict() if hasattr(i, "to_dict") else i for i in (report.issues or [])]
    stats = dict(report.summary or {}) if isinstance(report.summary, dict) else {}
    sev = dict(report.by_severity or {})
    summary_text = (
        f"共审阅 {report.sample_count} 张图："
        f"错误 {sev.get('error', 0)}、警告 {sev.get('warning', 0)}、提示 {sev.get('info', 0)}"
    )
    return {
        "type": "review",
        "dataset": ds_name,
        "data": {
            "dataset": ds_name,
            "summary": summary_text,
            "stats": stats,
            "by_severity": sev,
            "issues": issues_raw[:15],
            "total_issues": len(issues_raw),
            "suggestions": list(report.suggestions or [])[:5],
            "used_vlm": bool(getattr(report, "provider_used", "")),
        },
    }


def _list_action(state: ServerState, what: str, project: str = "") -> dict[str, Any]:
    what = (what or "workflows").lower()
    if what == "skills":
        rows = [{"id": m["id"], "category": m["category"], "name": m["name"]} for m in state.registry.catalog()]
        return {"type": "list", "data": {"what": "skills", "items": rows[:40], "total": len(rows)}}
    if what == "runs":
        rows = state.list_runs(limit=10, project=project or None)
        return {"type": "list", "data": {"what": "runs", "items": rows, "total": len(rows)}}
    rows = [{"name": i["name"], "title": i.get("title"), "valid": i.get("valid")} for i in state.list_workflows()]
    return {"type": "list", "data": {"what": "workflows", "items": rows, "total": len(rows)}}


def _plan_action(state: ServerState, text: str, provider: str | None) -> dict[str, Any]:
    from ...agent.planner import plan_workflow

    result = plan_workflow(text, registry=state.registry, config=state.config, provider_name=provider)
    if result.spec is None:
        return {
            "type": "answer",
            "reply": "没能生成可校验的工作流：" + "；".join(result.issues[:3]) +
                     "。可以补充要处理的目录、用哪种标注方式（YOLO 权重 / VLM）再试。",
            "data": {"issues": result.issues},
        }
    saved: dict[str, Any] | None = None
    try:
        from ..workflow_persist import save_generated_workflow

        saved = save_generated_workflow(state, result.yaml_text, result.spec.name)
    except Exception:  # noqa: BLE001 - 保存失败不阻断草案返回
        saved = None
    return {
        "type": "plan",
        "data": {
            "yaml": result.yaml_text,
            "spec": result.spec.model_dump(mode="json"),
            "used_fallback": result.used_fallback,
            "attempts": result.attempts,
            "saved": saved,
        },
    }


def _execute(state: ServerState, action: dict[str, Any] | None, message: str, provider: str | None,
             project: str = "", client: Any = None) -> dict[str, Any]:
    if not action:
        return {"type": "answer", "reply": "（模型没有给出动作）"}
    kind = (action.get("type") or "answer").lower()
    try:
        if kind == "task":
            return _task_action(state, project, action)
        if kind == "plan":
            return _plan_action(state, action.get("text") or message, provider)
        if kind == "run":
            return _run_action(state, action, project)
        if kind == "pipeline":
            return _pipeline_action(state, action, project)
        if kind == "status":
            return _status_action(state, action.get("run_id"), project)
        if kind == "explain":
            return _explain_action(state, action.get("run_id"), project, client=client)
        if kind == "review":
            return _review_action(state, action.get("dataset"), project, provider=provider)
        if kind == "list":
            return _list_action(state, action.get("what") or "workflows", project)
    except (ApiError, InvalidInputError, VisionAgentError) as exc:
        return {"type": "answer", "reply": f"执行失败：{exc}"}
    except Exception as exc:  # noqa: BLE001
        return {"type": "answer", "reply": f"执行失败：{type(exc).__name__}: {exc}"}
    return {"type": "answer", "reply": str(action.get("reply") or "")}


# --------------------------------------------------------------------------- #
# 解析模型输出
# --------------------------------------------------------------------------- #
def _parse_action(text: str) -> tuple[str, dict[str, Any] | None]:
    """从模型输出里抽 {reply, action}；复用 agent.llm.extract_json 容忍前后文本与多段围栏。"""
    from ...agent.llm import extract_json

    raw = (text or "").strip()
    if not raw:
        return "", None
    try:
        data = extract_json(raw)
    except Exception:  # noqa: BLE001
        return "", None
    if isinstance(data, dict):
        reply = str(data.get("reply") or "").strip()
        action = data.get("action")
        return reply, (action if isinstance(action, dict) else None)
    return "", None


def _summarize(action: dict[str, Any]) -> str:
    kind = action.get("type")
    if kind == "pipeline":
        steps = " → ".join(str(s) for s in (action.get("steps") or []))
        text = f"已启动训练管线：{steps}，run_id：`{action.get('run_id')}`"
        if action.get("note"):
            text = f"{action['note']}\n{text}"
        return text
    if kind == "task":
        text = (f"已启动任务：`{action.get('dataset')}` → `{action.get('save_as')}`"
                f"（{action.get('model')}），run_id：`{action.get('run_id')}`")
        if action.get("note"):
            text += f"\n{action['note']}"
        return text
    if kind == "run":
        return f"已启动 `{action.get('workflow')}`，run_id：`{action.get('run_id')}`"
    if kind == "status":
        d = action.get("data") or {}
        return (f"`{action.get('run_id')}` 状态：{action.get('status')}，"
                f"步骤 {d.get('steps_done')}/{d.get('steps_total')}"
                + (f"，失败步骤：{', '.join(d.get('failed') or [])}" if d.get("failed") else ""))
    if kind == "explain":
        d = action.get("data") or {}
        return f"根因：{d.get('root_cause') or d.get('summary') or '（无）'}"
    if kind == "review":
        d = action.get("data") or {}
        ds_label = d.get("dataset") or ""
        total_issues = d.get("total_issues", 0)
        summary_text = d.get("summary") or f"发现 {total_issues} 项问题"
        return f"审阅 `{ds_label}` 完成：{summary_text}"
    if kind == "plan":
        d = action.get("data") or {}
        return ("已生成工作流草案（模板降级）" if d.get("used_fallback") else "已生成工作流草案") + \
               "，点开卡片查看 YAML"
    if kind == "list":
        d = action.get("data") or {}
        return f"共 {d.get('total', 0)} 项"
    return ""


@router.post("/agent/chat")
def chat(body: ChatBody, state: ServerState = Depends(get_state)) -> dict[str, Any]:
    message = (body.message or "").strip()
    if not message:
        raise ApiError("message 不能为空", 400)

    t0 = time.time()
    used_fallback = False
    reply = ""
    action: dict[str, Any] | None = None
    provider_name = body.provider or state.config.default_provider
    project = (body.project or "").strip()

    # 规则初判。查询类（状态/解释/清单）直接给答案，不走模型；
    # 任务类和训练管线属于"要做动作"的判断，交给模型复核一次再执行——
    # 规则只认关键词，模型能看出「用户其实要的是训练，不是自动标注」。
    rule = _rule_action(message, state, project)
    rule_kind = str(rule.get("type") or "")
    if rule_kind in ("status", "explain", "list", "review"):
        explain_client = None
        if rule_kind == "explain":
            try:
                from ...agent.llm import build_client

                pcfg = state.config.provider(provider_name)
                if pcfg.kind != "mock":
                    explain_client = build_client(pcfg, state.config.resolve_api_key(pcfg))
            except Exception:  # noqa: BLE001 - 失败则回退规则解释
                explain_client = None
        result = _execute(state, rule, message, provider_name, project, client=explain_client)
        return {
            "reply": result.get("reply") or _summarize(result) or "好的",
            "actions": [result],
            "provider": "rule",
            "used_fallback": False,
            "error": None,
            "elapsed_ms": round((time.time() - t0) * 1000),
            "message": message,
        }
    candidate = rule if rule_kind in ("task", "pipeline") else None

    client = None
    llm_error: str | None = None
    try:
        from ...agent.llm import build_client

        pcfg = state.config.provider(provider_name)
        if pcfg.kind == "mock" and not (pcfg.extra or {}).get("mock_text"):
            # mock 且没脚本：这是"本来就不打算用模型"，不算故障
            llm_error = None
        else:
            client = build_client(pcfg, state.config.resolve_api_key(pcfg))
    except Exception as exc:  # noqa: BLE001 - 配置问题要让用户看到，不能吞掉
        client = None
        llm_error = f"模型客户端初始化失败（provider={provider_name}）：{type(exc).__name__}: {exc}"

    if client is not None and getattr(client, "available", True):
        try:
            brief = _workflow_brief(state)
            history = [
                {"role": m.role, "content": m.content[:800]}
                for m in body.history[-MAX_HISTORY:]
            ]
            # 折中：把规则的初判一起交给模型，让它确认或纠正，
            # 而不是要么完全信规则、要么完全信模型。
            hint = ""
            if candidate is not None:
                safe = {k: candidate.get(k) for k in
                        ("type", "dataset", "save_as", "steps", "params", "note")
                        if candidate.get(k) is not None}
                if candidate.get("model"):
                    # 只给用户看得懂的名字，绝对路径会让模型误判成"编造"
                    safe["model"] = Path(str(candidate["model"])).name
                hint = ("\n系统按规则初判为：" + json.dumps(safe, ensure_ascii=False) +
                        "\n请核对：对就沿用（可用 type=pipeline 表示多步流程），"
                        "错就给出正确的 action。只回答最终结论。\n")
            prompt = (f"用户说：{message}\n"
                      + (f"\n最近对话：{json.dumps(history, ensure_ascii=False)}\n" if history else "")
                      + hint
                      + "\n当前页面上下文：无。请按 JSON 协议回答。")
            resp = client.chat(
                prompt,
                system=_system_prompt(
                    brief,
                    _recent_runs(state, project=project),
                    body.allow_run,
                    _project_datasets(state, project),
                    _local_weight_names(state, project),
                    _skill_brief(state),
                ),
                max_tokens=900, temperature=0.2, json_mode=True,
            )
            reply, action = _parse_action(resp.text)
            if action is not None and str(action.get("type") or "").lower() == "pipeline":
                if (candidate or {}).get("type") == "pipeline":
                    # 规则也排出了管线：沿用规则那份，模型自己拼的 yaml 不执行
                    action = candidate
                else:
                    # 规则没排出来，但模型认为这是多步流程。别把它的理解丢掉
                    # （以前这里直接置空，用户只会看到一句"我可以帮你…"）。
                    # 改走 planner：生成 YAML → 编译校验 → 失败回灌重试 → 产出草案。
                    action = {"type": "plan", "text": message}
            elif (action is not None and str(action.get("type") or "").lower() == "plan"
                  and (candidate or {}).get("type") == "pipeline"):
                # 规则已经能排出可执行的管线，就别退化成「草案」让人再点一次：
                # 同一句话有时自动跑、有时要手动点，最容易被当成「没反应」。
                action = candidate
            if not reply and action is None and candidate is None:
                llm_error = "模型返回的内容里没有可解析的 reply/action（可能被截断或没按 JSON 输出）"
        except Exception as exc:  # noqa: BLE001
            reply = ""
            action = None
            used_fallback = True
            llm_error = f"调用模型失败（provider={provider_name}）：{type(exc).__name__}: {exc}"

    if action is None:
        # 模型没给动作（或不可用）→ 用规则初判；都没有才当普通提问
        action = candidate if candidate is not None else _rule_action(message, state, project)
        used_fallback = True
    elif str(action.get("type") or "").lower() == "answer":
        # 模型说"没看懂"时，用规则兜底再试一次（常见于"有哪些工作流"这类短句）
        weak = ("没看懂", "没理解", "抱歉", "不太明白", "无法理解", "不清楚你的意思")
        if any(w in reply for w in weak):
            fallback = _rule_action(message, state, project)
            if str(fallback.get("type") or "") != "answer":
                action = fallback
                used_fallback = True
        elif any(k in message for k in ("打标", "预标注", "伪标签", "训练", "导出", "体检", "报告")):
            # 用户在描述流程但没给路径：直接生成草案比空回答有用
            plan = _plan_action(state, message, provider_name)
            if plan.get("type") == "plan":
                action = plan
                used_fallback = True
                reply = (reply + "\n（已按你的描述生成草案，补上图片路径就能直接跑）").strip()

    act_kind = str(action.get("type") or "").lower()
    if act_kind in ("task", "run", "pipeline") and not body.allow_run:
        label_map = {"task": "自动标注任务", "run": "工作流运行", "pipeline": "多步训练/导出管线"}
        result = {
            "type": "answer",
            "reply": f"识别到这是一个「{label_map.get(act_kind, act_kind)}」，但当前对话关闭了自动执行；打开自动执行或到「工作流」页手动运行。",
            "data": {act_kind: action},
        }
    else:
        result = _execute(state, action, message, provider_name, project, client=client)

    # 降级时仍给兜底回答，但 error 字段会带着失败原因一起返回，
    # 由前端显式提示「模型调用失败」，不让用户误以为这是模型答复
    final_reply = reply or result.get("reply") or _summarize(result)

    return {
        "reply": final_reply,
        "actions": [result],
        "provider": provider_name,
        "used_fallback": used_fallback,
        "error": llm_error,
        "elapsed_ms": round((time.time() - t0) * 1000),
        "message": message,
    }