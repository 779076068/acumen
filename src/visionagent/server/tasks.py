"""一句话任务：把「用某模型跑某数据集并另存为新数据集」编排成可执行工作流。

与 agent.planner 的区别：planner 只产出草案、不执行；task 是确定性的编排 + 执行 + 完成后处理，
用于用户明确要求「跑完并另存/出报告」的场景，避免模型自由发挥导致步骤缺失。
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..kernel.errors import InvalidInputError

TASK_KIND = "autolabel-dataset"
TASK_FILE = "task.json"
WORKFLOW_NAME = "autolabel-dataset"

# 模型名允许分隔符：yolo26s / yolov26s / yolo-26s / yolo_26_s / YOLO26S
# 这些在用户和模型嘴里都是同一个东西，别因为多了个连字符就识别不出来。
_MODEL_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])((?:yolo|yolov)[-_ ]?\d{1,3}[-_ ]?[a-z]?(?:\.pt|\.onnx|\.engine)?)(?![A-Za-z0-9])",
    re.I,
)
_CLOUD_TOKEN = re.compile(r"(?<![A-Za-z0-9])(vlm-\d+b)(?![A-Za-z0-9])", re.I)
_MODEL_PATH = re.compile(r"[A-Za-z]:[\\/][^\s，,。；;\"'）)]+\.(?:pt|onnx|engine)\b", re.I)
_SAVE_AS = re.compile(
    r"(?:另存为|另存成|保存为|存为|输出为|输出到|命名为)\s*[「『\"']?"
    r"([A-Za-z0-9._\-\u4e00-\u9fa5]{1,64})",
)
_SAVE_SUFFIX = re.compile(r"(数据集|目录|文件夹)$", re.S)
_BAD_NAME = re.compile(r"[^\w.\-\u4e00-\u9fa5]")


def normalize_model(text: str) -> str:
    """把 yolo26s 规范成 yolo26s.pt；vlm-2b/vlm-4b 原样返回；路径原样返回。"""
    raw = str(text or "").strip().strip('"').strip("'")
    if not raw:
        return ""
    if re.search(r"vlm-\d+b", raw, re.I):
        return raw.lower()
    if re.search(r"\.(pt|onnx|engine)$", raw, re.I):
        return raw
    return raw + ".pt"


def normalize_name(text: str) -> str:
    name = _SAVE_SUFFIX.sub("", str(text or "").strip().strip('"').strip("'"))
    name = _BAD_NAME.sub("-", name).strip(".-")
    return name[:64]


_SAMPLE_RE = re.compile(
    r"(?:随机|随便|任意)?\s*(?:抽取|抽|挑|选|采样|sample)\s*(?:出)?\s*(\d{1,5})\s*(?:张|幅|个)?"
    r"|(\d{1,5})\s*张(?:图|图片)?",
)


def parse_sample_size(text: str) -> int:
    """从话里找出「要几张」；没提就返回 0（表示整个数据集）。

    一句话里出现多个数量（「抽取 40 张…对这 20 张标注」）时取**最小**的那个：
    那才是真正要标注、要落进数据集的张数，不会白跑 VLM 调用。
    """
    counts: list[int] = []
    for match in _SAMPLE_RE.finditer(str(text or "")):
        raw = match.group(1) or match.group(2)
        if not raw:
            continue
        value = int(raw)
        if 0 < value <= 100000:
            counts.append(value)
    return min(counts) if counts else 0


def detect_task(message: str, datasets: list[str], project: str = "") -> dict[str, Any] | None:
    """从自然语言里识别「模型 + 数据集 + 另存为」任务；不是这类请求就返回 None。

    判定要求足够具体，避免把普通提问误当成任务：必须点名一个已知数据集，
    并且同时给出模型名/权重路径（或明确说 mock）。
    """
    if not project or not datasets:
        return None
    text = str(message or "")
    low = text.lower()

    # 先解析“另存为 X”，并从数据集匹配文本里移除，避免 X 里包含旧数据集名时选错。
    save_as = ""
    save_match = _SAVE_AS.search(text)
    match_text = text
    if save_match:
        save_as = normalize_name(save_match.group(1))
        match_text = (text[:save_match.start()] + " " + text[save_match.end():])
    low_match = match_text.lower()

    dataset = ""
    for name in sorted(datasets, key=len, reverse=True):
        if name and name.lower() in low_match:
            dataset = name
            break
    if not dataset:
        return None

    model = ""
    path_match = _MODEL_PATH.search(text)
    if path_match:
        model = path_match.group(0)
    else:
        cloud = _CLOUD_TOKEN.search(text)
        if cloud:
            model = normalize_model(cloud.group(1))
        else:
            token = _MODEL_TOKEN.search(text)
            if token:
                model = normalize_model(token.group(1))
    wants_mock = any(k in low for k in ("mock", "演示", "没有权重", "无权重"))
    if not model and not wants_mock:
        return None

    if save_as and save_as.lower() == dataset.lower():
        save_as = ""

    params: dict[str, Any] = {"backend": "mock"} if wants_mock and not model else {}
    conf = re.search(r"(?:conf|置信度|阈值)\s*[=:：]?\s*(0?\.\d+|\d{1,2}%)", low)
    if conf:
        value = conf.group(1)
        params["conf"] = round(float(value[:-1]) / 100, 4) if value.endswith("%") else float(value)
    # 「随机抽取 40 张」「抽 40 张图」：只标这些，不要把整个数据集跑一遍
    sample = parse_sample_size(text)
    if sample:
        params["sample_size"] = sample
    return {
        "dataset": dataset,
        "model": model or "yolo11n.pt",
        "save_as": save_as,
        "params": params,
    }


def build_workflow_yaml(*, title: str = "自动标注并另存数据集") -> str:
    """确定性的四步工作流：标注 → 校验 → 打包数据集 → 报告。

    生成的 YAML 不绑定具体数据集路径，因此可以直接保存到 config/workflows/ 复用。
    """
    return f"""apiVersion: visionagent/v1
kind: Workflow
name: {WORKFLOW_NAME}
title: {title}
group: 自动标注
description: 用指定 YOLO 权重批量标注数据集，校验标签，打包为新数据集版本，并生成可离线打开的 HTML 报告。
inputs:
  images:
    type: image_dir
    required: true
  model:
    type: model
    default: yolo11n.pt
params:
  conf: 0.25
  imgsz: 640
  backend: auto
  save_as: autolabel-dataset
  report_title: 自动标注报告
  sample_size: 0
  sample_seed: 42
steps:
  - id: sample
    name: 抽样
    skill: dataset.scan
    with:
      source: "${{inputs.images}}"
    params:
      recursive: true
      dedupe: true
      limit: "${{params.sample_size}}"
      shuffle: true
      seed: "${{params.sample_seed}}"
  - id: detect
    name: 批量标注
    skill: autolabel.yolo
    with:
      images: "${{steps.sample.outputs.images}}"
      model: "${{inputs.model}}"
    params:
      conf: "${{params.conf}}"
      imgsz: "${{params.imgsz}}"
      backend: "${{params.backend}}"
      save_preview: true
  - id: check
    name: 标签校验
    skill: label.validate
    with:
      labels: "${{steps.detect.outputs.labels}}"
    continue_on_error: true
  - id: pack
    name: 另存数据集
    skill: dataset.ingest
    with:
      images: "${{steps.sample.outputs.images}}"
      labels: "${{steps.detect.outputs.labels}}"
    params:
      name: "${{params.save_as}}"
      link_mode: hardlink
  - id: report
    name: 生成报告
    skill: viz.report
    with:
      images: "${{steps.sample.outputs.images}}"
      labels: "${{steps.detect.outputs.labels}}"
      preview: "${{steps.detect.outputs.preview}}"
    params:
      title: "${{params.report_title}}"
      max_gallery: 12
outputs:
  labels: "${{steps.detect.outputs.labels}}"
  dataset: "${{steps.pack.outputs.dataset}}"
  report: "${{steps.report.outputs.html}}"
"""


def build_ultralytics_workflow_yaml(*, title: str = "Ultralytics VLM 自动标注并另存数据集") -> str:
    """托管 VLM 版本：零样本标注 → 校验 → 打包数据集 → 报告。"""
    return f"""apiVersion: visionagent/v1
kind: Workflow
name: autolabel-ultralytics
title: {title}
group: 自动标注
description: 调用 Ultralytics Platform 的 VLM1（2B/4B）按类别描述零样本标注，校验后打包为新数据集并生成 HTML 报告。
inputs:
  images:
    type: image_dir
    required: true
  classes:
    type: json
    required: true
    description: 类别名或描述列表，如 ["划痕", "脏污", "漏泡"]
params:
  model: vlm-2b
  max_images: 0
  requests_per_minute: 18
  save_preview: true
  save_as: autolabel-ultralytics
  report_title: Ultralytics VLM 标注报告
  sample_size: 0
  sample_seed: 42
steps:
  - id: sample
    name: 抽样
    skill: dataset.scan
    with:
      source: "${{inputs.images}}"
    params:
      recursive: true
      dedupe: true
      limit: "${{params.sample_size}}"
      shuffle: true
      seed: "${{params.sample_seed}}"
  - id: detect
    name: 云端零样本标注
    skill: autolabel.ultralytics
    with:
      images: "${{steps.sample.outputs.images}}"
      class_names: "${{inputs.classes}}"
    params:
      model: "${{params.model}}"
      max_images: "${{params.max_images}}"
      requests_per_minute: "${{params.requests_per_minute}}"
      save_preview: "${{params.save_preview}}"
  - id: check
    name: 标签校验
    skill: label.validate
    with:
      labels: "${{steps.detect.outputs.labels}}"
    continue_on_error: true
  - id: pack
    name: 另存数据集
    skill: dataset.ingest
    with:
      images: "${{steps.sample.outputs.images}}"
      labels: "${{steps.detect.outputs.labels}}"
    params:
      name: "${{params.save_as}}"
      link_mode: hardlink
  - id: report
    name: 生成报告
    skill: viz.report
    with:
      images: "${{steps.sample.outputs.images}}"
      labels: "${{steps.detect.outputs.labels}}"
      preview: "${{steps.detect.outputs.preview}}"
    params:
      title: "${{params.report_title}}"
      max_gallery: 12
outputs:
  labels: "${{steps.detect.outputs.labels}}"
  dataset: "${{steps.pack.outputs.dataset}}"
  report: "${{steps.report.outputs.html}}"
"""


def _dataset_classes(dataset_dir: Path) -> list[str]:
    path = dataset_dir / "classes.txt"
    if not path.is_file():
        return []
    try:
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError:
        return []


# --------------------------------------------------------------------------- #
# 任务记录（runs/<id>/task.json，便于运行详情与助手回查）
# --------------------------------------------------------------------------- #
def task_path(run_dir: str | Path) -> Path:
    return Path(run_dir) / TASK_FILE


def read_task(run_dir: str | Path) -> dict[str, Any] | None:
    path = task_path(run_dir)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def write_task(run_dir: str | Path, payload: dict[str, Any]) -> None:
    path = task_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_task_if_absent(run_dir: str | Path, payload: dict[str, Any]) -> None:
    if task_path(run_dir).exists():
        return
    write_task(run_dir, payload)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# 执行
# --------------------------------------------------------------------------- #
def start_task(
    state: Any,
    *,
    project: str,
    dataset: str,
    model: str,
    save_as: str = "",
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """校验 → 编译 → 启动运行；成功后回调把结果发布成项目数据集。"""
    from .state import ApiError, NotFound

    project = (project or "").strip()
    if not project:
        raise ApiError("请先选择一个项目，再让我跑数据集。", 400)
    assets = state.projects.assets(project)
    target = next((item for item in assets.get("datasets", []) if item.get("name") == dataset), None)
    if target is None:
        names = ", ".join(item.get("name", "") for item in assets.get("datasets", [])[:8]) or "（无）"
        raise NotFound(f"项目里没有数据集 `{dataset}`；可用：{names}")

    dataset_dir = Path(str(target.get("path") or ""))
    images_dir = dataset_dir / "images"
    images = images_dir if images_dir.is_dir() else dataset_dir
    if not images.is_dir():
        raise ApiError(f"数据集目录不可用：{dataset_dir}", 400)

    save_name = normalize_name(save_as) if save_as else ""
    normalized_model = normalize_model(model)
    cloud = bool(re.search(r"vlm-\d+b", normalized_model, re.I))
    workflow_name = "autolabel-ultralytics" if cloud else WORKFLOW_NAME
    if cloud:
        classes = _dataset_classes(dataset_dir)
        if not classes:
            raise ApiError(
                f"数据集 {dataset} 没有 classes.txt，无法确定零样本类别；"
                "请先给数据集写类别表，或在运行时传入 classes。",
                400,
            )
        task_params = {
            "model": normalized_model,
            "max_images": 0,
            "requests_per_minute": 18,
            "save_preview": True,
            "save_as": save_name or f"{dataset}-autolabel",
            "report_title": f"{dataset} · Ultralytics VLM 标注报告",
        }
    else:
        task_params = {
            "conf": 0.25,
            "imgsz": 640,
            "backend": "auto",
            "save_as": save_name or f"{dataset}-autolabel",
            "report_title": f"{dataset} · 自动标注报告",
        }
    task_params.update({k: v for k, v in (params or {}).items() if v is not None})
    if cloud:
        task_params["model"] = normalized_model

    yaml_text = build_ultralytics_workflow_yaml() if cloud else build_workflow_yaml()
    spec = state.resolve_workflow(yaml_text)
    state.validate_params(spec, task_params)
    state.compile_spec(spec)

    saved_workflow: dict[str, Any] | None = None
    try:
        from .workflow_persist import save_generated_workflow

        saved_workflow = save_generated_workflow(state, yaml_text, workflow_name)
    except Exception:  # noqa: BLE001 - 保存失败不应阻止执行
        saved_workflow = None

    payload = {
        "kind": TASK_KIND,
        "dataset": dataset,
        "save_as": task_params["save_as"],
        "model": normalized_model,
        "status": "running",
        "started_at": _now(),
        "saved_workflow": saved_workflow,
    }
    from ..workflow.executor import WorkflowRunner

    run_dir = Path(state.config.runs_dir)
    run_id = WorkflowRunner.new_run_id(workflow_name)
    payload["run_id"] = run_id
    # 不能提前创建 run 目录（start_run 会拒绝已存在的 run_id），
    # 启动后仅在回调尚未写入结果时补一条 running 记录。
    run_inputs = {"images": str(images)}
    if cloud:
        run_inputs["classes"] = classes
    else:
        run_inputs["model"] = normalized_model
    handle = state.start_run(
        spec,
        inputs=run_inputs,
        params=task_params,
        run_id=run_id,
        project=project,
        on_finish=lambda finished: _publish(state, finished, project, payload),
    )
    write_task_if_absent(run_dir / handle.run_id, payload)
    return {
        "type": "task",
        "run_id": handle.run_id,
        "workflow": spec.title or spec.name,
        "dataset": dataset,
        "save_as": payload["save_as"],
        "model": payload["model"],
        "status": "running",
        "saved_workflow": saved_workflow,
        "data": {"params": task_params},
    }


def _resolve_output(run_dir: Path, value: Any) -> Path | None:
    if not value:
        return None
    # 工作流输出是 Artifact（dict：root + 相对 path），也兼容纯路径字符串。
    if isinstance(value, dict):
        root = value.get("root")
        relative = value.get("path")
        if root and relative:
            path = Path(str(root)) / str(relative)
        elif relative:
            path = Path(str(relative))
        else:
            return None
    else:
        path = Path(str(value))
    if not path.is_absolute():
        path = run_dir / path
    return path if path.exists() else None


def _publish(state: Any, handle: Any, project: str, payload: dict[str, Any]) -> None:
    """运行结束后：把打包目录发布为项目数据集，并把报告链接写进 task.json。"""
    import logging

    logger = logging.getLogger(__name__)
    run_dir = Path(state.config.runs_dir) / handle.run_id
    record = dict(payload)
    record["run_id"] = handle.run_id
    record["finished_at"] = _now()
    record["status"] = "failed" if getattr(handle, "status", "") != "succeeded" else "done"
    if record["status"] == "failed":
        record["error"] = str(getattr(handle, "error", "") or "运行未成功")
        write_task(run_dir, record)
        return

    try:
        # 数据集已由 ServerState 在运行结束时统一发布，这里只复用结果
        published = getattr(handle, "published", None)
        if not published:
            raise InvalidInputError("运行时没有产出可发布的数据集")
        if published.get("error"):
            raise InvalidInputError(str(published["error"]))
        record["published"] = published
    except Exception as exc:  # noqa: BLE001 - 发布失败不应抹掉运行结果
        logger.exception("任务 %s 发布数据集失败", handle.run_id)
        record["status"] = "publish_failed"
        record["error"] = f"{type(exc).__name__}: {exc}"

    try:
        detail = state.run_detail(handle.run_id)
        artifacts = detail.get("artifacts") or []
        report = next(
            (item for item in artifacts
             if str(item.get("path", "")).lower().endswith(".html") and item.get("url")),
            None,
        )
        if report:
            record["report"] = {"path": report.get("path"), "url": report.get("url")}
        record["summary"] = {
            "steps": detail.get("step_count"),
            "artifacts": detail.get("artifact_count"),
            "duration_s": detail.get("duration_s"),
        }
    except Exception:  # noqa: BLE001
        logger.debug("任务 %s 读取产物失败", handle.run_id, exc_info=True)

    write_task(run_dir, record)