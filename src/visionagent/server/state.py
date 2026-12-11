"""Web 控制台的服务端状态层。

职责：
    * 持有 PlatformConfig 与 SkillRegistry（加载失败时降级为“空注册表 + load_errors”）
    * 工作流目录的读取 / 解析 / 编译校验
    * 后台运行的线程管理（线程安全、daemon、同一 run_id 不重复执行）
    * 运行目录读取、事件增量读取（长轮询）、取消、删除、产物索引
    * 路径安全解析（允许根、`..`、UNC、符号链接）

本模块不依赖 FastAPI（除了错误类型上的 status_code 约定），便于单测直接调用。
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import time
from datetime import datetime, timezone
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import yaml

from ..kernel.config import PlatformConfig
from ..kernel.contracts import RunRecord, utcnow
from ..kernel.errors import (
    InvalidInputError,
    VisionAgentError,
    WorkflowValidationError,
)
from ..kernel.registry import SkillRegistry
from ..workflow.compile import CompiledWorkflow, compile_workflow
from ..workflow.executor import WorkflowRunner
from ..workflow.spec import WorkflowSpec, load_workflow, parse_workflow
from ..workflow.state import RunStore
from .auth import SessionSigner, UserStore
from .projects import ProjectStore
from .tasks import read_task as _read_task

LOGGER = logging.getLogger(__name__)

# 随仓库发布的示例工作流：删除需要显式 force，避免误删文档里引用的流程
BUILTIN_WORKFLOWS: frozenset[str] = frozenset({
    "hello", "quick-prelabel", "vlm-bootstrap", "audit-labels",
    "dataset-audit", "train-from-labels", "agent-plan",
})

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff", ".avif"}
TERMINAL_STATUSES = {"succeeded", "failed", "cancelled", "partial"}
_WIN_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]")
# 这些键在响应里一律剔除：内部绝对路径 / 环境快照
_HIDDEN_KEYS = {"root", "abs_path", "run_dir", "executable", "cwd", "home", "git_commit"}


# --------------------------------------------------------------------------- #
# API 错误：带 HTTP 状态的平台异常
# --------------------------------------------------------------------------- #
class ApiError(VisionAgentError):
    """可预期的 API 错误，由 app.py 的异常处理器转成 JSON 响应。"""

    kind = "api_error"
    status_code = 400

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        *,
        issues: list[dict[str, Any]] | None = None,
        extra: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        self.issues = issues or []
        self.extra = extra or {}


class PathDenied(ApiError):
    """路径越界/穿越/符号链接逃逸。"""

    kind = "path_denied"
    status_code = 403


class NotFound(ApiError):
    kind = "not_found"
    status_code = 404


class Conflict(ApiError):
    kind = "conflict"
    status_code = 409


# --------------------------------------------------------------------------- #
# 空注册表：极端情况下 SkillRegistry 构造也失败时兜底，保证 UI 不 500
# --------------------------------------------------------------------------- #
class _EmptyRegistry:
    load_errors = [{"package": "visionagent.skills", "error": "Skill 注册表不可用"}]

    def catalog(self) -> list[dict[str, Any]]:
        return []

    def ids(self) -> list[str]:
        return []

    def manifests(self) -> list[Any]:
        return []

    def all(self) -> list[Any]:
        return []

    def by_category(self) -> dict[str, list[Any]]:
        return {}

    def get(self, skill_id: str):
        raise InvalidInputError(f"未注册的 skill：{skill_id}")

    def validate(self) -> list[str]:
        return ["Skill 注册表不可用"]

    def __contains__(self, skill_id: str) -> bool:
        return False

    def __len__(self) -> int:
        return 0


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------- #
def jsonable(value: Any) -> Any:
    """把任意值转成可 JSON 序列化的结构（Artifact/Path/Undefined 等）。"""
    from ..kernel.contracts import Artifact

    if type(value).__name__ in ("PydanticUndefinedType", "UndefinedType"):
        # pydantic 的“未设置默认值”哨兵，不能进 JSON（kernel 的 manifest.defaults 可能带上）
        return None
    if isinstance(value, Artifact):
        return value.model_dump()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "model_dump"):
        try:
            return jsonable(value.model_dump())
        except Exception:  # pragma: no cover - 防御
            return str(value)
    return str(value)


def _type_name(value: Any) -> str:
    if isinstance(value, bool):
        return "布尔值"
    if isinstance(value, int):
        return "整数"
    if isinstance(value, float):
        return "数字"
    if isinstance(value, str):
        return "字符串"
    if isinstance(value, list):
        return "数组"
    if isinstance(value, dict):
        return "对象"
    return type(value).__name__


def _type_matches(value: Any, default: Any) -> bool:
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, int):
        return isinstance(value, int) and not isinstance(value, bool)
    if isinstance(default, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if isinstance(default, str):
        return isinstance(value, str)
    if isinstance(default, list):
        return isinstance(value, list)
    if isinstance(default, dict):
        return isinstance(value, dict)
    return True


def _strip_load_errors(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """load_errors 只保留 package/error，去掉 traceback（可能含绝对路径）。"""
    out = []
    for item in errors or []:
        if not isinstance(item, dict):
            out.append({"package": "?", "error": str(item)})
            continue
        out.append({
            "package": str(item.get("package") or "?"),
            "error": str(item.get("error") or ""),
        })
    return out


# --------------------------------------------------------------------------- #
# 后台运行句柄
# --------------------------------------------------------------------------- #
@dataclass
class ActiveRun:
    run_id: str
    workflow: str
    project: str = ""
    cancel: threading.Event = field(default_factory=threading.Event)
    cond: threading.Condition = field(default_factory=threading.Condition)
    finished: bool = False
    started_monotonic: float = field(default_factory=time.monotonic)
    thread: threading.Thread | None = None
    result: Any = None
    # 活动运行的“内存读模型”：避免轮询时读取 run.json 与执行器的原子替换抢文件
    status: str = "pending"
    record: RunRecord | None = None
    spec: WorkflowSpec | None = None
    resolved_inputs: dict[str, Any] = field(default_factory=dict)
    merged_params: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    outputs: dict[str, Any] = field(default_factory=dict)
    step_events: dict[str, dict[str, Any]] = field(default_factory=dict)
    on_finish: Any = None
    # 运行结束后自动发布到项目的数据集（没有则为 None）
    published: dict[str, Any] | None = None

    def notify(self, _event: Any = None) -> None:
        """EventLogger 观察者：唤醒等待新事件的长轮询请求。"""
        with self.cond:
            self.cond.notify_all()


def _artifact_path(run_dir: Path, value: Any) -> Path | None:
    """把工作流输出（Artifact dict 或路径字符串）解析成绝对路径。"""
    if not value:
        return None
    if isinstance(value, dict):
        root = value.get("root")
        relative = value.get("path")
        if root and relative:
            return Path(str(root)) / str(relative)
        if relative:
            path = Path(str(relative))
            return path if path.is_absolute() else run_dir / path
        return None
    path = Path(str(value))
    return path if path.is_absolute() else run_dir / path


def _resolve_dataset_output(run_dir: Path, handle: "ActiveRun") -> Path | None:
    """找出这次运行产出的数据集目录：先看输出，再看 dataset 类产物。"""
    outputs = handle.outputs or {}
    for key in ("dataset", "datasets"):
        resolved = _artifact_path(run_dir, outputs.get(key))
        if resolved is not None and resolved.is_dir():
            return resolved
    result = handle.result
    for artifact in getattr(result, "artifacts", []) or []:
        kind = str(getattr(artifact, "kind", "") or "")
        if kind != "dataset":
            continue
        resolved = _artifact_path(run_dir, {"root": getattr(artifact, "root", None), "path": getattr(artifact, "path", None)})
        if resolved is not None and resolved.is_dir():
            return resolved
    return None


# --------------------------------------------------------------------------- #
# ServerState
# --------------------------------------------------------------------------- #
class ServerState:
    """进程内单例状态（每个 create_app 一个）。"""

    def __init__(self, config: PlatformConfig):
        self.config = config
        self.started_at = time.time()
        self._lock = threading.RLock()
        self._active: dict[str, ActiveRun] = {}
        self._registry: SkillRegistry | Any = _EmptyRegistry()
        self._registry_error: str | None = None
        self._project_store: ProjectStore | None = None
        self._users: UserStore | None = None
        self._signer: SessionSigner | None = None
        try:
            self.config.ensure_dirs()
        except OSError as exc:  # pragma: no cover - 只读/权限异常时不应阻止启动
            LOGGER.warning("创建平台目录失败：%s", exc)
        self.reload_registry()

    # -- 项目 -------------------------------------------------------------
    @property
    def projects(self) -> ProjectStore:
        if self._project_store is None:
            self._project_store = ProjectStore(
                self.config.projects_dir, self.config.runs_dir
            ).ensure()
        return self._project_store

    # -- 用户与会话 -------------------------------------------------------
    @property
    def users(self) -> UserStore:
        if self._users is None:
            self._users = UserStore(self.config.users_path)
        return self._users

    @property
    def signer(self) -> SessionSigner:
        if self._signer is None:
            self._signer = SessionSigner(self.config.session_secret_path)
        return self._signer

    def project(self, pid: str):
        return self.projects.get(pid)

    # -- 注册表 -----------------------------------------------------------
    def reload_registry(self) -> Any:
        """重新发现 skills；任何加载异常都降级为空注册表 + load_errors。"""
        try:
            registry: Any = SkillRegistry()
        except Exception as exc:  # noqa: BLE001 - 加载失败必须优雅展示
            LOGGER.exception("SkillRegistry 构造失败，降级为空注册表")
            self._registry_error = f"{type(exc).__name__}: {exc}"
            try:
                registry = SkillRegistry(autoload=False)
                registry.load_errors.append({
                    "package": "visionagent.skills",
                    "error": f"注册表自动发现失败：{self._registry_error}",
                })
            except Exception:  # pragma: no cover - 极端兜底
                registry = _EmptyRegistry()
        else:
            self._registry_error = None
        with self._lock:
            self._registry = registry
        for err in _strip_load_errors(getattr(registry, "load_errors", [])):
            LOGGER.warning("skill 加载失败：%s → %s", err["package"], err["error"])
        LOGGER.info("Skill 注册表就绪：%d 个 skill", len(registry))
        return registry

    @property
    def registry(self) -> Any:
        return self._registry

    @property
    def registry_error(self) -> str | None:
        return self._registry_error

    def load_errors(self) -> list[dict[str, Any]]:
        return _strip_load_errors(getattr(self.registry, "load_errors", []))

    @property
    def skill_count(self) -> int:
        try:
            return len(self.registry)
        except Exception:  # pragma: no cover
            return 0

    # -- 工作流 -----------------------------------------------------------
    @property
    def workflows_dir(self) -> Path:
        return Path(self.config.workflows_dir)

    def workflow_files(self) -> list[Path]:
        wdir = self.workflows_dir
        if not wdir.exists():
            return []
        files = [p for p in wdir.glob("*.y*ml") if p.is_file()]
        files.sort(key=lambda p: p.name.lower())
        return files

    def _compile(self, spec: WorkflowSpec) -> CompiledWorkflow:
        return compile_workflow(spec, self.registry)

    def compile_spec(self, spec: WorkflowSpec) -> CompiledWorkflow:
        """编译校验，失败统一转成 400（带中文 issue 列表）。"""
        try:
            return self._compile(spec)
        except WorkflowValidationError as exc:
            raise ApiError(str(exc), 400, issues=getattr(exc, "issues", [])) from exc

    def _workflow_entry(self, path: Path) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "name": path.stem,
            "file": path.name,
            "title": "",
            "description": "",
            "steps": 0,
            "step_ids": [],
            "inputs": {},
            "params": {},
            "tags": [],
            "group": "",
            "valid": False,
            "error": None,
            "warnings": [],
            "order": [],
            "builtin": path.stem in BUILTIN_WORKFLOWS,
        }
        try:
            spec = load_workflow(path)
        except WorkflowValidationError as exc:
            entry["error"] = str(exc)
            return entry
        except Exception as exc:  # noqa: BLE001 - 坏文件不能影响整个列表
            entry["error"] = f"{type(exc).__name__}: {exc}"
            return entry
        entry.update({
            "name": spec.name,
            "title": spec.title or spec.name,
            "description": spec.description,
            "steps": len(spec.steps),
            "step_ids": [s.id for s in spec.steps],
            "inputs": {k: v.model_dump() for k, v in spec.inputs.items()},
            "params": jsonable(spec.params),
            "tags": list(spec.tags),
            "group": spec.group or "",
        })
        try:
            compiled = self._compile(spec)
        except WorkflowValidationError as exc:
            entry["error"] = str(exc)
            return entry
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"编译失败：{type(exc).__name__}: {exc}"
            return entry
        entry["valid"] = True
        entry["warnings"] = list(compiled.warnings)
        entry["order"] = list(compiled.order)
        return entry

    def list_workflows(self) -> list[dict[str, Any]]:
        return [self._workflow_entry(p) for p in self.workflow_files()]

    def workflow_detail(self, name: str) -> dict[str, Any]:
        path = self._find_workflow_file(name)
        if path is None:
            available = ", ".join(p.stem for p in self.workflow_files()) or "（无）"
            raise NotFound(f"找不到工作流 {name!r}；可用：{available}")
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ApiError(f"读取工作流文件失败：{exc}", 500) from exc
        entry = self._workflow_entry(path)
        spec_data: dict[str, Any] = {}
        try:
            spec = load_workflow(path)
            spec_data = jsonable(spec.model_dump(by_alias=True, exclude_none=True))
        except Exception:  # noqa: BLE001 - 解析失败时 detail 仍返回原文
            spec_data = {}
        compiled_warnings = list(entry.get("warnings") or [])
        return {
            "name": path.stem,
            "file": path.name,
            "yaml": text,
            "spec": spec_data,
            "valid": entry["valid"],
            "error": entry["error"],
            "warnings": compiled_warnings,
            "order": entry.get("order") or [],
            "builtin": entry.get("builtin", False),
            "steps_meta": [
                {
                    "id": s.get("id"),
                    "skill": s.get("skill"),
                    "name": s.get("name") or "",
                    "when": s.get("when"),
                    "foreach": s.get("foreach"),
                    "retry": s.get("retry"),
                    "timeout_s": s.get("timeout_s"),
                    "continue_on_error": s.get("continue_on_error", False),
                    "needs": s.get("needs") or [],
                }
                for s in (spec_data.get("steps") or [])
            ] if isinstance(spec_data.get("steps"), list) else [],
        }

    def _find_workflow_file(self, name: str) -> Path | None:
        raw = (name or "").strip()
        if not raw or "/" in raw or "\\" in raw or ".." in raw or len(raw) > 200:
            return None
        files = self.workflow_files()
        for f in files:
            if raw in (f.name, f.stem):
                return f
        low = raw.lower()
        for f in files:
            if low in (f.name.lower(), f.stem.lower()):
                return f
        return None

    def workflow_path(self, name: str) -> Path | None:
        return self._find_workflow_file(name)

    def delete_workflow(self, name: str, force: bool = False) -> dict[str, Any]:
        """删除工作流文件。内置流程需要 force=true。"""
        path = self._find_workflow_file(name)
        if path is None:
            raise NotFound(f"找不到工作流 {name!r}")
        builtin = path.stem in BUILTIN_WORKFLOWS
        if builtin and not force:
            raise Conflict(
                f"`{path.stem}` 是内置工作流，删除可能影响示例与文档；确认删除请传 force=true"
            )
        try:
            path.unlink()
        except OSError as exc:
            raise ApiError(f"删除失败：{exc}", 500) from exc
        LOGGER.info("删除工作流 %s (%s)", path.stem, path)
        return {
            "ok": True,
            "name": path.stem,
            "builtin": builtin,
            "message": f"已删除工作流 `{path.stem}`" + ("（内置）" if builtin else ""),
            "remaining": len(self.workflow_files()),
        }

    def resolve_workflow(self, target: str) -> WorkflowSpec:
        """把工作流名或 YAML 文本解析成 WorkflowSpec（失败抛 ApiError）。"""
        text = (target or "").strip()
        if not text:
            raise ApiError("workflow 不能为空（请填工作流名或 YAML 文本）", 400)
        looks_like_yaml = (
            "\n" in text
            or text.startswith("---")
            or text.startswith(("apiVersion:", "kind:", "steps:", "name:"))
        )
        if not looks_like_yaml and len(text) <= 200:
            path = self._find_workflow_file(text)
            if path is not None:
                try:
                    return load_workflow(path)
                except WorkflowValidationError as exc:
                    raise ApiError(
                        f"工作流 `{text}` 定义非法：{exc}",
                        400,
                        issues=getattr(exc, "issues", []),
                    ) from exc
                except OSError as exc:
                    raise ApiError(f"读取工作流文件失败：{exc}", 500) from exc
            if ":" not in text:
                available = ", ".join(p.stem for p in self.workflow_files()) or "（无）"
                raise NotFound(f"找不到工作流 {text!r}；可用：{available}")

        try:
            data = yaml.safe_load(text) or {}
        except yaml.YAMLError as exc:
            raise ApiError(f"YAML 解析失败：{exc}", 400) from exc
        if not isinstance(data, dict):
            raise ApiError("工作流 YAML 顶层必须是 mapping（键值对）", 400)
        try:
            return parse_workflow(data)
        except WorkflowValidationError as exc:
            raise ApiError(str(exc), 400, issues=getattr(exc, "issues", [])) from exc

    def validate_params(self, spec: WorkflowSpec, params: dict[str, Any]) -> None:
        """提交时校验工作流参数：未声明 / 类型不符都返回 400。"""
        declared = dict(spec.params or {})
        unknown = sorted(set(params or {}) - set(declared))
        if unknown:
            raise ApiError(
                f"未知参数：{', '.join(unknown)}"
                f"（该工作流未声明；已声明：{', '.join(sorted(declared)) or '无'}）",
                400,
            )
        for key, value in (params or {}).items():
            if value is None:
                continue
            default = declared.get(key)
            if default is None:
                continue
            if not _type_matches(value, default):
                raise ApiError(
                    f"参数 `{key}` 类型不正确：期望 {_type_name(default)}，收到 {_type_name(value)}",
                    400,
                )

    # -- 运行：启动 --------------------------------------------------------
    def run_dir_for(self, run_id: str) -> Path:
        if not RUN_ID_RE.match(run_id or ""):
            raise ApiError(f"非法 run_id：{run_id!r}", 400)
        return Path(self.config.runs_dir) / run_id

    def is_active(self, run_id: str) -> bool:
        with self._lock:
            handle = self._active.get(run_id)
        return bool(handle and not handle.finished)

    def reconcile_interrupted_runs(self) -> dict[str, Any]:
        """把「进程已经没了、但 run.json 还写着 running」的运行收尾。

        为什么要有：服务重启（或进程崩溃）会把执行线程一起带走，留下永远
        "执行中" 的僵尸运行——界面上显示运行中，其实早就停了，也没法再取消。

        判定：run.json 的 status 是 running/pending，且内存里没有活动句柄。
        处理：整体标记 failed，说明原因；卡在 running 的步骤标 failed，没开始的标 skipped。
        """
        runs_root = Path(self.config.runs_dir)
        if not runs_root.is_dir():
            return {"checked": 0, "fixed": 0, "run_ids": []}

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        fixed: list[str] = []
        checked = 0
        for d in runs_root.iterdir():
            if not d.is_dir() or d.name.startswith("."):
                continue
            run_file = d / "run.json"
            if not run_file.is_file():
                continue
            checked += 1
            if self.is_active(d.name):
                continue
            try:
                raw = json.loads(run_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(raw, dict):
                continue
            if str(raw.get("status") or "") not in ("running", "pending"):
                continue

            reason = "运行被中断：服务重启或进程退出，执行线程已不存在"
            raw["status"] = "failed"
            raw["error"] = reason
            raw["finished_at"] = now
            try:
                started = _parse_time(str(raw.get("started_at") or ""))
                if started is not None:
                    raw["duration_s"] = round(
                        (datetime.now(timezone.utc) - started).total_seconds(), 3
                    )
            except Exception:  # noqa: BLE001 - 时长算不出来不影响收尾
                pass
            for step in raw.get("steps") or []:
                if not isinstance(step, dict):
                    continue
                st = str(step.get("status") or "")
                if st == "running":
                    step["status"] = "failed"
                    step["error"] = reason
                elif st == "pending":
                    step["status"] = "skipped"
                    step["skip_reason"] = "运行被中断，未执行"
                step.setdefault("finished_at", now)

            try:
                tmp = run_file.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp, run_file)
            except OSError as exc:
                LOGGER.warning("收尾中断运行 %s 失败：%s", d.name, exc)
                continue
            fixed.append(d.name)

        if fixed:
            LOGGER.warning("已收尾 %d 条被中断的运行：%s", len(fixed), ", ".join(fixed[:5]))
        return {"checked": checked, "fixed": len(fixed), "run_ids": fixed}

    def active_run(self, run_id: str) -> ActiveRun | None:
        with self._lock:
            handle = self._active.get(run_id)
        if handle and not handle.finished:
            return handle
        return None

    def start_run(
        self,
        spec: WorkflowSpec,
        inputs: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        run_id: str | None = None,
        project: str = "",
        on_finish: Callable[["ActiveRun"], None] | None = None,
        skill: str = "",
    ) -> ActiveRun:
        """校验输入、落一份 pending 的 run.json、启动 daemon 线程执行。"""
        inputs = inputs or {}
        params = params or {}
        project = (project or "").strip()
        if project:
            # 归属到项目前先确认项目存在，避免孤儿运行
            try:
                self.project(project)
            except FileNotFoundError as exc:
                raise NotFound(f"项目不存在：{project}") from exc
        resolved_inputs = self.config.validate_inputs(spec.inputs, inputs)
        merged_params = {**spec.params, **params}
        rid = run_id or WorkflowRunner.new_run_id(spec.name)
        if not RUN_ID_RE.match(rid):
            raise ApiError(
                "run_id 只能包含字母、数字、点、下划线与短横线，且以字母或数字开头（≤128 字符）",
                400,
            )
        run_dir = Path(self.config.runs_dir) / rid

        with self._lock:
            if rid in self._active:
                raise Conflict(f"运行 {rid} 正在执行中，不能重复启动（请换一个 run_id）")
            if run_dir.exists():
                raise Conflict(f"运行 {rid} 已存在（运行目录不可覆盖，请换一个 run_id 或先删除）")
            handle = ActiveRun(run_id=rid, workflow=spec.name, project=project)
            handle.spec = spec
            handle.on_finish = on_finish
            handle.resolved_inputs = jsonable(resolved_inputs)
            handle.merged_params = jsonable(merged_params)
            self._active[rid] = handle
            try:
                store = RunStore(run_dir).ensure()
                record = RunRecord(
                    run_id=rid,
                    workflow=spec.name,
                    workflow_version=spec.version,
                    project=project,
                    skill=(skill or "").strip(),
                    status="pending",
                    inputs=jsonable(resolved_inputs),
                    params=jsonable(merged_params),
                    env={},
                )
                store.save_run(record)
                handle.record = record
            except OSError as exc:
                self._active.pop(rid, None)
                raise ApiError(f"无法创建运行目录：{exc}", 500) from exc

            thread = threading.Thread(
                target=self._run_worker,
                args=(handle, spec, resolved_inputs, merged_params),
                name=f"va-run-{rid}",
                daemon=True,
            )
            handle.thread = thread
            thread.start()
        LOGGER.info("已提交运行 %s（%s）", rid, spec.name)
        return handle

    def _make_observer(self, handle: ActiveRun):
        """把事件折叠成内存读模型（同时唤醒长轮询）。"""

        def on_event(event: dict[str, Any]) -> None:
            try:
                etype = event.get("type")
                sid = event.get("step_id")
                if etype == "run.started":
                    handle.status = "running"
                    handle.warnings = list(event.get("warnings") or [])
                elif etype == "run.finished":
                    handle.status = str(event.get("status") or "unknown")
                    handle.warnings = list(event.get("warnings") or [])
                    handle.outputs = event.get("outputs") or {}
                    handle.error = event.get("error")
                elif sid:
                    info = handle.step_events.setdefault(str(sid), {})
                    if etype == "step.started":
                        info.update({
                            "status": "running",
                            "skill": event.get("skill") or info.get("skill") or "",
                            "name": event.get("name") or info.get("name") or "",
                            "started_at": event.get("ts"),
                        })
                    elif etype == "step.finished":
                        info.update({
                            "status": event.get("status") or "unknown",
                            "duration_s": event.get("duration_s") or 0,
                            "metrics": event.get("metrics") or {},
                            "message": event.get("message") or "",
                            "error": event.get("error"),
                            "error_kind": event.get("error_kind"),
                            "finished_at": event.get("ts"),
                            "artifact_count": len(event.get("artifacts") or []),
                        })
                    elif etype == "step.skipped":
                        info.update({"status": "skipped", "skip_reason": event.get("reason")})
                    elif etype == "step.blocked":
                        info.update({"status": "blocked", "skip_reason": event.get("reason")})
                    elif etype == "step.cached":
                        info.update({"status": "cached"})
                    elif etype == "step.retry":
                        info["attempts"] = event.get("attempt")
            finally:
                handle.notify()

        return on_event

    def _run_worker(
        self,
        handle: ActiveRun,
        spec: WorkflowSpec,
        inputs: dict[str, Any],
        params: dict[str, Any],
    ) -> None:
        try:
            runner = WorkflowRunner(self.registry, self.config)
            handle.result = runner.run(
                spec,
                inputs=inputs,
                params=params,
                run_id=handle.run_id,
                echo=False,
                cancel_event=handle.cancel,
                observer=self._make_observer(handle),
                project=handle.project,
            )
            result = handle.result
            handle.status = str(getattr(result, "status", handle.status))
            handle.outputs = jsonable(getattr(result, "outputs", {}) or {})
            handle.error = getattr(result, "error", None)
        except BaseException as exc:  # noqa: BLE001 - 线程内异常必须留痕
            LOGGER.exception("运行 %s 异常退出", handle.run_id)
            handle.status = "failed"
            handle.error = f"{type(exc).__name__}: {exc}"
            self._write_failed_record(handle.run_id, spec, inputs, params, exc)
        finally:
            handle.finished = True
            handle.notify()
            with self._lock:
                self._active.pop(handle.run_id, None)
            # 先发布数据集，再跑完成后回调（任务记录里要用发布结果）
            if self._publish_dataset(handle):
                handle.notify()
            if handle.on_finish is not None:
                try:
                    handle.on_finish(handle)
                except Exception:  # noqa: BLE001 - 完成后处理失败不能影响运行结果
                    LOGGER.exception("运行 %s 的完成后处理失败", handle.run_id)
            LOGGER.info("运行 %s 结束", handle.run_id)

    def _publish_dataset(self, handle: ActiveRun) -> bool:
        """把运行产出的数据集落地到项目里。

        工作流直接运行时，`dataset.ingest` 只会写进 runs/<id>/steps/pack/out/datasets/，
        用户在项目里看不到。这里统一在运行结束后发布一次，所有入口（工作流页、助手、
        CLI 触发的项目运行）行为一致；名字取参数 `save_as`/`name`，冲突自动加后缀。
        """
        if not handle.project or handle.published is not None:
            return False
        if str(handle.status) not in {"succeeded", "partial"}:
            return False
        source = _resolve_dataset_output(Path(self.config.runs_dir) / handle.run_id, handle)
        if source is None:
            return False
        params = handle.merged_params or {}
        name = str(params.get("save_as") or params.get("name") or "").strip() or source.name
        try:
            info = self.projects.import_asset(
                handle.project,
                "dataset",
                source,
                name=name,
                copy=True,
                note=f"运行 {handle.run_id} 自动发布",
            )
        except Exception as exc:  # noqa: BLE001 - 发布失败不能把成功的运行改成失败
            LOGGER.exception("运行 %s 发布数据集失败", handle.run_id)
            handle.warnings.append(f"数据集发布失败：{type(exc).__name__}: {exc}")
            handle.published = {"error": f"{type(exc).__name__}: {exc}"}
            return True
        handle.published = {
            "name": getattr(info, "name", name),
            "path": str(getattr(info, "path", source)),
            "images": getattr(info, "images", None),
            "classes": getattr(info, "classes", None),
            "size": getattr(info, "size", None),
        }
        LOGGER.info("运行 %s 已发布数据集 %s", handle.run_id, handle.published["name"])
        # 写回 run.json，运行详情/列表在进程重启后仍能显示「已发布」
        try:
            store = RunStore(Path(self.config.runs_dir) / handle.run_id)
            record = store.load_run()
            if record is not None:
                record.published = handle.published
                store.save_run(record)
        except Exception:  # noqa: BLE001 - 记录失败不影响运行本身
            LOGGER.exception("运行 %s 写入发布信息失败", handle.run_id)
        return True

    def _write_failed_record(
        self,
        run_id: str,
        spec: WorkflowSpec,
        inputs: dict[str, Any],
        params: dict[str, Any],
        exc: BaseException,
    ) -> None:
        """执行器在创建 run.json 之前就失败时的兜底：至少留下失败记录。"""
        try:
            run_dir = Path(self.config.runs_dir) / run_id
            store = RunStore(run_dir).ensure()
            record = store.load_run()
            if record is None:
                record = RunRecord(
                    run_id=run_id,
                    workflow=spec.name,
                    workflow_version=spec.version,
                    inputs=jsonable(inputs),
                    params=jsonable(params),
                    env={},
                )
            record.status = "failed"
            record.error = f"{type(exc).__name__}: {exc}"
            record.finished_at = utcnow()
            record.duration_s = 0.0
            store.save_run(record)
            with open(run_dir / "run.log", "a", encoding="utf-8") as f:
                f.write(f"{utcnow()} ERROR 运行异常：{record.error}\n")
                f.write(traceback.format_exc()[-4000:] + "\n")
        except Exception:  # pragma: no cover - 兜底写入失败只能记日志
            LOGGER.exception("写入失败运行记录 %s 失败", run_id)

    # -- 运行：读取 --------------------------------------------------------
    def read_run_json(self, run_id: str) -> dict[str, Any] | None:
        run_dir = self.run_dir_for(run_id)
        path = run_dir / "run.json"
        if not path.is_file():
            return None
        # Windows 上 os.replace 与任意打开句柄互斥：重试几次，尽量避开写窗口
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.02 * (attempt + 1))
                    continue
                LOGGER.warning("读取 %s 失败：%s", path, exc)
                return None
            return data if isinstance(data, dict) else None
        LOGGER.warning("读取 %s 失败：%s", path, last_exc)
        return None

    def _run_status(self, run_id: str) -> str:
        handle = self.active_run(run_id)
        if handle is not None:
            return handle.status
        raw = self.read_run_json(run_id)
        if raw is None:
            return "unknown"
        return str(raw.get("status") or "unknown")

    def _active_row(self, handle: ActiveRun) -> dict[str, Any]:
        statuses = [str(v.get("status") or "pending") for v in handle.step_events.values()]
        total = len(handle.spec.steps) if handle.spec is not None else 0
        done = sum(
            1 for s in statuses
            if s in ("succeeded", "cached", "skipped", "failed", "cancelled", "blocked")
        )
        return {
            "run_id": handle.run_id,
            "workflow": handle.workflow,
            "skill": (getattr(handle.record, "skill", "") or ""),
            "project": handle.project,
            "status": handle.status,
            "started_at": handle.record.started_at if handle.record else "",
            "finished_at": None,
            "duration_s": round(time.monotonic() - handle.started_monotonic, 3),
            "step_count": total,
            "steps_done": done,
            "failed_steps": sum(1 for s in statuses if s == "failed"),
            "key_metrics": self._key_metrics(list(handle.step_events.values())),
            "live": True,
            "error": handle.error,
        }

    def _delivery_info(self, run_dir: Path, run_id: str) -> dict[str, Any] | None:
        try:
            info = (run_dir / "deliverable" / "delivery.html").stat()
        except OSError:
            return None
        return {
            "url": f"/api/runs/{run_id}/deliverable.html",
            "size": info.st_size,
            "updated_at": datetime.fromtimestamp(info.st_mtime, timezone.utc).isoformat(),
        }

    def _key_metrics(self, steps: list[dict[str, Any]]) -> dict[str, float]:
        """从步骤里挑几个能在列表上直接比的指标（mAP50 / mAP50-95）。"""
        wanted = ("mAP50", "mAP50_95")
        out: dict[str, float] = {}
        for step in steps:
            metrics = step.get("metrics") or {}
            if not isinstance(metrics, dict):
                continue
            for key in wanted:
                if key in out:
                    continue
                try:
                    value = float(metrics.get(key))
                except (TypeError, ValueError):
                    continue
                if value > 0:
                    out[key] = round(value, 4)
        return out

    def list_runs(
        self, limit: int = 50, project: str | None = None, *,
        offset: int = 0, delivery_only: bool = False, skill: str | None = None,
    ) -> list[dict[str, Any]]:
        runs_dir = Path(self.config.runs_dir)
        rows: list[dict[str, Any]] = []
        want = (project or "").strip()
        want_skill = (skill or "").strip()
        with self._lock:
            active = {rid: h for rid, h in self._active.items() if not h.finished}
        if runs_dir.exists():
            for d in runs_dir.iterdir():
                if not d.is_dir() or d.name.startswith("."):
                    continue
                handle = active.pop(d.name, None)
                if handle is not None:
                    # 活动运行走内存读模型，避免与 run.json 的原子写抢文件
                    if want and (getattr(handle, "project", "") or "") != want:
                        continue
                    if want_skill and (getattr(handle.record, "skill", "") or "") != want_skill:
                        continue
                    rows.append(self._active_row(handle))
                    continue
                f = d / "run.json"
                if not f.is_file():
                    continue
                try:
                    raw = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(raw, dict):
                    continue
                if want and (raw.get("project") or "") != want:
                    continue
                if want_skill and (raw.get("skill") or "") != want_skill:
                    continue
                steps = raw.get("steps") or []
                rows.append({
                    "run_id": raw.get("run_id") or d.name,
                    "workflow": raw.get("workflow") or "",
                    "skill": raw.get("skill") or "",
                    "project": raw.get("project") or "",
                    "status": raw.get("status") or "unknown",
                    "started_at": raw.get("started_at") or "",
                    "finished_at": raw.get("finished_at"),
                    "duration_s": raw.get("duration_s") or 0,
                    "step_count": len(steps),
                    "steps_done": sum(
                        1 for s in steps
                        if s.get("status") in ("succeeded", "cached", "skipped", "failed", "cancelled", "blocked")
                    ),
                    "failed_steps": sum(1 for s in steps if s.get("status") == "failed"),
                    # 列表里直接给出关键指标，方便横向比对多次训练，
                    # 不用逐个点开看结果页
                    "key_metrics": self._key_metrics(steps),
                    "live": self.is_active(raw.get("run_id") or d.name),
                    "error": raw.get("error"),
                })
        for handle in active.values():
            if want and (getattr(handle, "project", "") or "") != want:
                continue
            rows.append(self._active_row(handle))
        rows.sort(key=lambda r: str(r.get("started_at") or ""), reverse=True)
        if delivery_only:
            for row in rows:
                row["deliverable"] = self._delivery_info(self.run_dir_for(row["run_id"]), row["run_id"])
            rows = [row for row in rows if row["deliverable"]]
        return rows[offset:offset + max(1, int(limit))]

    def run_detail(self, run_id: str) -> dict[str, Any]:
        handle = self.active_run(run_id)
        if handle is not None:
            return self._active_detail(handle)
        raw = self.read_run_json(run_id)
        if raw is None:
            raise NotFound(f"找不到运行 {run_id}（run.json 不存在）")
        run_dir = self.run_dir_for(run_id)
        steps_raw = raw.get("steps") or []
        steps = [self._step_summary(s) for s in steps_raw if isinstance(s, dict)]
        done = sum(
            1 for s in steps
            if s.get("status") in ("succeeded", "cached", "skipped", "failed", "cancelled", "blocked")
        )
        artifacts = self.artifacts_for(run_id, raw)
        return {
            "run_id": raw.get("run_id") or run_id,
            "workflow": raw.get("workflow") or "",
            "workflow_version": raw.get("workflow_version") or "",
            "skill": raw.get("skill") or "",
            "project": raw.get("project") or "",
            "status": raw.get("status") or "unknown",
            "started_at": raw.get("started_at") or "",
            "finished_at": raw.get("finished_at"),
            "duration_s": raw.get("duration_s") or 0,
            "inputs": self._sanitize(raw.get("inputs") or {}, run_id),
            "params": self._sanitize(raw.get("params") or {}, run_id),
            "outputs": self._sanitize(raw.get("outputs") or {}, run_id),
            "warnings": raw.get("warnings") or [],
            "error": raw.get("error"),
            "published": raw.get("published"),
            "steps": steps,
            "step_count": len(steps),
            "progress": {"done": done, "total": len(steps)},
            "artifacts": artifacts,
            "artifact_count": len(artifacts),
            "live": False,
            "task": _read_task(run_dir),
            "run_size": self._dir_size(run_dir),
            "deliverable": self._delivery_info(run_dir, run_id),
            "events_url": f"/api/runs/{run_id}/events",
            "artifacts_url": f"/api/runs/{run_id}/artifacts",
        }

    def _active_detail(self, handle: ActiveRun) -> dict[str, Any]:
        """活动运行的详情：完全来自内存 + 只追加的 artifacts.jsonl。

        这里刻意不读 run.json / steps/*/state.json：Windows 上 os.replace 与
        任意打开句柄互斥，轮询读取会让执行器的原子写失败（WinError 5）。
        """
        run_id = handle.run_id
        run_dir = self.run_dir_for(run_id)
        spec = handle.spec
        steps: list[dict[str, Any]] = []
        if spec is not None:
            order = [s.id for s in spec.steps]
            for step_id in order:
                step = spec.step(step_id)
                info = handle.step_events.get(step_id, {})
                steps.append({
                    "id": step_id,
                    "skill": info.get("skill") or (step.skill if step else ""),
                    "name": info.get("name") or (step.name if step else "") or "",
                    "status": info.get("status") or "pending",
                    "attempts": info.get("attempts") or 0,
                    "duration_s": info.get("duration_s") or 0,
                    "started_at": info.get("started_at"),
                    "finished_at": info.get("finished_at"),
                    "metrics": info.get("metrics") or {},
                    "message": info.get("message") or "",
                    "error": info.get("error"),
                    "error_kind": info.get("error_kind"),
                    "warnings": [],
                    "skip_reason": info.get("skip_reason"),
                    "artifact_count": info.get("artifact_count") or 0,
                })
        done = sum(
            1 for s in steps
            if s["status"] in ("succeeded", "cached", "skipped", "failed", "cancelled", "blocked")
        )
        rows = self._collect_artifact_rows(run_id, None)
        artifacts = [self._artifact_public(item, run_id, run_dir) for item in rows]
        elapsed = round(time.monotonic() - handle.started_monotonic, 3)
        return {
            "run_id": run_id,
            "workflow": handle.workflow,
            "workflow_version": spec.version if spec is not None else "",
            "skill": (getattr(handle.record, "skill", "") or ""),
            "project": handle.project,
            "status": handle.status,
            "started_at": handle.record.started_at if handle.record else "",
            "finished_at": None,
            "duration_s": elapsed,
            "inputs": self._sanitize(handle.resolved_inputs, run_id),
            "params": self._sanitize(handle.merged_params, run_id),
            "outputs": self._sanitize(handle.outputs, run_id),
            "warnings": list(handle.warnings),
            "error": handle.error,
            "published": handle.published,
            "steps": steps,
            "step_count": len(steps),
            "progress": {"done": done, "total": len(steps)},
            "artifacts": artifacts,
            "artifact_count": len(artifacts),
            "live": True,
            "run_size": self._dir_size(run_dir),
            "deliverable": self._delivery_info(run_dir, run_id),
            "events_url": f"/api/runs/{run_id}/events",
            "artifacts_url": f"/api/runs/{run_id}/artifacts",
        }

    def _step_summary(self, step: dict[str, Any]) -> dict[str, Any]:
        artifacts = step.get("artifacts") or []
        return {
            "id": step.get("id") or "",
            "skill": step.get("skill") or "",
            "name": step.get("name") or "",
            "status": step.get("status") or "pending",
            "attempts": step.get("attempts") or 0,
            "duration_s": step.get("duration_s") or 0,
            "started_at": step.get("started_at"),
            "finished_at": step.get("finished_at"),
            "metrics": step.get("metrics") or {},
            "message": step.get("message") or "",
            "error": step.get("error"),
            "error_kind": step.get("error_kind"),
            "warnings": step.get("warnings") or [],
            "skip_reason": step.get("skip_reason"),
            "artifact_count": len(artifacts) if isinstance(artifacts, list) else 0,
        }

    def _dir_size(self, path: Path) -> int:
        total = 0
        try:
            for root, _dirs, files in os.walk(path):
                for name in files:
                    try:
                        total += (Path(root) / name).stat().st_size
                    except OSError:
                        continue
        except OSError:
            return total
        return total

    # -- 运行：产物 --------------------------------------------------------
    def _collect_artifact_rows(self, run_id: str, raw: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        run_dir = self.run_dir_for(run_id)
        rows: list[dict[str, Any]] = []
        index: dict[str, int] = {}
        path = run_dir / "artifacts.jsonl"
        if path.is_file():
            try:
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            item = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(item, dict):
                            continue
                        key = str(item.get("path") or item.get("id") or len(rows))
                        if key in index:  # 同一路径后写覆盖先写（产物可能被重写）
                            rows[index[key]] = item
                        else:
                            index[key] = len(rows)
                            rows.append(item)
            except OSError:
                pass
        if not rows and raw is not None:
            for step in raw.get("steps") or []:
                for item in step.get("artifacts") or []:
                    if not isinstance(item, dict):
                        continue
                    key = str(item.get("path") or item.get("id") or len(rows))
                    if key in index:
                        rows[index[key]] = item
                    else:
                        index[key] = len(rows)
                        rows.append(item)
        return rows

    def artifacts_for(self, run_id: str, raw: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        if raw is None:
            raw = self.read_run_json(run_id)
        run_dir = self.run_dir_for(run_id)
        out: list[dict[str, Any]] = []
        for item in self._collect_artifact_rows(run_id, raw):
            public = self._artifact_public(item, run_id, run_dir)
            out.append(public)
        return out

    def artifacts(self, run_id: str) -> dict[str, Any]:
        run_dir = self.run_dir_for(run_id)
        if not run_dir.exists():
            raise NotFound(f"找不到运行 {run_id}")
        if self.is_active(run_id):
            # 活动运行不读 run.json（避免与执行器原子写抢文件）
            rows = self._collect_artifact_rows(run_id, None)
            items = [self._artifact_public(item, run_id, run_dir) for item in rows]
        else:
            items = self.artifacts_for(run_id, self.read_run_json(run_id))
        return {
            "run_id": run_id,
            "artifacts": items,
            "count": len(items),
            "live": self.is_active(run_id),
        }

    def _artifact_public(self, item: dict[str, Any], run_id: str, run_dir: Path) -> dict[str, Any]:
        rel = str(item.get("path") or "")
        parts = Path(rel.replace("\\", "/")).parts if rel else ()
        safe = bool(rel) and not Path(rel).is_absolute() and ".." not in parts
        run_rel = f"{run_id}/{rel}" if safe else ""
        url = "/api/files?path=" + quote(run_rel, safe="/") if safe else ""
        download = (url + "&download=1") if url else ""
        exists = bool(safe) and (run_dir / rel).exists()
        ext = Path(rel).suffix.lower()
        meta = item.get("meta") or {}
        is_dir = bool(meta.get("is_dir")) if isinstance(meta, dict) else False
        return {
            "id": item.get("id") or "",
            "kind": item.get("kind") or "",
            "path": rel,
            "size": item.get("size") or 0,
            "sha256": item.get("sha256") or "",
            "meta": meta if isinstance(meta, dict) else {},
            "step_id": item.get("step_id") or "",
            "run_id": item.get("run_id") or run_id,
            "created_at": item.get("created_at") or "",
            "exists": exists,
            "is_image": ext in IMAGE_EXTS and not is_dir,
            "is_dir": is_dir,
            "url": "" if is_dir else url,
            "download_url": "" if is_dir else download,
            "browse_url": f"/api/fs?path={quote(run_rel, safe='/')}&root=runs" if is_dir and safe else "",
        }

    # -- 运行：事件与长轮询 ------------------------------------------------
    def _read_events(self, run_dir: Path, since: int) -> tuple[list[dict[str, Any]], int, bool]:
        path = run_dir / "events.jsonl"
        events: list[dict[str, Any]] = []
        last_seq = since
        partial = False
        if not path.is_file():
            return events, last_seq, partial
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        # 并发追加时可能读到半行，下一轮会读到完整内容
                        partial = True
                        continue
                    if not isinstance(ev, dict):
                        continue
                    seq = ev.get("seq")
                    if not isinstance(seq, int):
                        seq = last_seq + 1
                    if seq > since:
                        events.append(ev)
                        last_seq = max(last_seq, seq)
        except OSError as exc:
            LOGGER.warning("读取事件失败 %s：%s", path, exc)
        return events, last_seq, partial

    def wait_events(self, run_id: str, since: int = 0, timeout_s: float = 0.0) -> dict[str, Any]:
        """增量读取事件；timeout_s > 0 时做长轮询（最多 15 秒）。"""
        run_dir = self.run_dir_for(run_id)
        if not run_dir.exists():
            raise NotFound(f"找不到运行 {run_id}")
        since = max(0, int(since or 0))
        timeout_s = max(0.0, min(float(timeout_s or 0.0), 15.0))
        deadline = time.monotonic() + timeout_s
        events: list[dict[str, Any]] = []
        last_seq = since
        while True:
            events, last_seq, _partial = self._read_events(run_dir, since)
            status = self._run_status(run_id)
            live = self.is_active(run_id)
            terminal = status in TERMINAL_STATUSES
            if events or not live or terminal or timeout_s <= 0:
                break
            remain = deadline - time.monotonic()
            if remain <= 0:
                break
            handle = self.active_run(run_id)
            if handle is not None:
                with handle.cond:
                    if not handle.finished:
                        handle.cond.wait(timeout=min(remain, 1.0))
            else:
                time.sleep(min(0.2, remain))
        timed_out = not events and timeout_s > 0 and time.monotonic() >= deadline
        return {
            "run_id": run_id,
            "events": [self._sanitize(ev, run_id) for ev in events],
            "since": since,
            "last_seq": last_seq,
            "run_status": self._run_status(run_id),
            "live": self.is_active(run_id),
            "timed_out": timed_out,
        }

    # -- 运行：取消 / 删除 -------------------------------------------------
    def cancel_run(self, run_id: str) -> dict[str, Any]:
        run_dir = self.run_dir_for(run_id)
        with self._lock:
            handle = self._active.get(run_id)
        if handle is not None and not handle.finished:
            handle.cancel.set()
            handle.notify()
            return {
                "ok": True,
                "run_id": run_id,
                "status": "cancelling",
                "message": "已发送取消请求：当前步骤结束后生效，剩余步骤标记为 cancelled",
            }
        if not run_dir.exists():
            raise NotFound(f"找不到运行 {run_id}")
        status = self._run_status(run_id)
        if status in TERMINAL_STATUSES:
            raise Conflict(f"运行已结束（{status}），无法取消")
        raise Conflict("该运行不在本进程内执行（服务可能已重启），无法取消；请等待其自然结束")

    def purge_runs(
        self,
        *,
        project: str = "",
        before: str = "",
        statuses: list[str] | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """批量删除已结束的运行。

        为什么要有：运行记录会一直攒，几百条之后列表又慢又难找。
        `before` 支持 ISO 日期/时间（'2026-12-01' 或 '2026-12-01T10:00'），
        只删**开始时间早于**它的运行；正在跑的永远保留。
        """
        runs_root = Path(self.config.runs_dir).resolve()
        want_project = (project or "").strip()
        want_status = {str(s).strip() for s in (statuses or []) if str(s).strip()}
        cutoff = _parse_cutoff(before)

        with self._lock:
            active_ids = {rid for rid, h in self._active.items() if not h.finished}

        targets: list[dict[str, Any]] = []
        skipped_active = 0
        if runs_root.is_dir():
            for d in runs_root.iterdir():
                if not d.is_dir() or d.name.startswith("."):
                    continue
                if d.name in active_ids:
                    skipped_active += 1
                    continue
                record_path = d / "run.json"
                if not record_path.is_file():
                    continue
                try:
                    raw = json.loads(record_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(raw, dict):
                    continue
                if want_project and str(raw.get("project") or "") != want_project:
                    continue
                status = str(raw.get("status") or "")
                if want_status and status not in want_status:
                    continue
                if status == "running":
                    skipped_active += 1
                    continue
                started = str(raw.get("started_at") or "")
                if cutoff is not None:
                    ts = _parse_time(started)
                    if ts is None or ts >= cutoff:
                        continue
                try:
                    size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
                except OSError:
                    size = 0
                targets.append({"run_id": d.name, "path": d, "size": size,
                                "status": status, "started_at": started})

        freed = sum(int(t["size"]) for t in targets)
        if dry_run:
            return {
                "ok": True, "dry_run": True, "count": len(targets), "size": freed,
                "skipped_active": skipped_active,
                "run_ids": [t["run_id"] for t in targets][:50],
            }

        deleted: list[str] = []
        failed: list[dict[str, str]] = []
        for item in targets:
            path: Path = item["path"]
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            if resolved == runs_root or not resolved.is_relative_to(runs_root):
                failed.append({"run_id": item["run_id"], "error": "目标不在运行目录内"})
                continue
            try:
                shutil.rmtree(resolved)
                deleted.append(item["run_id"])
            except OSError as exc:
                failed.append({"run_id": item["run_id"], "error": str(exc)})

        LOGGER.info("批量清理运行：删除 %d 条，释放 %.1f MB", len(deleted), freed / 1e6)
        return {
            "ok": True, "dry_run": False, "deleted": len(deleted), "size": freed,
            "skipped_active": skipped_active, "failed": failed,
            "run_ids": deleted[:50],
        }

    def delete_run(self, run_id: str, confirm: str) -> dict[str, Any]:
        run_dir = self.run_dir_for(run_id)
        if not run_dir.exists():
            raise NotFound(f"找不到运行 {run_id}")
        if (confirm or "") != run_id:
            raise ApiError(f"删除需要二次确认：请传 confirm={run_id}", 400)
        if self.is_active(run_id):
            raise Conflict("运行正在执行，无法删除；请先取消")
        runs_root = Path(self.config.runs_dir).resolve()
        try:
            resolved = run_dir.resolve()
        except OSError:
            resolved = run_dir
        if resolved == runs_root or not resolved.is_relative_to(runs_root):
            raise PathDenied("拒绝删除：目标不在运行目录内")
        try:
            shutil.rmtree(resolved)
        except OSError as exc:
            raise ApiError(f"删除运行目录失败：{exc}", 500) from exc
        LOGGER.info("已删除运行目录 %s", run_id)
        return {"ok": True, "run_id": run_id, "deleted": True}

    # -- 脱敏 -------------------------------------------------------------
    def _sanitize(self, value: Any, run_id: str = "") -> Any:
        """递归剔除内部绝对路径；Artifact 转为对外结构（相对 path + url）。"""
        if isinstance(value, dict):
            if {"id", "kind", "path"} <= set(value) and "sha256" in value:
                run_dir = Path(self.config.runs_dir) / run_id if run_id else Path("")
                return self._artifact_public(value, run_id, run_dir)
            return {
                k: self._sanitize(v, run_id)
                for k, v in value.items()
                if k not in _HIDDEN_KEYS
            }
        if isinstance(value, list):
            return [self._sanitize(v, run_id) for v in value]
        return value

    # -- 路径安全 ----------------------------------------------------------
    def roots(self) -> list[tuple[str, Path]]:
        """允许访问的根目录：runs / data / home / allowed_roots。"""
        items: list[tuple[str, Path | None]] = [
            ("runs", self.config.runs_dir),
            ("data", self.config.data_dir),
            ("home", self.config.home),
        ]
        for i, item in enumerate(self.config.allowed_roots or [], 1):
            try:
                items.append((f"extra{i}", Path(str(item)).expanduser()))
            except (OSError, ValueError):
                continue
        out: list[tuple[str, Path]] = []
        seen: set[str] = set()
        for label, path in items:
            if not path:
                continue
            try:
                resolved = Path(path).resolve()
            except OSError:
                resolved = Path(path).absolute()
            key = os.path.normcase(str(resolved))
            if key in seen:
                continue
            seen.add(key)
            out.append((label, resolved))
        return out

    def root_by_label(self, label: str) -> Path:
        for name, path in self.roots():
            if name == label:
                return path
        raise ApiError(f"未知根目录标签：{label}（可用：{', '.join(n for n, _ in self.roots())}）", 400)

    def _check_symlinks(self, candidate: Path) -> None:
        parts = candidate.parts
        if not parts:
            return
        cur = Path(parts[0])
        for part in parts[1:]:
            cur = cur / part
            try:
                if cur.is_symlink():
                    raise PathDenied(f"拒绝访问符号链接：{part}")
            except OSError:
                return

    def resolve_path(
        self,
        raw: str,
        *,
        root_label: str | None = None,
        must_exist: bool = True,
    ) -> tuple[str, Path]:
        """把用户给的路径解析成 (root 标签, 绝对路径)，并做安全校验。

        规则：
            1. 拒绝 NUL、`..`、UNC（`\\\\server\\share`、`//server`）、盘符相对路径；
            2. 拒绝符号链接（含路径中间段）；
            3. 解析后必须落在允许根内；
            4. 相对路径按 root_label 指定的根解析，未指定时依次尝试 runs/data/home/extra。
        """
        raw = (raw or "").strip()
        if "\x00" in raw:
            raise ApiError("路径包含非法字符", 400)
        norm = raw.replace("\\", "/")
        if norm.startswith("//"):
            raise PathDenied("拒绝访问 UNC 网络路径")
        if _WIN_ABS_RE.match(raw) is None and re.match(r"^[A-Za-z]:", raw):
            raise PathDenied("拒绝访问盘符相对路径（如 C:foo）")
        parts = [p for p in norm.split("/") if p not in ("", ".")]
        if ".." in parts:
            raise PathDenied("路径不允许包含 `..`（疑似目录穿越）")

        roots = self.roots()
        is_abs = bool(_WIN_ABS_RE.match(raw)) or norm.startswith("/") or raw.startswith("\\")
        matched_label: str | None = None

        if root_label:
            base = self.root_by_label(root_label)
            matched_label = root_label
            candidate = Path(raw) if is_abs else (base / raw)
        elif is_abs:
            candidate = Path(raw)
        else:
            candidate = None
            for label, base in roots:
                trial = base / raw
                if trial.exists():
                    candidate = trial
                    matched_label = label
                    break
            if candidate is None:
                base = self.root_by_label("home") if any(n == "home" for n, _ in roots) else roots[0][1]
                candidate = base / raw
                matched_label = "home" if any(n == "home" for n, _ in roots) else roots[0][0]

        candidate = Path(os.path.abspath(str(candidate)))
        self._check_symlinks(candidate)
        try:
            resolved = candidate.resolve(strict=False)
        except OSError as exc:
            raise PathDenied(f"路径无法解析：{exc}") from exc

        # 符号链接/重解析点检测：解析结果与字面绝对路径不一致即视为逃逸
        if os.path.normcase(str(resolved)) != os.path.normcase(str(candidate)):
            raise PathDenied("拒绝访问符号链接/重解析点（路径实际指向别处）")

        labels = [label for label, base in roots if resolved == base or resolved.is_relative_to(base)]
        if not labels:
            allowed = ", ".join(f"{n}({p})" for n, p in roots)
            raise PathDenied(f"路径不在允许的根目录内（允许：{allowed}）")
        # 禁止通过文件接口读取敏感配置（密钥、会话签名、账号库、初始密码）
        self._check_sensitive_path(resolved)
        label = matched_label if matched_label in labels else labels[0]

        if must_exist and not resolved.exists():
            raise NotFound(f"路径不存在：{raw}")
        return label, resolved

    def _check_sensitive_path(self, resolved: Path) -> None:
        config_dir = (Path(self.config.home) / "config").resolve()
        if resolved == config_dir or resolved.is_relative_to(config_dir):
            workflows_dir = Path(self.config.workflows_dir).resolve()
            if not (resolved == workflows_dir or resolved.is_relative_to(workflows_dir)):
                raise PathDenied("拒绝访问平台敏感配置目录（config）")
        if resolved.name.lower() in {
            "session_secret", "local.yaml", "users.json", "initial_admin_password.txt",
        }:
            raise PathDenied(f"拒绝访问敏感文件：{resolved.name}")

    def to_input_path(self, path: Path) -> str:
        """给工作流输入用的路径：home 内给相对路径，allowed_roots 外部的根给绝对路径。"""
        home = None
        for label, base in self.roots():
            if label == "home":
                home = base
                break
        if home is None:
            return str(path)
        try:
            return path.resolve().relative_to(home).as_posix()
        except (OSError, ValueError):
            return str(path)

    def fs_listing(self, raw_path: str = "", root_label: str | None = None) -> dict[str, Any]:
        if not (raw_path or "").strip() and not root_label:
            root_label = "data"
            raw_path = ""
        label, path = self.resolve_path(raw_path, root_label=root_label, must_exist=True)
        if not path.is_dir():
            raise ApiError(f"不是目录：{raw_path or label}", 400)
        base = self.root_by_label(label)
        try:
            rel = path.relative_to(base).as_posix()
        except ValueError:
            rel = ""
        if rel == ".":
            rel = ""

        dirs: list[dict[str, Any]] = []
        images: list[dict[str, Any]] = []
        files: list[dict[str, Any]] = []
        try:
            entries = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError as exc:
            raise PathDenied(f"没有读取目录权限：{exc}") from exc
        for entry in entries:
            name = entry.name
            if name.startswith("."):
                continue
            if label == "home" and rel == "" and name.lower() == "config":
                continue
            try:
                if entry.is_symlink():
                    continue
                if entry.is_dir():
                    child = entry.relative_to(base).as_posix()
                    dirs.append({
                        "name": name,
                        "path": child,
                        "root": label,
                        "input_path": self.to_input_path(entry),
                    })
                    continue
                if not entry.is_file():
                    continue
                size = entry.stat().st_size
            except OSError:
                continue
            child = entry.relative_to(base).as_posix()
            item = {
                "name": name,
                "path": child,
                "root": label,
                "size": size,
                "input_path": self.to_input_path(entry),
                "url": "/api/files?root=" + quote(label, safe="") + "&path=" + quote(child, safe="/"),
                "modified": int(entry.stat().st_mtime) if entry.exists() else 0,
            }
            if entry.suffix.lower() in IMAGE_EXTS:
                images.append(item)
            elif len(files) < 500:
                files.append(item)

        parent = path.parent
        parent_info: dict[str, Any] | None = None
        for plabel, pbase in self.roots():
            if parent == pbase or parent.is_relative_to(pbase):
                try:
                    prel = parent.relative_to(pbase).as_posix()
                except ValueError:
                    prel = ""
                parent_info = {
                    "root": plabel,
                    "path": "" if prel == "." else prel,
                    "input_path": self.to_input_path(parent),
                }
                break
        if parent == path:
            parent_info = None

        return {
            "root": label,
            "path": rel,
            "name": path.name or label,
            "parent": parent_info,
            "roots": [{"label": n, "path": ""} for n, _ in self.roots()],
            "dirs": dirs,
            "images": images,
            "files": files,
            "image_count": len(images),
            "file_count": len(files),
            "input_path": self.to_input_path(path),
            "fs_url": "/api/fs?root=" + quote(label, safe="") + "&path=" + quote(rel, safe="/"),
        }


# --------------------------------------------------------------------------- #
# 时间解析（批量清理运行用）
# --------------------------------------------------------------------------- #
def _parse_time(text: str) -> datetime | None:
    """解析 run.json 里的 ISO 时间戳，统一成带时区的 datetime。"""
    raw = str(text or "").strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        value = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value


def _parse_cutoff(text: str) -> datetime | None:
    """把「删到哪天之前」解析成时间点。

    接受 '2026-12-01'（当天 00:00）和 '2026-12-01T10:30'；
    纯日期按**本地时区**理解，避免用户按日记账却差 8 小时。
    """
    raw = str(text or "").strip()
    if not raw:
        return None
    value = _parse_time(raw)
    if value is None:
        return None
    if "T" not in raw and " " not in raw:
        # 纯日期：按本地时区当天零点算
        value = value.astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
    return value
