"""工作流执行器：调度、重试、超时、foreach、断点续跑、事件流。"""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from ..kernel.config import PlatformConfig, load_config
from ..kernel.contracts import (
    Artifact,
    RunRecord,
    RunResult,
    SkillResult,
    StepRecord,
    StepStatus,
    utcnow,
)
from ..kernel.context import SkillContext, env_snapshot
from ..kernel.errors import (
    CancelledError,
    ExpressionError,
    InvalidInputError,
    MissingDependencyError,
    SkillTimeoutError,
    VisionAgentError,
    WorkflowValidationError,
)
from ..kernel.expr import evaluate, resolve
from ..kernel.log import EventLogger
from ..kernel.registry import SkillRegistry, get_registry
from ..kernel.skill import Skill
from .compile import CompiledWorkflow, compile_workflow
from .spec import WorkflowSpec, load_workflow
from .state import RunStore

Observer = Callable[[dict[str, Any]], None]


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
class _CombinedEvent:
    """把"全局取消"与"本步骤超时"两个信号合成 ctx 需要的 is_set() 接口。"""

    def __init__(self, *events: threading.Event):
        self._events = events

    def is_set(self) -> bool:
        return any(e.is_set() for e in self._events)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Artifact):
        return value.model_dump()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _canonical(value: Any) -> Any:
    if isinstance(value, Artifact):
        return {"artifact": value.sha256 or value.path, "kind": value.kind}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, float):
        return round(value, 8)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(_canonical(payload), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "none", "null")
    return bool(value)


def _parse_error_kind(exc: BaseException) -> str:
    return getattr(exc, "kind", type(exc).__name__)


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (InvalidInputError, MissingDependencyError, CancelledError, WorkflowValidationError)):
        return False
    if isinstance(exc, VisionAgentError):
        return bool(getattr(exc, "retryable", False))
    return True


# --------------------------------------------------------------------------- #
# 执行器
# --------------------------------------------------------------------------- #
class WorkflowRunner:
    def __init__(self, registry: SkillRegistry | None = None, config: PlatformConfig | None = None):
        self.registry = registry or get_registry()
        self.config = config or load_config()
        self._cancel = threading.Event()
        self._logger: EventLogger | None = None

    # -- 公共 API ---------------------------------------------------------
    def prepare(self, workflow: WorkflowSpec | CompiledWorkflow | str | Path) -> tuple[WorkflowSpec, CompiledWorkflow]:
        if isinstance(workflow, (str, Path)):
            spec = load_workflow(workflow)
        elif isinstance(workflow, CompiledWorkflow):
            return workflow.spec, workflow
        else:
            spec = workflow
        return spec, compile_workflow(spec, self.registry)

    def cancel(self) -> None:
        self._cancel.set()

    def run(
        self,
        workflow: WorkflowSpec | CompiledWorkflow | str | Path,
        inputs: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        *,
        run_id: str | None = None,
        resume: bool = False,
        echo: bool | None = None,
        observer: Observer | None = None,
        cancel_event: threading.Event | None = None,
        project: str = "",
    ) -> RunResult:
        spec, compiled = self.prepare(workflow)
        if cancel_event is not None:
            self._cancel = cancel_event
        self.config.ensure_dirs()

        resolved_inputs = self.config.validate_inputs(spec.inputs, inputs or {})
        merged_params = {**spec.params, **(params or {})}
        run_id = run_id or self.new_run_id(spec.name)
        run_dir = Path(self.config.runs_dir) / run_id
        store = RunStore(run_dir).ensure()
        echo = self.config.echo_events if echo is None else echo
        logger = EventLogger(run_dir, run_id, echo=echo, observers=[observer] if observer else None)
        self._logger = logger

        # 单步执行由 ServerState 先落一份 pending 记录（带 skill），这里要延续而不是丢掉
        previous = store.load_run()
        record = RunRecord(
            run_id=run_id,
            workflow=spec.name,
            workflow_version=spec.version,
            project=project or "",
            skill=(getattr(previous, "skill", "") or "") if previous is not None else "",
            status="running",
            inputs=_jsonable(resolved_inputs),
            params=_jsonable(merged_params),
            env=env_snapshot(),
        )
        store.save_run(record)
        logger.emit(
            "run.started",
            workflow=spec.name,
            title=spec.title or spec.name,
            version=spec.version,
            run_dir=str(run_dir),
            steps=[s.id for s in spec.steps],
            inputs=record.inputs,
            params=record.params,
            warnings=compiled.warnings,
        )

        started = time.time()
        records: dict[str, StepRecord] = {}
        status: dict[str, StepStatus] = {s.id: "pending" for s in spec.steps}
        prev_steps = store.load_steps() if resume else {}

        try:
            self._loop(
                spec, compiled, store, record, records, status, logger,
                resolved_inputs, merged_params, run_dir, run_id,
                resume=resume, prev_steps=prev_steps,
            )
        except CancelledError as exc:
            logger.warn(f"运行被取消：{exc}")
        except Exception as exc:  # 引擎自身异常
            logger.exception(f"执行器异常：{exc}", exc=exc)
            record.error = f"{type(exc).__name__}: {exc}"
            for sid in status:
                if status[sid] in ("pending", "running"):
                    status[sid] = "cancelled"

        # 收尾
        final_status = self._final_status(status, record.error, compiled=compiled)
        record.status = final_status
        record.finished_at = utcnow()
        record.duration_s = round(time.time() - started, 3)
        record.steps = [records[sid] for sid in compiled.order if sid in records]

        outputs: dict[str, Any] = {}
        scope = self._scope(spec, resolved_inputs, merged_params, records, run_id, run_dir)
        if final_status in ("succeeded", "partial"):
            try:
                outputs = {k: resolve(v, scope) for k, v in spec.outputs.items()}
            except ExpressionError as exc:
                record.warnings.append(f"输出解析失败：{exc}")
                logger.warn(f"输出解析失败：{exc}")
        record.outputs = _jsonable(outputs)
        store.save_outputs(record.outputs)
        store.save_run(record)
        logger.emit(
            "run.finished",
            status=final_status,
            duration_s=record.duration_s,
            outputs=record.outputs,
            steps={s.id: s.status for s in record.steps},
            warnings=record.warnings,
            error=record.error,
        )
        logger.close()
        return RunResult(
            run_id=run_id,
            status=final_status,
            run_dir=str(run_dir),
            outputs=outputs,
            steps=record.steps,
            started_at=record.started_at,
            finished_at=record.finished_at or "",
            duration_s=record.duration_s,
            warnings=record.warnings,
            error=record.error,
        )

    # -- 调度 -------------------------------------------------------------
    def _loop(
        self, spec, compiled, store, record, records, status, logger, inputs, params, run_dir, run_id,
        *, resume: bool = False, prev_steps: dict[str, StepRecord] | None = None,
    ):
        pending = [sid for sid in compiled.order if status[sid] == "pending"]
        max_workers = compiled.spec.execution.max_workers or self.config.max_workers
        parallel = compiled.spec.execution.mode == "parallel" and max_workers > 1
        prev_map = prev_steps or {}

        while pending:
            if self._cancel.is_set():
                for sid in pending:
                    rec = self._new_record(compiled, sid, status="cancelled", reason="运行被取消")
                    records[sid] = rec
                    status[sid] = "cancelled"
                    store.save_step(rec)
                break

            ready: list[str] = []
            blocked: list[tuple[str, str]] = []
            for sid in pending:
                dep_status = [status[d] for d in compiled.deps[sid]]
                blocking_deps = [
                    d for d in compiled.deps[sid]
                    if status[d] in ("failed", "blocked", "cancelled")
                    and not compiled.step(d).continue_on_error
                ]
                if blocking_deps:
                    blocked.append((sid, f"上游步骤失败或取消：{', '.join(sorted(blocking_deps))}"))
                elif all(s in ("succeeded", "cached", "skipped", "failed") for s in dep_status):
                    ready.append(sid)

            for sid, reason in blocked:
                rec = self._new_record(compiled, sid, status="blocked", reason=reason)
                records[sid] = rec
                status[sid] = "blocked"
                store.save_step(rec)
                pending.remove(sid)
                logger.emit("step.blocked", step_id=sid, reason=reason)

            ready = [sid for sid in compiled.order if sid in ready]
            if not ready:
                if pending:
                    for sid in pending:
                        rec = self._new_record(compiled, sid, status="blocked", reason="依赖无法满足")
                        records[sid] = rec
                        status[sid] = "blocked"
                        store.save_step(rec)
                        logger.emit("step.blocked", step_id=sid, reason="依赖无法满足")
                    pending.clear()
                break

            batch = ready if parallel else ready[:1]
            scope = self._scope(spec, inputs, params, records, run_id, run_dir)

            if parallel and len(batch) > 1:
                results = self._run_batch_parallel(
                    batch, spec, compiled, store, records, status, scope, logger, run_id, run_dir,
                    max_workers=max_workers, resume=resume, prev_steps=prev_map,
                )
            else:
                results = [self._run_one(
                    batch[0], spec, compiled, store, records, status, scope, logger, run_id, run_dir,
                    resume=resume, prev_steps=prev_map,
                )]

            stop_fast = False
            failed_sid = ""
            for sid, rec in results:
                records[sid] = rec
                status[sid] = rec.status
                pending.remove(sid)
                record.steps = [records[x] for x in compiled.order if x in records]
                store.save_run(record)
                if (
                    rec.status == "failed"
                    and compiled.spec.execution.fail_fast
                    and not compiled.step(sid).continue_on_error
                ):
                    stop_fast = True
                    failed_sid = sid
            if stop_fast:
                logger.warn(f"{failed_sid} 失败，按 fail_fast 停止后续步骤")
                for sid in list(pending):
                    reason = f"上游步骤 {failed_sid} 失败，按 fail_fast 终止"
                    rec = self._new_record(compiled, sid, status="blocked", reason=reason)
                    records[sid] = rec
                    status[sid] = "blocked"
                    store.save_step(rec)
                    pending.remove(sid)
                    logger.emit("step.blocked", step_id=sid, reason=reason)
                record.steps = [records[x] for x in compiled.order if x in records]
                store.save_run(record)
                break

    def _run_batch_parallel(
        self, batch, spec, compiled, store, records, status, scope, logger, run_id, run_dir,
        *, max_workers: int | None = None, resume: bool = False, prev_steps: dict[str, StepRecord] | None = None,
    ):
        out: list[tuple[str, StepRecord]] = []
        limit = max(1, min(len(batch), max_workers or self.config.max_workers))
        with ThreadPoolExecutor(max_workers=limit) as pool:
            futures = {
                pool.submit(
                    self._run_one, sid, spec, compiled, store, records, status, scope, logger, run_id, run_dir,
                    resume=resume, prev_steps=prev_steps,
                ): sid
                for sid in batch
            }
            for fut in futures:
                try:
                    out.append(fut.result())
                except Exception as exc:  # 理论上 _run_one 不抛
                    sid = futures[fut]
                    rec = StepRecord(id=sid, status="failed", error=str(exc))
                    out.append((sid, rec))
        return out

    # -- 单步 -------------------------------------------------------------
    def _run_one(
        self, step_id, spec, compiled, store, records, status, scope, logger, run_id, run_dir,
        *, resume: bool = False, prev_steps: dict[str, StepRecord] | None = None,
    ) -> tuple[str, StepRecord]:
        step = compiled.step(step_id)
        manifest = compiled.manifests[step_id]
        skill = self.registry.get(step.skill)
        rec = StepRecord(
            id=step_id,
            skill=step.skill,
            name=step.name or manifest.name,
            status="running",
            started_at=utcnow(),
        )
        t0 = time.time()
        logger.emit("step.started", step_id=step_id, skill=step.skill, name=rec.name, when=step.when)
        try:
            self._execute(
                step, skill, manifest, rec, store, compiled, scope, logger, run_id, run_dir,
                t0=t0, resume=resume, prev_steps=prev_steps,
            )
        except CancelledError as exc:
            rec.status = "cancelled"
            rec.error = str(exc)
            rec.error_kind = "cancelled"
            rec.duration_s = round(time.time() - t0, 3)
            logger.emit("step.finished", step_id=step_id, status="cancelled", duration_s=rec.duration_s, error=str(exc))
        except Exception as exc:
            rec.status = "failed"
            rec.error = f"{type(exc).__name__}: {exc}"
            rec.error_kind = _parse_error_kind(exc)
            if isinstance(exc, VisionAgentError) and getattr(exc, "kind", "") == "workflow_invalid":
                rec.error = str(exc)
            rec.duration_s = round(time.time() - t0, 3)
            logger.emit("step.finished", step_id=step_id, status="failed", duration_s=rec.duration_s, error=rec.error,
                        error_kind=rec.error_kind)
            logger.log("error", f"{step_id} 失败：{rec.error}")
        if rec.status != "cached":
            rec.duration_s = round(time.time() - t0, 3)
        rec.finished_at = utcnow()
        store.save_step(rec)
        return step_id, rec

    def _execute(
        self, step, skill, manifest, rec, store, compiled, scope, logger, run_id, run_dir,
        *, t0: float = 0.0, resume: bool = False, prev_steps: dict[str, StepRecord] | None = None,
    ):
        # 1) 条件
        if step.when is not None:
            cond = evaluate(step.when, scope)
            if not _truthy(cond):
                rec.status = "skipped"
                rec.skip_reason = f"when=false（{step.when}）"
                logger.emit("step.skipped", step_id=step.id, reason=rec.skip_reason)
                return

        # 2) 输入/参数（foreach 时留到每一项内部再解析，因为要用迭代变量）
        foreach_items = None
        if step.foreach is not None:
            foreach_items = resolve(step.foreach.items, scope)
            if foreach_items is None:
                foreach_items = []
            if not isinstance(foreach_items, (list, tuple)):
                raise InvalidInputError(f"foreach.items 必须是列表，收到 {type(foreach_items).__name__}")
            hash_inputs = step.with_
            hash_params = step.params
        else:
            hash_inputs = {k: resolve(v, scope) for k, v in step.with_.items()}
            hash_params = self._build_params(skill, step.params, scope).model_dump()

        # 3) 断点续跑缓存：仅在 resume=True 且输入指纹与上次成功记录完全一致时复用
        input_hash = _hash({
            "skill": manifest.id,
            "version": manifest.version,
            "inputs": hash_inputs,
            "params": hash_params,
            "foreach": list(foreach_items) if foreach_items is not None else None,
        })
        rec.input_hash = input_hash
        if resume:
            prev = (prev_steps or {}).get(step.id) or self._prev_record(store, step.id)
            if prev and prev.status in ("succeeded", "cached") and prev.input_hash == input_hash:
                rec.status = "cached"
                rec.outputs = prev.outputs
                rec.metrics = prev.metrics
                rec.artifacts = prev.artifacts
                rec.duration_s = prev.duration_s
                rec.message = "复用上次成功结果（输入指纹一致）"
                logger.emit("step.cached", step_id=step.id, input_hash=input_hash[:12])
                return

        # 4) 执行（含 foreach / 重试 / 超时）
        if foreach_items is not None and step.foreach is not None:
            result = self._run_foreach(step, skill, manifest, step.with_, step.params, foreach_items,
                                       rec, logger, run_id, run_dir, scope)
        else:
            resolved_params = self._build_params(skill, step.params, scope)
            result = self._invoke_with_retry(step, skill, manifest, hash_inputs, resolved_params,
                                             rec, logger, run_id, run_dir)

        unknown = set(result.outputs) - set(manifest.outputs)
        if unknown:
            rec.warnings.append(f"输出 {sorted(unknown)} 未在 manifest 声明")
        missing = [k for k in manifest.outputs if k not in result.outputs]
        if missing and all(not manifest.outputs[k].required for k in missing):
            pass
        elif missing:
            rec.warnings.append(f"缺少声明的输出 {missing}")

        rec.status = "succeeded"
        rec.outputs = result.outputs
        rec.metrics = result.metrics
        rec.artifacts = result.artifacts
        rec.message = result.message
        rec.warnings.extend(result.warnings)
        rec.duration_s = round(time.time() - t0, 3) if t0 else rec.duration_s
        logger.emit(
            "step.finished",
            step_id=step.id,
            status="succeeded",
            duration_s=rec.duration_s,
            metrics=result.metrics,
            message=result.message,
            artifacts=[a.model_dump() for a in result.artifacts],
        )

    def _prev_record(self, store: RunStore, step_id: str) -> StepRecord | None:
        try:
            return store.load_steps().get(step_id)
        except Exception:
            return None

    def _build_params(self, skill: Skill, raw_params: dict[str, Any], scope: dict[str, Any]):
        resolved = resolve(raw_params or {}, scope)
        try:
            base = skill.params_model()().model_dump()
        except Exception:
            base = {}
        merged = {**base, **resolved}
        return skill.validate_params(merged)

    # -- 调用 -------------------------------------------------------------
    def _invoke_with_retry(self, step, skill, manifest, inputs, params_model, rec, logger, run_id, run_dir):
        retry = step.retry
        attempts = retry.max_attempts if retry else 1
        delay = retry.delay_s if retry else 0.0
        backoff = retry.backoff if retry else 1.0
        jitter = retry.jitter if retry else 0.0
        last_exc: BaseException | None = None

        for attempt in range(1, attempts + 1):
            rec.attempts = attempt
            if attempt > 1:
                logger.emit("step.retry", step_id=step.id, attempt=attempt, max_attempts=attempts)
            try:
                return self._invoke(step, skill, inputs, params_model, rec, logger, run_id, run_dir, attempt)
            except CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt >= attempts or not _is_retryable(exc):
                    raise
                wait = delay * (backoff ** (attempt - 1)) + random.uniform(0, jitter)
                logger.log("warning", f"{step.id} 第 {attempt}/{attempts} 次失败（{exc}），{wait:.1f}s 后重试")
                end = time.time() + wait
                while time.time() < end:
                    if self._cancel.is_set():
                        raise CancelledError("重试等待期间被取消")
                    time.sleep(min(0.2, max(0.0, end - time.time())))
        assert last_exc is not None
        raise last_exc

    def _invoke(self, step, skill, inputs, params_model, rec, logger, run_id, run_dir, attempt):
        cfg = self.config
        step_local = threading.Event()
        combined = _CombinedEvent(self._cancel, step_local)
        ctx = SkillContext(
            run_id=run_id,
            run_dir=run_dir,
            config=cfg,
            logger=logger,
            step_id=step.id,
            attempt=attempt,
            cancel_event=combined,  # type: ignore[arg-type]
        )
        timeout = step.timeout_s or skill.manifest().timeout_s

        def call() -> SkillResult:
            out = skill.run(ctx, inputs, params_model)
            if isinstance(out, SkillResult):
                return out
            if isinstance(out, dict):
                return SkillResult(outputs=out)
            raise InvalidInputError(f"{skill.id}.run() 必须返回 SkillResult，收到 {type(out).__name__}")

        if not timeout:
            return call()

        box: dict[str, Any] = {}

        def target():
            try:
                box["result"] = call()
            except BaseException as exc:  # noqa: BLE001
                box["error"] = exc

        thread = threading.Thread(target=target, name=f"skill-{step.id}", daemon=True)
        deadline = time.time() + float(timeout)
        thread.start()
        while thread.is_alive():
            if self._cancel.is_set():
                step_local.set()
                thread.join(0.5)
                raise CancelledError(f"{step.id} 在执行期间被取消")
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            thread.join(min(0.25, remaining))
        if thread.is_alive():
            step_local.set()  # 通知 skill 自行退出（协作式）
            raise SkillTimeoutError(f"{step.id} 超过 {timeout}s 未完成（已请求中止）")
        if "error" in box:
            raise box["error"]
        return box["result"]

    # -- foreach ----------------------------------------------------------
    def _run_foreach(self, step, skill, manifest, raw_inputs, raw_params, items, rec,
                     logger, run_id, run_dir, base_scope):
        fe = step.foreach
        assert fe is not None
        total = len(items)
        logger.emit("step.foreach", step_id=step.id, total=total, concurrency=fe.concurrency)
        results: list[SkillResult | None] = [None] * total
        errors: list[dict[str, Any]] = []
        done = 0
        lock = threading.Lock()
        try:
            base_params = skill.params_model()().model_dump()
        except Exception:
            base_params = {}

        def item_scope(idx: int, item: Any) -> dict[str, Any]:
            return {**base_scope, fe.as_: item, "item": item, "index": idx}

        def run_item(idx: int, item: Any) -> SkillResult:
            nonlocal done
            if self._cancel.is_set():
                raise CancelledError(f"{step.id}[{idx}] 运行被取消")
            local_scope = item_scope(idx, item)
            try:
                iter_inputs = {k: resolve(v, local_scope) for k, v in raw_inputs.items()}
                iter_params = skill.validate_params({**base_params, **resolve(raw_params, local_scope)})
            except Exception as exc:
                raise InvalidInputError(f"第 {idx} 项绑定失败：{exc}") from exc
            ctx = SkillContext(
                run_id=run_id,
                run_dir=run_dir,
                config=self.config,
                logger=logger,
                step_id=f"{step.id}[{idx}]",
                attempt=max(1, rec.attempts),
                cancel_event=self._cancel,  # type: ignore[arg-type]
            )
            ctx.progress(idx, total, f"{step.id} 第 {idx + 1}/{total} 项")
            out = skill.run(ctx, iter_inputs, iter_params)
            if isinstance(out, dict):
                out = SkillResult(outputs=out)
            with lock:
                done += 1
                logger.emit("step.item", step_id=step.id, index=idx, done=done, total=total)
            return out

        def safe(idx: int, item: Any) -> tuple[int, SkillResult | None, Exception | None]:
            try:
                return idx, run_item(idx, item), None
            except BaseException as exc:  # noqa: BLE001
                return idx, None, exc

        if fe.concurrency <= 1:
            outputs_iter = []
            for i, it in enumerate(items):
                res_pair = safe(i, it)
                outputs_iter.append(res_pair)
                if res_pair[2] is not None and (isinstance(res_pair[2], CancelledError) or not step.continue_on_error):
                    break
        else:
            with ThreadPoolExecutor(max_workers=fe.concurrency) as pool:
                outputs_iter = list(pool.map(lambda pair: safe(*pair), list(enumerate(items))))

        item_warnings: list[str] = []
        for idx, res, exc in sorted(outputs_iter, key=lambda t: t[0]):
            if exc is not None:
                if isinstance(exc, CancelledError):
                    raise exc
                if not step.continue_on_error:
                    raise exc
                errors.append({"index": idx, "error": f"{type(exc).__name__}: {exc}"})
                item_warnings.append(f"第 {idx} 项失败：{exc}")
                continue
            results[idx] = res

        # 聚合
        aggregated: dict[str, Any] = {}
        for name in manifest.outputs:
            values = [r.outputs.get(name) if r else None for r in results]
            if fe.collect == "dict":
                keys = []
                for i, it in enumerate(items):
                    if fe.key:
                        keys.append(str(resolve(fe.key, item_scope(i, it))))
                    else:
                        keys.append(str(i))
                aggregated[name] = dict(zip(keys, values))
            else:
                aggregated[name] = values
        metrics: dict[str, float] = {}
        for r in results:
            if not r:
                continue
            for k, v in r.metrics.items():
                if isinstance(v, (int, float)):
                    metrics[k] = metrics.get(k, 0) + float(v)
        metrics.setdefault("processed", float(total - len(errors)))
        metrics["failed"] = float(len(errors))
        artifacts = [a for r in results if r for a in r.artifacts]
        messages = [r.message for r in results if r and r.message]
        rec.iterations = errors
        rec.message = messages[0] if messages else f"处理 {total - len(errors)}/{total} 项"
        return SkillResult(outputs=aggregated, metrics=metrics, artifacts=artifacts,
                           message=rec.message, warnings=item_warnings)

    # -- scope ------------------------------------------------------------
    @property
    def _current_scope(self) -> dict[str, Any]:
        return getattr(self, "_scope_cache", {})

    def _scope(self, spec, inputs, params, records, run_id, run_dir) -> dict[str, Any]:
        steps: dict[str, Any] = {}
        for sid, rec in records.items():
            steps[sid] = {
                "outputs": rec.outputs,
                "status": rec.status,
                "metrics": rec.metrics,
                "error": rec.error,
                "artifacts": [a.model_dump() for a in rec.artifacts],
                "message": rec.message,
            }
        # 过滤疑似密钥类环境变量，防止工作流表达式 ${env.*} 意外泄露凭据
        _secret_tokens = ("KEY", "SECRET", "TOKEN", "PASS", "AUTH", "CREDENTIAL")
        safe_env = {
            k: v for k, v in os.environ.items()
            if not any(tok in k.upper() for tok in _secret_tokens)
        }
        scope = {
            "inputs": inputs,
            "params": params,
            "steps": steps,
            "run": {"id": run_id, "dir": str(run_dir), "workflow": spec.name},
            "env": safe_env,
        }
        self._scope_cache = scope
        return scope

    def _new_record(self, compiled, sid, status: StepStatus, reason: str = "") -> StepRecord:
        step = compiled.step(sid)
        manifest = compiled.manifests.get(sid)
        return StepRecord(
            id=sid,
            skill=step.skill,
            name=step.name or (manifest.name if manifest else ""),
            status=status,
            skip_reason=reason,
            finished_at=utcnow(),
        )

    @staticmethod
    def _final_status(
        status: dict[str, StepStatus],
        engine_error: str | None,
        *,
        compiled: CompiledWorkflow | None = None,
    ) -> str:
        vals = list(status.values())
        if engine_error:
            return "failed" if "cancelled" not in vals else "cancelled"
        if "cancelled" in vals:
            return "cancelled"
        if "blocked" in vals:
            return "failed"
        if "failed" in vals:
            if compiled is not None:
                fatal = [
                    sid for sid, st in status.items()
                    if st == "failed" and not compiled.step(sid).continue_on_error
                ]
                if not fatal:
                    return "partial"
            return "failed"
        return "succeeded"

    @staticmethod
    def new_run_id(name: str) -> str:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in name.lower())[:32].strip("-")
        return f"{stamp}-{slug}-{uuid.uuid4().hex[:4]}"
