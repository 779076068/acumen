"""autolabel.vlm：多模态大模型（VLM/LLM）批量自动标注，产出伪标签 + 可视化预览。

流程（每张图）：
    读取图片 → 按最长边缩放 → 编码为 JPEG bytes → chat_json（带重试/缓存）
    → parser 解析成归一化 xywh → 汇总成 LabelStore → save_yolo

设计约定：
    - 单图失败不中断整体，记入 failures + warning；全部失败才抛 ExternalServiceError；
    - 缓存键 = sha256(图片 sha256 + 渲染后的 prompt + 模型名 + 缩放参数)，
      命中直接复用原始响应，不再调用 API；
    - 解析在主线程按图片顺序串行执行，避免 allow_new_classes 时类别 id 受线程调度影响；
    - 日志/产物里只出现 provider 名与模型名，绝不写密钥。
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

from pydantic import BaseModel, Field

from ...agent.llm import LLMClient, build_client, estimate_tokens
from ...kernel.artifacts import as_path
from ...kernel.contracts import LLMProviderConfig, PortSpec, SkillResult
from ...kernel.errors import (
    CancelledError,
    ExternalServiceError,
    InvalidInputError,
)
from ...kernel.skill import Skill
from ...shared.draw import render_overlay
from ...shared.images import image_sha256, open_rgb, resolve_images, thumbnail
from ...shared.labels import ClassMap, Detection, LabelStore, load_labels, save_yolo

from .parser import ParseStats, extract_objects, parse_response
from .prompts import build_image_note, build_prompt, build_system

# 重试退避基数（秒）：0.5 * 2^n
RETRY_BASE_S = 0.5
# 写进 raw_results.json 的原始响应文本上限（字符）
RAW_TEXT_LIMIT = 4000
# reference_labels 中无 classes.txt 时生成的占位类名
_PLACEHOLDER_RE = re.compile(r"^class_\d+$")


# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #
class VLMAutolabelParams(BaseModel):
    """VLM 自动标注参数（全部有默认值，UI 可自动生成表单）。"""

    provider_name: str = Field(
        "default",
        description="LLM provider 名称；default 表示使用平台配置的默认 provider",
    )
    model: str | None = Field(
        None,
        description="覆盖 provider 配置中的模型名（留空则用 provider 配置的 vision_model/model）",
    )
    classes: list[str] | None = Field(
        None,
        description="类别名列表，覆盖 inputs.classes（不传则用 inputs.classes 或从 reference_labels 推断）",
    )
    prompt_language: Literal["zh", "en"] = Field(
        "zh", description="提示词语言：zh 中文 / en 英文"
    )
    prompt_template: str | None = Field(
        None, description="自定义提示词模板，支持 {classes} / {image_note} / {extra_instructions} 占位符"
    )
    conf_threshold: float = Field(
        0.4, ge=0.0, le=1.0, description="置信度阈值，低于该值的检测框丢弃"
    )
    max_images: int = Field(0, ge=0, description="最多处理多少张图片，0 表示不限")
    concurrency: int = Field(2, ge=1, le=32, description="并发请求数（线程池大小）")
    max_retries: int = Field(2, ge=0, le=10, description="单张图失败后的重试次数（指数退避 0.5s×2^n）")
    save_preview: bool = Field(True, description="是否输出叠框预览图")
    preview_limit: int = Field(50, ge=0, description="最多生成多少张预览图")
    preview_max_side: int = Field(1280, ge=64, description="预览图最长边像素（控制产物体积）")
    image_max_side: int = Field(1024, ge=64, description="送模型前缩放的最长边像素（省 token）")
    dedupe_iou: float = Field(0.85, ge=0.0, le=1.0, description="同图同类别框去重的 IoU 阈值")
    min_box_area: float = Field(
        0.0005, ge=0.0, le=1.0, description="最小框面积（归一化面积 = w×h），更小的框丢弃"
    )
    allow_new_classes: bool = Field(
        False, description="模型给出类别表外的 label 时：false 丢弃并计数，true 自动追加为新类别"
    )
    allow_mock_fallback: bool = Field(
        False, description="无 API key 时是否降级为 mock provider（结果仅用于演示，summary.mock 会标记）"
    )
    cache: bool = Field(True, description="是否启用结果缓存（同一图片 + 同一提示词 + 同一模型复用上次结果）")
    extra_instructions: str = Field("", description="附加要求，追加到提示词末尾（如“只标注画面中央区域”）")


# --------------------------------------------------------------------------- #
# 内部数据结构
# --------------------------------------------------------------------------- #
@dataclass
class _ImageOutcome:
    """单图 worker 的产出（尚未解析，解析在主线程做以保证确定性）。"""

    name: str
    path: Path
    width: int
    height: int
    payload: Any
    raw_text: str
    cache_hit: bool = False
    attempts: int = 1
    llm_calls: int = 1
    tokens: int = 0


# --------------------------------------------------------------------------- #
# Skill
# --------------------------------------------------------------------------- #
class VLMAutolabel(Skill):
    """用多模态大模型给图片目录批量打伪标签，并输出预览与统计。"""

    id = "autolabel.vlm"
    name = "VLM 批量自动标注"
    category = "autolabel"
    summary = "调用多模态大模型（openai/ollama/anthropic/mock）批量打伪标签，输出 YOLO 标签、叠框预览、成本与失败清单"
    description = (
        "对图片目录逐图调用视觉大模型，要求其返回归一化中心点框的 JSON，"
        "解析后写出 YOLO txt + classes.txt + data.yaml，并生成预览图、统计汇总、"
        "逐图失败清单与原始响应（便于追溯与二次清洗）。支持并发、重试、结果缓存、"
        "类别表校验与新增类别。"
    )
    Inputs = {
        "images": PortSpec(
            type="image_set", required=True,
            description="待标注图片：目录 / 单图 / 路径列表 / dataset.scan 的去重结果（{\"images\": [...]}）",
        ),
        "classes": PortSpec(
            type="json", required=False, default=None,
            description="类别名列表或 {id: name} 字典；也可从 reference_labels 推断",
        ),
        "reference_labels": PortSpec(
            type="label_set", required=False, default=None,
            description="已有标签集，用于推断类别表（少样本提示的类别来源）",
        ),
    }
    Outputs = {
        "labels": PortSpec(type="label_set", description="YOLO 标签目录（txt + classes.txt + data.yaml）"),
        "preview": PortSpec(type="image_dir", description="叠框预览图目录"),
        "summary": PortSpec(type="json", description="统计、成本、provider 信息与失败项汇总"),
        "failures": PortSpec(type="table", description="逐图失败原因表"),
        "labels_json": PortSpec(type="file", description="原始结构化结果 raw_results.json，便于追溯"),
    }
    Params = VLMAutolabelParams
    Tags = ["autolabel", "vlm", "llm", "pseudo-label"]
    TimeoutS = 3600

    def __init__(self, client_factory: Callable[[Any, LLMProviderConfig], Any] | None = None):
        # 测试注入点：client_factory(ctx, cfg) -> LLMClient（需提供 cfg / chat_json）
        self._client_factory = client_factory

    # -- 主流程 -----------------------------------------------------------
    def run(self, ctx, inputs: dict[str, Any], params: VLMAutolabelParams) -> SkillResult:
        started = time.perf_counter()
        image_value = inputs.get("images")
        files = resolve_images(image_value)
        if params.max_images and params.max_images > 0:
            files = files[: params.max_images]
        if not files:
            raise InvalidInputError("图片输入为空：请提供图片目录、图片清单或 dataset.scan 的去重结果")
        image_root = _images_root(image_value, files)

        class_map, class_source = _resolve_classes(ctx, inputs, params)
        client, model_name, is_mock = self._make_client(ctx, params)
        system = build_system(params.prompt_language)
        class_names = class_map.names
        cache_dir = ctx.out_dir("cache")
        labels_dir = ctx.out_dir("labels")
        preview_dir = ctx.out_dir("preview")

        ctx.info(
            f"VLM 自动标注开始：{len(files)} 张图，provider={_safe_provider(client)}，"
            f"model={model_name}，classes={len(class_names)}（来源 {class_source}），并发 {params.concurrency}"
        )

        store = LabelStore(
            class_map=class_map,
            format="yolo",
            meta={
                "provider": _safe_provider(client),
                "model": model_name,
                "mock": is_mock,
                "class_source": class_source,
            },
        )
        stats_total = ParseStats()
        failures: list[dict[str, Any]] = []
        raw_records: list[dict[str, Any]] = []
        preview_jobs: list[tuple[Path, str, list[Detection]]] = []
        images_ok = images_empty = cache_hits = 0
        tokens_total = llm_calls = attempts_total = 0

        def worker(index: int, path: Path) -> _ImageOutcome:
            return self._label_image(
                ctx, path, class_names, system, client, params, model_name, cache_dir
            )

        done = 0
        for index, path, outcome, error in _iter_parallel(ctx, files, worker, params.concurrency):
            done += 1
            name = _image_key(path, image_root)
            if error is not None:
                message = _short_error(error)
                failures.append({"image": name, "error": message})
                raw_records.append(
                    {"image": name, "raw_response_text": "", "objects": [], "error": message}
                )
                ctx.warn(f"标注失败：{name} — {message}")
            else:
                assert outcome is not None
                cache_hits += 1 if outcome.cache_hit else 0
                tokens_total += outcome.tokens
                llm_calls += outcome.llm_calls
                attempts_total += outcome.attempts
                try:
                    parsed = parse_response(
                        outcome.payload,
                        class_map,
                        image_size=(outcome.width, outcome.height),
                        conf_threshold=params.conf_threshold,
                        dedupe_iou=params.dedupe_iou,
                        min_box_area=params.min_box_area,
                        allow_new_classes=params.allow_new_classes,
                    )
                except Exception as exc:  # 结构异常：记失败但不中断
                    message = _short_error(exc)
                    failures.append({"image": name, "error": f"解析失败：{message}"})
                    raw_records.append({
                        "image": name,
                        "raw_response_text": outcome.raw_text[:RAW_TEXT_LIMIT],
                        "objects": [],
                        "error": f"解析失败：{message}",
                    })
                    ctx.warn(f"解析失败：{name} — {message}")
                else:
                    images_ok += 1
                    stats_total.add(parsed.stats)
                    store_item = store_add(store, name, path, outcome, parsed.detections)
                    if not parsed.detections:
                        images_empty += 1
                    else:
                        preview_jobs.append((path, name, parsed.detections))
                    raw_records.append({
                        "image": name,
                        "raw_response_text": outcome.raw_text[:RAW_TEXT_LIMIT],
                        "objects": [d.to_dict(with_name=True) for d in parsed.detections],
                        "error": None,
                    })
                    ctx.debug(
                        f"{name}: 框 {len(parsed.detections)}，丢弃 {parsed.stats.dropped_total}"
                        + (f"，缓存命中" if outcome.cache_hit else "")
                    )
            ctx.progress(done, len(files), f"已处理 {done}/{len(files)} 张（成功 {images_ok}，失败 {len(failures)}）")

        # 全部失败：保留 raw_results 供排障，然后按契约抛可重试错误
        if images_ok == 0:
            raw_art = ctx.save_json("raw_results.json", raw_records, kind="file")
            first_error = failures[0]["error"] if failures else "未知错误"
            raise ExternalServiceError(
                f"全部 {len(files)} 张图片标注失败（最后错误：{first_error}）"
                f"；原始响应见 {raw_art.path}",
                retryable=True,
            )

        # 写 YOLO 标签（5 列，可直接训练；置信度留在 raw_results.json / summary 里）
        save_yolo(store, labels_dir, include_score=False)
        labels_art = ctx.save_artifact(
            labels_dir,
            kind="label_set",
            meta={
                "format": "yolo",
                "images": images_ok,
                "boxes": store.total_boxes(),
                "classes": len(class_map),
                "provider": _safe_provider(client),
                "model": model_name,
                "mock": is_mock,
            },
        )

        # 预览（只画成功且非空的图）
        preview_count = 0
        if params.save_preview and params.preview_limit > 0:
            for path, name, detections in preview_jobs[: params.preview_limit]:
                ctx.check_cancel()
                out_path = preview_dir / f"{name}.jpg"
                try:
                    render_overlay(
                        path,
                        detections,
                        out_path,
                        class_map,
                        show_score=True,
                        max_side=params.preview_max_side,
                    )
                    preview_count += 1
                except Exception as exc:  # 预览失败不影响标签产出
                    ctx.warn(f"预览生成失败：{name} — {_short_error(exc)}")
        preview_art = ctx.save_artifact(
            preview_dir,
            kind="image_dir",
            meta={"images": preview_count, "total_with_boxes": len(preview_jobs),
                  "limit": params.preview_limit},
        )

        # 原始结果 + 汇总
        raw_art = ctx.save_json("raw_results.json", raw_records, kind="file")
        elapsed = round(time.perf_counter() - started, 3)
        summary = _build_summary(
            client=client,
            model_name=model_name,
            is_mock=is_mock,
            class_map=class_map,
            store=store,
            files_total=len(files),
            images_ok=images_ok,
            images_empty=images_empty,
            failures=failures,
            stats=stats_total,
            tokens=tokens_total,
            llm_calls=llm_calls,
            attempts=attempts_total,
            cache_hits=cache_hits,
            elapsed_s=elapsed,
            previews=preview_count,
            params=params,
            class_source=class_source,
        )
        summary_art = ctx.save_json("summary.json", summary, kind="json")

        warnings = [f"{item['image']}: {item['error']}" for item in failures[:10]]
        if len(failures) > len(warnings):
            warnings.append(f"另有 {len(failures) - len(warnings)} 张失败，详见 summary.failures")
        if is_mock:
            warnings.append("使用 mock provider，结果为固定/模拟响应，仅用于流程验证")
        if stats_total.added_classes:
            warnings.append(
                f"模型给出类别表外标签 {len(stats_total.added_classes)} 个，已追加为新类别："
                + "、".join(stats_total.added_classes[:10])
            )

        message = (
            f"已标注 {images_ok}/{len(files)} 张（空图 {images_empty}），共 {store.total_boxes()} 个框，"
            f"{len(class_map)} 个类别；失败 {len(failures)} 张；"
            f"tokens≈{tokens_total}，调用 {llm_calls} 次，缓存命中 {cache_hits}"
            + ("；mock 模式" if is_mock else "")
        )
        ctx.info(message)

        return SkillResult(
            outputs={
                "labels": labels_art,
                "preview": preview_art,
                "summary": summary,
                "failures": failures,
                "labels_json": raw_art,
            },
            metrics={
                "images_total": float(len(files)),
                "images_ok": float(images_ok),
                "images_empty": float(images_empty),
                "images_failed": float(len(failures)),
                "boxes": float(store.total_boxes()),
                "num_classes": float(len(class_map)),
                "conf_mean": float(summary["conf_mean"]),
                "tokens": float(tokens_total),
                "llm_calls": float(llm_calls),
                "attempts": float(attempts_total),
                "cache_hits": float(cache_hits),
                "elapsed_s": float(elapsed),
                "previews": float(preview_count),
                "dropped_boxes": float(stats_total.dropped_total),
            },
            data={"summary_file": summary_art, "class_source": class_source},
            message=message,
            warnings=warnings,
        )

    # -- 单图 -------------------------------------------------------------
    def _label_image(
        self,
        ctx,
        path: Path,
        class_names: list[str],
        system: str,
        client: Any,
        params: VLMAutolabelParams,
        model_name: str,
        cache_dir: Path,
    ) -> _ImageOutcome:
        ctx.check_cancel()
        name = path.stem
        width, height, image_bytes = _encode_image(path, params.image_max_side)
        prompt = build_prompt(
            class_names,
            language=params.prompt_language,
            image_note=build_image_note(path.name, width, height, params.prompt_language),
            extra_instructions=params.extra_instructions,
            template=params.prompt_template,
        )
        cache_path = cache_dir / f"{_cache_key(path, prompt, model_name, params.image_max_side)}.json"

        if params.cache:
            cached = _read_cache(cache_path)
            if cached is not None:
                ctx.debug(f"{name}: 命中缓存 {cache_path.name}")
                return _ImageOutcome(
                    name=name, path=path, width=width, height=height,
                    payload=cached["payload"], raw_text=cached["raw_text"],
                    cache_hit=True, attempts=0, llm_calls=0, tokens=0,
                )

        last_error: Exception | None = None
        tokens = 0
        calls = 0
        for attempt in range(params.max_retries + 1):
            ctx.check_cancel()
            calls += 1
            tokens += estimate_tokens(system) + estimate_tokens(prompt)
            try:
                payload, response = client.chat_json(
                    prompt, system=system, images=[image_bytes], json_mode=True
                )
                # 结构校验放在这里：结构不可识别时按可重试失败处理
                extract_objects(payload)
                tokens += estimate_tokens(getattr(response, "text", "") or "")
                outcome = _ImageOutcome(
                    name=name, path=path, width=width, height=height,
                    payload=payload, raw_text=str(getattr(response, "text", "") or ""),
                    cache_hit=False, attempts=attempt + 1, llm_calls=calls, tokens=tokens,
                )
                if params.cache:
                    _write_cache(
                        cache_path,
                        {
                            "version": 1,
                            "image": path.name,
                            "image_sha256": image_sha256(path),
                            "model": model_name,
                            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                            "raw_text": outcome.raw_text,
                            "payload": payload,
                            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        },
                    )
                return outcome
            except CancelledError:
                raise
            except Exception as exc:  # 网络错误 / JSON 错误 / 结构错误
                last_error = exc
                if attempt >= params.max_retries:
                    break
                delay = RETRY_BASE_S * (2 ** attempt)
                ctx.warn(
                    f"{name}: 第 {attempt + 1} 次调用失败（{_short_error(exc)}），"
                    f"{delay:.1f}s 后重试"
                )
                _sleep_with_cancel(ctx, delay)
        raise ExternalServiceError(
            f"{name}: 重试 {params.max_retries} 次后仍失败：{_short_error(last_error)}"
        ) from last_error

    # -- 客户端 -----------------------------------------------------------
    def _make_client(
        self, ctx, params: VLMAutolabelParams
    ) -> tuple[Any, str, bool]:
        """解析 provider 并构造客户端，返回 (client, 模型名, 是否 mock)。"""
        provider_name = None if params.provider_name in (None, "", "default") else params.provider_name
        cfg = ctx.config.provider(provider_name)
        if params.model:
            # 视觉调用优先用 vision_model，覆盖时两者一起改，保证实际生效
            cfg = cfg.model_copy(update={"model": params.model, "vision_model": params.model})

        if self._client_factory is not None:
            client = self._client_factory(ctx, cfg)
        else:
            api_key = ctx.provider_key(cfg)
            try:
                client = build_client(
                    cfg, api_key, allow_mock_fallback=params.allow_mock_fallback
                )
            except ExternalServiceError as exc:
                raise InvalidInputError(
                    f"provider `{cfg.name}` 无可用密钥：请在控制台「模型」页填写 API Key，"
                    f"或设置环境变量 {cfg.api_key_env}；"
                    "或把 params.allow_mock_fallback 设为 true 降级为 mock（仅演示）"
                ) from exc

        client_cfg = getattr(client, "cfg", cfg)
        model_name = str(
            getattr(client_cfg, "vision_model", None) or getattr(client_cfg, "model", "") or ""
        )
        is_mock = str(getattr(client_cfg, "kind", "") or "") == "mock"
        if is_mock:
            ctx.warn("当前 provider 为 mock：标注结果仅用于流程验证，不代表真实视觉能力")
        return client, model_name, is_mock


# --------------------------------------------------------------------------- #
# 辅助：路径 / 类别 / 图片
# --------------------------------------------------------------------------- #
def _input_path(value: Any, field_name: str) -> Path:
    if value is None:
        raise InvalidInputError(f"缺少必需输入 `{field_name}`")
    try:
        return as_path(value)
    except InvalidInputError:
        raise
    except Exception as exc:
        raise InvalidInputError(f"输入 `{field_name}` 不是合法路径：{value!r}") from exc


def _image_key(path: Path, root: Path) -> str:
    """标签文件名：子目录用下划线拼前缀，避免同名覆盖。"""
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = Path(path.name)
    if len(rel.parts) > 1:
        return "_".join([*rel.parts[:-1], rel.stem])
    return rel.stem


def _images_root(value: Any, paths: list[Path]) -> Path:
    """推断图片集的公共根目录，用于生成稳定的标签文件名（子目录加前缀）。

    image_set 可能是目录、单图、路径列表或 dataset.scan 的记录列表：
    目录/单图直接取其父目录；列表则取所有父目录的公共前缀。
    """
    try:
        direct = as_path(value)
    except Exception:
        direct = None
    if direct is not None:
        if direct.is_dir():
            return direct
        if direct.is_file():
            return direct.parent
    parents = [str(p.parent) for p in paths]
    if not parents:
        return Path(".")
    if len(set(parents)) == 1:
        return Path(parents[0])
    try:
        import os

        return Path(os.path.commonpath(parents))
    except (ValueError, OSError):
        return Path(parents[0])


def _resolve_classes(ctx, inputs: dict[str, Any], params: VLMAutolabelParams) -> tuple[ClassMap, str]:
    """类别表来源优先级：params.classes > inputs.classes > reference_labels > 模型自命名。"""
    raw = params.classes if params.classes else inputs.get("classes")
    if raw is not None and raw != "":
        try:
            class_map = _class_map_from_value(raw)
        except Exception as exc:
            raise InvalidInputError(f"类别表解析失败：{exc}") from exc
        if not class_map.names:
            raise InvalidInputError("类别表为空：classes 至少需要一个类别名")
        return class_map, "classes"

    reference = inputs.get("reference_labels")
    if reference is not None:
        ref_path = _input_path(reference, "reference_labels")
        try:
            store = load_labels(ref_path)
        except Exception as exc:
            raise InvalidInputError(f"读取 reference_labels 失败：{exc}") from exc
        if store.class_map.names:
            if all(_PLACEHOLDER_RE.match(n) for n in store.class_map.names):
                ctx.warn(
                    "reference_labels 只有占位类名（class_N），建议显式提供 classes 以获得可读标签"
                )
            return store.class_map.copy(), "reference_labels"

    if params.allow_new_classes:
        ctx.warn("未提供类别表：按 allow_new_classes=true 由模型自行命名类别（类别 id 依出现顺序生成）")
        return ClassMap([]), "model"

    raise InvalidInputError(
        "缺少类别表：请通过 inputs.classes 或 params.classes 提供类别名，"
        "或提供 reference_labels，或把 allow_new_classes 设为 true 让模型自行命名"
    )


def _clean_class_name(name: Any) -> str:
    """去掉 shell/JSON 残留的方括号与引号：'[circle' → 'circle'，'"cat"' → 'cat'。"""
    text = str(name).strip()
    text = text.strip("[]")
    text = text.strip().strip('"').strip("'").strip()
    return text


def _class_map_from_value(value: Any) -> ClassMap:
    """支持 list[str] / list[dict] / dict{id:name} / dict{names:[...]} / 逗号或换行分隔字符串。

    对字符串做容错：`["cat", "dog"]`、`[cat,dog]`、`cat,dog`、逐行书写都能解析，
    避免命令行引号被 shell 吃掉后把方括号当成类名。
    """
    if isinstance(value, ClassMap):
        return value.copy()
    if isinstance(value, dict):
        return ClassMap.from_dict(value)
    if isinstance(value, (list, tuple)):
        names: list[str] = []
        for item in value:
            if isinstance(item, dict):
                name = item.get("name") or item.get("label") or item.get("class_name")
                if name is None:
                    raise ValueError(f"类别项缺少 name：{item!r}")
                names.append(_clean_class_name(name))
            else:
                names.append(_clean_class_name(item))
        names = [n for n in names if n]
        if not names:
            raise ValueError("类别表为空")
        return ClassMap(names)
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        parts = [_clean_class_name(p) for p in re.split(r"[,，\n]", text)]
        parts = [p for p in parts if p]
        if not parts:
            raise ValueError("字符串类别表为空")
        return ClassMap(parts)
    raise ValueError(f"不支持的类别表类型：{type(value).__name__}")


def _encode_image(path: Path, max_side: int) -> tuple[int, int, bytes]:
    """读取图片 → 记原图尺寸 → 缩放 → 统一编码为 JPEG bytes（省 token/带宽）。"""
    try:
        img = open_rgb(path)
    except Exception as exc:
        raise InvalidInputError(f"图片无法解码：{path.name}（{_short_error(exc)}）") from exc
    width, height = img.size
    if max_side and max(width, height) > max_side:
        img = thumbnail(img, max_side)
    buffer = io.BytesIO()
    try:
        img.save(buffer, format="JPEG", quality=90)
    except Exception as exc:
        raise InvalidInputError(f"图片编码失败：{path.name}（{_short_error(exc)}）") from exc
    return int(width), int(height), buffer.getvalue()


# --------------------------------------------------------------------------- #
# 辅助：缓存
# --------------------------------------------------------------------------- #
def _cache_key(path: Path, prompt: str, model_name: str, image_max_side: int) -> str:
    """缓存键：图片内容 sha256 + 渲染后 prompt + 模型名 + 缩放参数。"""
    material = json.dumps(
        {
            "image_sha256": image_sha256(path),
            "prompt": prompt,
            "model": model_name,
            "image_max_side": int(image_max_side),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


def _read_cache(path: Path) -> dict[str, Any] | None:
    """读缓存；文件损坏/结构不对/内容不可解析时返回 None（当作未命中重新请求）。"""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or "payload" not in data:
        return None
    try:
        extract_objects(data["payload"])
    except InvalidInputError:
        return None
    return {"payload": data["payload"], "raw_text": str(data.get("raw_text") or "")}


def _write_cache(path: Path, data: dict[str, Any]) -> None:
    """原子写缓存；失败不影响主流程（缓存只是加速）。"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        return


# --------------------------------------------------------------------------- #
# 辅助：并发 / 重试
# --------------------------------------------------------------------------- #
def _iter_parallel(
    ctx,
    files: list[Path],
    fn: Callable[[int, Path], Any],
    concurrency: int,
) -> Iterator[tuple[int, Path, Any, Exception | None]]:
    """有界窗口的线程池迭代：按文件顺序产出结果，保证解析/类别 id 确定性。

    产出 (index, path, result, error)。任一 worker 抛 CancelledError 时向上抛。
    """
    workers = max(1, int(concurrency))
    window = workers * 2
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vlm-label")
    futures: dict[int, Future] = {}
    next_index = 0
    try:
        while next_index < len(files) and len(futures) < window:
            futures[next_index] = pool.submit(fn, next_index, files[next_index])
            next_index += 1
        for index in range(len(files)):
            future = futures.pop(index, None)
            if future is None:
                break
            ctx.check_cancel()
            try:
                result = future.result()
            except CancelledError:
                raise
            except Exception as exc:
                yield index, files[index], None, exc
            else:
                yield index, files[index], result, None
            if next_index < len(files):
                futures[next_index] = pool.submit(fn, next_index, files[next_index])
                next_index += 1
    finally:
        for future in futures.values():
            future.cancel()
        pool.shutdown(wait=False, cancel_futures=True)


def _sleep_with_cancel(ctx, seconds: float) -> None:
    """可被取消打断的退避等待。"""
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        ctx.check_cancel()
        remain = deadline - time.monotonic()
        if remain <= 0:
            return
        time.sleep(min(0.1, remain))


# --------------------------------------------------------------------------- #
# 辅助：汇总
# --------------------------------------------------------------------------- #
def _safe_provider(client: Any) -> str:
    cfg = getattr(client, "cfg", None)
    return str(getattr(cfg, "name", "") or "unknown")


def _short_error(exc: BaseException | None) -> str:
    if exc is None:
        return "未知错误"
    text = str(exc).strip() or exc.__class__.__name__
    return text[:300]


def _build_summary(
    *,
    client: Any,
    model_name: str,
    is_mock: bool,
    class_map: ClassMap,
    store: LabelStore,
    files_total: int,
    images_ok: int,
    images_empty: int,
    failures: list[dict[str, Any]],
    stats: ParseStats,
    tokens: int,
    llm_calls: int,
    attempts: int,
    cache_hits: int,
    elapsed_s: float,
    previews: int,
    params: VLMAutolabelParams,
    class_source: str,
) -> dict[str, Any]:
    scores = [
        det.score
        for item in store.images.values()
        for det in item.detections
        if det.score is not None
    ]
    client_cfg = getattr(client, "cfg", None)
    summary: dict[str, Any] = {
        "provider": _safe_provider(client),
        "provider_kind": str(getattr(client_cfg, "kind", "") or ""),
        "model": model_name,
        "mock": bool(is_mock),
        "images_total": files_total,
        "images_ok": images_ok,
        "images_empty": images_empty,
        "images_failed": len(failures),
        "boxes": store.total_boxes(),
        "boxes_per_image_avg": round(store.total_boxes() / images_ok, 3) if images_ok else 0.0,
        "classes": class_map.names,
        "num_classes": len(class_map),
        "class_source": class_source,
        "added_classes": list(stats.added_classes),
        "per_class": store.class_counts(),
        "conf_mean": round(sum(scores) / len(scores), 4) if scores else 0.0,
        "conf_min": round(min(scores), 4) if scores else 0.0,
        "tokens": tokens,
        "llm_calls": llm_calls,
        "attempts": attempts,
        "cache_hits": cache_hits,
        "elapsed_s": elapsed_s,
        "previews": previews,
        "dropped": stats.to_dict(),
        "params": {
            "prompt_language": params.prompt_language,
            "conf_threshold": params.conf_threshold,
            "dedupe_iou": params.dedupe_iou,
            "min_box_area": params.min_box_area,
            "image_max_side": params.image_max_side,
            "allow_new_classes": params.allow_new_classes,
            "cache": params.cache,
        },
        "failures": failures,
    }
    return summary


def store_add(
    store: LabelStore,
    name: str,
    path: Path,
    outcome: _ImageOutcome,
    detections: list[Detection],
) -> Any:
    """把单图结果登记进 LabelStore（保持图片顺序由主循环决定）。"""
    return store.add(
        name,
        detections,
        width=outcome.width,
        height=outcome.height,
        file_name=path.name,
    )


SKILLS = [VLMAutolabel]

__all__ = ["SKILLS", "VLMAutolabel", "VLMAutolabelParams"]
