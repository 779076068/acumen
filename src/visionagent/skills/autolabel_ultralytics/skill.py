"""autolabel.ultralytics：调用 Ultralytics Platform 托管 VLM1（2B/4B）做零样本标注。

接口契约（已实测）：
    POST https://api.ultralytics.com/v1/predict
    Authorization: Bearer <ULTRALYTICS_API_KEY>
    multipart: model=vlm-2b|vlm-4b, classes=<重复字段>, normalize=true, file=<image>
    返回 images[].results[] = {class, name, box:{x1,y1,x2,y2}}（0-1 坐标，无置信度）

注意：共享推理接口限速 20 请求/分钟，服务端不接受 conf，也不返回 confidence；
因此本地只做坐标裁剪/类别映射，不做置信度过滤，summary 会标注这一点。
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import requests
import yaml
from pydantic import BaseModel, Field

from ...kernel.contracts import PortSpec, SkillResult
from ...kernel.errors import InvalidInputError
from ...kernel.skill import Skill
from ...shared.draw import render_overlay
from ...shared.geometry import clip_xywh
from ...shared.images import image_size, resolve_images
from ...shared.labels import ClassMap, Detection, LabelStore, save_yolo

DEFAULT_ENDPOINT = "https://api.ultralytics.com/v1/predict"
DEFAULT_KEY_ENV = "ULTRALYTICS_API_KEY"
CLOUD_MODELS = ("vlm-2b", "vlm-4b")


class AutoLabelUltralyticsParams(BaseModel):
    """Ultralytics VLM 托管标注参数。"""

    model: str = Field("", description="托管模型：vlm-2b 或 vlm-4b；留空跟随控制台「托管 VLM」设置")
    endpoint: str = Field("", description="推理地址；留空跟随控制台设置，再退回官方默认")
    api_key_env: str = Field(DEFAULT_KEY_ENV, description="API Key 环境变量名；缺省时读 config/local.yaml 的 ultralytics_api_key")
    max_images: int = Field(0, ge=0, description="最多处理多少张图，0 表示全部（试用时建议先设 5）")
    requests_per_minute: int = Field(18, ge=1, le=60, description="请求限速；共享接口上限 20/分钟，默认留余量")
    timeout_s: float = Field(90.0, ge=5.0, le=600.0, description="单次请求超时（秒）")
    max_upload_bytes: int = Field(
        3_500_000, ge=200_000,
        description="单张上传上限（字节）；超过就先等比缩图，避免服务端返回 413",
    )
    upload_max_side: int = Field(2048, ge=320, le=8192, description="缩图后的长边上限（像素）")
    retries: int = Field(3, ge=0, le=8, description="遇到 429/5xx 的重试次数")
    save_preview: bool = Field(True, description="是否生成叠框预览图")
    preview_limit: int = Field(60, ge=0, le=1000, description="最多生成多少张预览图（按框数降序）")
    preview_max_side: int = Field(1280, ge=64, le=8192, description="预览图长边上限（像素）")
    normalize: bool = Field(True, description="请求服务端返回 0-1 坐标（关闭时按图片尺寸换算）")


class _RateLimiter:
    def __init__(self, per_minute: int):
        self.interval = 60.0 / max(1, per_minute)
        self.next_at = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self.next_at - now)
            self.next_at = max(now, self.next_at) + self.interval
        if delay:
            time.sleep(delay)


def _local_yaml(ctx) -> dict:
    local = Path(ctx.config.home) / "config" / "local.yaml"
    if not local.is_file():
        return {}
    try:
        data = yaml.safe_load(local.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


def _resolve_key(ctx, env_name: str) -> str:
    key = os.environ.get(env_name or DEFAULT_KEY_ENV, "").strip()
    if key:
        return key
    # 控制台「托管 VLM」写入的本地密钥优先于直读 YAML
    key = str(getattr(ctx.config, "vlm_key", "") or "").strip()
    if not key:
        key = str(_local_yaml(ctx).get("ultralytics_api_key") or "").strip()
    if not key:
        raise InvalidInputError(
            "未配置 Ultralytics API Key：在控制台「模型配置 → 托管 VLM」里填写，"
            "或写入 config/local.yaml 的 `ultralytics_api_key: ul_...`，"
            "或设置环境变量 ULTRALYTICS_API_KEY。"
        )
    return key


def _resolve_endpoint(ctx, requested: str) -> str:
    """参数留空时跟随控制台配置，再退回内置默认。"""
    return (requested or "").strip() or str(getattr(ctx.config, "vlm_endpoint", "") or "").strip() \
        or str(_local_yaml(ctx).get("vlm_endpoint") or "").strip() or DEFAULT_ENDPOINT


def _resolve_model(ctx, requested: str) -> str:
    return (requested or "").strip() or str(getattr(ctx.config, "vlm_model", "") or "").strip() \
        or str(_local_yaml(ctx).get("vlm_model") or "").strip() or "vlm-2b"


def _names_from(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [str(v) for _, v in sorted(value.items(), key=lambda kv: str(kv[0]))]
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        return [part.strip() for part in value.replace("，", ",").split(",") if part.strip()]
    return []


def _classes_from_dataset(images: Sequence[Path]) -> list[str]:
    """图片位于 <dataset>/images 时，自动读取同级 classes.txt。"""
    if not images:
        return []
    parent = images[0].parent
    for candidate in (parent.parent / "classes.txt", parent / "classes.txt"):
        if candidate.is_file():
            try:
                return [line.strip() for line in candidate.read_text(encoding="utf-8").splitlines() if line.strip()]
            except OSError:
                continue
    return []


def _prepare_upload(path: Path, max_bytes: int, max_side: int) -> tuple[bytes, str, str]:
    """返回要上传的 (内容, 文件名, MIME)。

    共享推理接口对请求体有上限（超了直接 413），所以超过阈值就先等比缩成 JPEG，
    既避免整批失败，也顺带省流量。缩图不影响框坐标——服务端按收到的图归一化。
    """
    raw = path.read_bytes()
    if len(raw) <= max_bytes:
        return raw, path.name, "application/octet-stream"
    shrunk = _shrink(raw, max_side, path)
    return shrunk if shrunk else (raw, path.name, "application/octet-stream")


def _shrink(raw: bytes, max_side: int, path: Path) -> tuple[bytes, str, str] | None:
    """把图片等比缩到长边 max_side 并转成 JPEG；失败返回 None。"""
    from io import BytesIO

    from PIL import Image

    try:
        with Image.open(BytesIO(raw)) as img:
            img = img.convert("RGB")
            width, height = img.size
            longest = max(width, height)
            if longest > max_side:
                scale = max_side / float(longest)
                img = img.resize((max(1, int(width * scale)), max(1, int(height * scale))),
                                 Image.LANCZOS)
            buffer = BytesIO()
            img.save(buffer, format="JPEG", quality=88, optimize=True)
            return buffer.getvalue(), path.stem + ".jpg", "image/jpeg"
    except Exception:  # noqa: BLE001 - 缩图失败就交给上层报错
        return None


def _label_key(path: Path, used: set[str], warn: list[str]) -> str:
    stem = path.stem or "image"
    key = stem
    index = 2
    while key in used:
        key = f"{stem}__{index}"
        index += 1
    if key != stem:
        warn.append(f"图片名重复：{path.name} 的标签键改为 {key}")
    used.add(key)
    return key


def _parse_results(payload: dict[str, Any], shape: Sequence[int] | None, normalize: bool) -> list[dict[str, Any]]:
    images = payload.get("images") or []
    if not images:
        return []
    first = images[0] or {}
    shape = shape or first.get("shape") or [0, 0]
    height, width = int(shape[0] or 0), int(shape[1] or 0)
    results = first.get("results") or []
    boxes: list[dict[str, Any]] = []
    for item in results:
        box = item.get("box") or {}
        try:
            x1, y1, x2, y2 = (float(box.get(k)) for k in ("x1", "y1", "x2", "y2"))
        except (TypeError, ValueError):
            continue
        if not normalize:
            if not width or not height:
                continue
            x1, x2 = x1 / width, x2 / width
            y1, y2 = y1 / height, y2 / height
        elif max(x1, x2, y1, y2) > 1.0 and width and height:
            # 服务端少数情况下忽略 normalize，按像素坐标兜底换算
            x1, x2 = x1 / width, x2 / width
            y1, y2 = y1 / height, y2 / height
        boxes.append({
            "name": str(item.get("name") or f"class_{item.get('class', 0)}"),
            "score": item.get("confidence"),
            "xywh": clip_xywh((((x1 + x2) / 2, (y1 + y2) / 2, abs(x2 - x1), abs(y2 - y1)))),
        })
    return boxes


class UltralyticsVlmAutolabel(Skill):
    id = "autolabel.ultralytics"
    name = "Ultralytics VLM 托管标注"
    category = "autolabel"
    version = "0.1.0"
    summary = "调用 Ultralytics Platform 的 VLM1（2B/4B）做零样本标注，产出 YOLO 标签、预览与摘要"
    description = (
        "把图片发给 Ultralytics 托管 VLM，以自然语言类别（如划痕、脏污、漏泡）出框；"
        "单图一次请求，自动限速与重试。需要 config/local.yaml 的 ultralytics_api_key。"
    )
    Inputs = {
        "images": PortSpec(type="image_set", required=True,
                           description="待标注的图片目录、图片清单或路径列表"),
        "class_names": PortSpec(type="json", required=False, default=None,
                               description="类别名/描述列表；不传时尝试读取数据集 classes.txt"),
    }
    Outputs = {
        "labels": PortSpec(type="label_set", description="YOLO txt 目录 + classes.txt + data.yaml"),
        "preview": PortSpec(type="image_dir", description="叠框预览图目录（可能为空）"),
        "summary": PortSpec(type="json", description="统计摘要（图片/框/类别/耗时/失败数）"),
        "report": PortSpec(type="file", description="summary 的 JSON 文件产物"),
    }
    Params = AutoLabelUltralyticsParams
    Tags = ["autolabel", "ultralytics", "vlm", "zero-shot", "cloud"]
    Needs = []
    Deterministic = False
    TimeoutS = 6 * 3600

    def run(self, ctx, inputs: dict[str, Any], params: AutoLabelUltralyticsParams) -> SkillResult:
        started = time.perf_counter()
        images = resolve_images(inputs["images"])
        if not images:
            raise InvalidInputError("输入里没有可识别的图片")
        if params.max_images:
            images = images[: int(params.max_images)]
        names = _names_from(inputs.get("class_names")) or _classes_from_dataset(images)
        if not names:
            raise InvalidInputError(
                "没有类别名：请传 class_names 列表，或让图片位于包含 classes.txt 的数据集目录下。"
            )
        # 参数留空时跟随控制台「托管 VLM」的配置，其次是内置默认
        params.endpoint = _resolve_endpoint(ctx, params.endpoint)
        params.model = _resolve_model(ctx, params.model)
        if params.model not in CLOUD_MODELS:
            ctx.warn(f"model={params.model} 不在已知托管模型 {CLOUD_MODELS} 中，仍按原样请求")
        key = _resolve_key(ctx, params.api_key_env)
        limiter = _RateLimiter(params.requests_per_minute)
        session = requests.Session()
        session.headers.update({"Authorization": f"Bearer {key}"})

        class_map = ClassMap(names)
        store = LabelStore(class_map=class_map, format="yolo")
        store.meta.update({"skill": self.id, "model": params.model, "endpoint": params.endpoint,
                           "normalize": params.normalize, "cloud": True})
        warnings: list[str] = []
        used: set[str] = set()
        paths_by_key: dict[str, Path] = {}
        failures = 0
        total = len(images)
        for index, path in enumerate(images, start=1):
            ctx.check_cancel()
            key_name = _label_key(path, used, warnings)
            paths_by_key[key_name] = path
            width = height = None
            try:
                width, height = image_size(path)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"{path.name}: 读取尺寸失败（{type(exc).__name__}）")
            detections: list[Detection] = []
            try:
                payload = self._predict(session, limiter, params, path, names)
                for item in _parse_results(payload, (height, width), params.normalize):
                    cid = class_map.id_of(item["name"])
                    score = item.get("score")
                    detections.append(Detection(
                        cid, item["xywh"],
                        float(score) if isinstance(score, (int, float)) else None,
                        item["name"],
                    ))
            except InvalidInputError:
                raise
            except Exception as exc:  # noqa: BLE001 - 单图失败不影响整批
                failures += 1
                warnings.append(f"{path.name}: {type(exc).__name__}: {exc}")
            store.add(key_name, detections, width=width, height=height, file_name=path.name)
            ctx.progress(index, total, f"{path.name} · {len(detections)} 框")
            if len(warnings) > 100:
                warnings = warnings[:100]

        labels_dir = ctx.out_dir("labels")
        save_yolo(store, labels_dir, write_classes=True)
        preview_dir = ctx.out_dir("preview")
        previews = 0
        if params.save_preview and params.preview_limit > 0:
            ranked = sorted(
                (item for item in store.images.values() if item.detections),
                key=lambda item: (-len(item.detections), item.name),
            )[: int(params.preview_limit)]
            for item in ranked:
                src = paths_by_key.get(item.name)
                if not src:
                    continue
                try:
                    render_overlay(src, item.detections, preview_dir / f"{item.name}_pred.jpg",
                                   class_map, show_score=False, max_side=params.preview_max_side)
                    previews += 1
                except Exception as exc:  # noqa: BLE001
                    warnings.append(f"{item.name}: 预览失败（{type(exc).__name__}）")

        elapsed = round(time.perf_counter() - started, 3)
        boxes = store.total_boxes()
        empty = sum(1 for item in store.images.values() if not item.detections)
        summary = {
            "skill": self.id,
            "provider": "ultralytics-platform",
            "model": params.model,
            "endpoint": params.endpoint,
            "images": total,
            "boxes": boxes,
            "empty_images": empty,
            "failed_images": failures,
            "classes": {"nc": len(class_map), "names": class_map.names, "counts": store.class_counts()},
            "has_confidence": False,
            "rate_limit_per_minute": params.requests_per_minute,
            "elapsed_s": elapsed,
            "previews": previews,
            "warnings": warnings,
        }
        labels_art = ctx.save_artifact(
            labels_dir, kind="label_set",
            meta={"format": "yolo", "classes": len(class_map), "images": total, "boxes": boxes},
        )
        preview_art = ctx.save_artifact(preview_dir, kind="image_dir", meta={"previews": previews})
        summary["artifacts"] = {"labels": labels_art.path, "preview": preview_art.path}
        report_art = ctx.save_json("summary.json", summary, kind="file")
        summary["artifacts"]["report"] = report_art.path
        report_art = ctx.save_json("summary.json", summary, kind="file")
        message = (
            f"已标注 {total} 张，共 {boxes} 框，{empty} 张空图，{failures} 张失败"
            f"（{params.model}，{elapsed}s）"
        )
        return SkillResult(
            outputs={
                "labels": labels_art,
                "preview": preview_art,
                "summary": summary,
                "report": report_art,
            },
            metrics={
                "images": float(total),
                "boxes": float(boxes),
                "empty_images": float(empty),
                "failed_images": float(failures),
                "classes": float(len(class_map)),
                "elapsed_s": float(elapsed),
                "previews": float(previews),
            },
            message=message,
            warnings=warnings,
        )

    def _predict(self, session: requests.Session, limiter: _RateLimiter,
                 params: AutoLabelUltralyticsParams, path: Path, names: Sequence[str]) -> dict[str, Any]:
        last_error: Exception | None = None
        upload = _prepare_upload(path, params.max_upload_bytes, params.upload_max_side)
        for attempt in range(int(params.retries) + 1):
            limiter.wait()
            data: list[tuple[str, str]] = [
                ("model", params.model),
                ("normalize", "true" if params.normalize else "false"),
            ]
            data.extend(("classes", name) for name in names)
            try:
                payload, filename, mime = upload
                response = session.post(
                    params.endpoint,
                    data=data,
                    files={"file": (filename, payload, mime)},
                    timeout=params.timeout_s,
                )
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(min(8.0, 1.5 * (attempt + 1)))
                continue
            if response.status_code in (401, 403):
                raise InvalidInputError("Ultralytics API Key 无效或无权限（401/403），请检查 config/local.yaml")
            if response.status_code == 413:
                # 服务端还有自己的体积限制：缩到更小再试，仍失败才报错
                smaller = _shrink(upload[0], params.upload_max_side // 2, path)
                if smaller is None:
                    raise InvalidInputError(
                        f"{path.name} 超过服务端体积上限（413），且无法继续压缩；"
                        "可以调低 upload_max_side 或在上游先把图片转成 JPEG。"
                    )
                upload = smaller
                last_error = RuntimeError("413 payload too large")
                continue
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                wait = float(retry_after) if str(retry_after or "").strip().isdigit() else 5.0 * (attempt + 1)
                last_error = RuntimeError("429 rate limited")
                time.sleep(min(30.0, wait))
                continue
            if response.status_code >= 500:
                last_error = RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
                time.sleep(min(10.0, 1.5 * (attempt + 1)))
                continue
            if not response.ok:
                raise InvalidInputError(f"Ultralytics 返回 HTTP {response.status_code}: {response.text[:300]}")
            try:
                return response.json()
            except ValueError as exc:
                raise InvalidInputError(f"Ultralytics 返回非 JSON：{response.text[:200]}") from exc
        raise RuntimeError(f"重试 {params.retries} 次仍失败：{last_error}")


SKILLS = [UltralyticsVlmAutolabel]
