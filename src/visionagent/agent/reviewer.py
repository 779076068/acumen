"""标注结果审阅：规则引擎（离线必跑）+ 可选 VLM 抽样复核。

规则先给出**确定性结论**（低置信度、极小框、类别失衡、空图、重复框、越界……），
VLM 只在 `sample_vlm>0` 且配置了可用模型时做补充抽样，失败只记 warning，
不影响规则结论——保证"离线可用、在线增强"。

issue code 约定：
    error   : empty_image（全空标签集/全部图片无框）
    warning : low_confidence | tiny_box | huge_box | duplicate | out_of_bounds |
              class_imbalance | missing_class | empty_image（空图比例过高）|
              image_mismatch | vlm_miss | vlm_wrong | vlm_error
    info    : vlm_skip | image_dir_missing

`LabelStore` 采用鸭子类型（只要求 `.images` / `.class_map`），不硬绑 shared 模块，
方便其他子模块并行演进。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..kernel.errors import InvalidInputError
from ..shared.geometry import area, iou
from ..shared.images import list_images
from . import prompts
from .llm import build_client, extract_json

_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}


@dataclass
class ReviewIssue:
    """一条审阅问题。code 与 severity 都是机器可判定的枚举，message 给人看。"""

    severity: Literal["error", "warning", "info"]
    code: str
    image: str | None = None
    message: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "image": self.image,
            "message": self.message,
            "evidence": self.evidence,
        }


@dataclass
class ReviewResult:
    """一次审阅的完整输出（可序列化，供 UI/Agent 消费）。"""

    sample_count: int = 0
    issues: list[ReviewIssue] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    suggestions: list[str] = field(default_factory=list)
    by_severity: dict[str, int] = field(default_factory=dict)
    provider_used: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "issues": [issue.to_dict() for issue in self.issues],
            "summary": self.summary,
            "suggestions": self.suggestions,
            "by_severity": self.by_severity,
            "provider_used": self.provider_used,
        }


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _items(store: Any) -> list[tuple[str, Any]]:
    images = getattr(store, "images", None) or {}
    return [(name, images[name]) for name in sorted(images)]


def _detections(item: Any) -> list[Any]:
    return list(getattr(item, "detections", None) or [])


def _class_map(store: Any) -> Any:
    return getattr(store, "class_map", None)


def _class_names(store: Any) -> list[str]:
    cm = _class_map(store)
    names = getattr(cm, "names", None)
    return list(names) if names is not None else []


def _class_name(store: Any, class_id: int) -> str:
    cm = _class_map(store)
    if cm is not None and hasattr(cm, "name_of"):
        try:
            return str(cm.name_of(class_id))
        except Exception:  # pragma: no cover - 标签实现异常时退化
            pass
    return f"class_{class_id}"


def _count_classes(store: Any, items: list[tuple[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for _name, item in items:
        for det in _detections(item):
            label = _class_name(store, int(getattr(det, "class_id", 0)))
            counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _provider_label(client: Any) -> str:
    if client is None:
        return ""
    cfg = getattr(client, "cfg", None)
    return str(getattr(cfg, "name", "") or getattr(cfg, "kind", "") or type(client).__name__)


def _build(pcfg: Any, config: Any = None) -> Any:
    try:
        if config is not None:
            return build_client(pcfg, config.resolve_api_key(pcfg))
        from ..kernel.config import load_config

        cfg = load_config()
        return build_client(pcfg, cfg.resolve_api_key(pcfg))
    except Exception:  # 无密钥/缺依赖 → 不启用 VLM
        return None


def _resolve_client(client: Any, provider: Any, config: Any = None) -> Any:
    """provider 可传 client 实例、LLMProviderConfig 或配置名，统一解析成可调用客户端。"""
    if client is not None:
        return client
    if provider is None:
        return None
    if hasattr(provider, "chat"):
        return provider
    if isinstance(provider, str):
        try:
            from ..kernel.config import load_config

            cfg = config or load_config()
            return _build(cfg.provider(provider), cfg)
        except Exception:
            return None
    if hasattr(provider, "kind") and hasattr(provider, "name"):
        return _build(provider, config)
    return None


def _accepts(fn: Any, name: str) -> bool:
    import inspect

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _ask_vlm(client: Any, prompt: str, image_path: Path) -> str:
    fn = getattr(client, "chat", None)
    if fn is None:
        raise InvalidInputError("client 不支持 chat()")
    kwargs: dict[str, Any] = {}
    if _accepts(fn, "system"):
        kwargs["system"] = prompts.REVIEW_VLM_SYSTEM
    if _accepts(fn, "images"):
        kwargs["images"] = [str(image_path)]
    resp = fn(prompt, **kwargs)
    if isinstance(resp, str):
        return resp
    return str(getattr(resp, "text", "") or "")


# --------------------------------------------------------------------------- #
# 规则检查
# --------------------------------------------------------------------------- #
def _check_low_confidence(
    store: Any, items: list[tuple[str, Any]], conf_low: float
) -> tuple[list[ReviewIssue], dict[str, Any]]:
    scored = 0
    low = 0
    per_image: dict[str, int] = {}
    for name, item in items:
        for det in _detections(item):
            score = getattr(det, "score", None)
            if score is None:
                continue
            scored += 1
            if float(score) < conf_low:
                low += 1
                per_image[name] = per_image.get(name, 0) + 1
    ratio = (low / scored) if scored else 0.0
    stats = {"scored_boxes": scored, "low_confidence_boxes": low,
             "low_confidence_ratio": round(ratio, 4), "conf_low": conf_low}
    issues: list[ReviewIssue] = []
    if scored and ratio > 0.2:
        worst = sorted(per_image.items(), key=lambda kv: -kv[1])[:5]
        evidence = {
            **stats,
            "images": [{"image": n, "low_confidence": c} for n, c in worst],
        }
        issues.append(
            ReviewIssue(
                "warning",
                "low_confidence",
                None,
                f"{low}/{scored} 个框置信度低于 {conf_low}（{ratio:.0%}），模型对该数据把握不足",
                evidence,
            )
        )
    return issues, stats


def _check_box_geometry(
    store: Any,
    items: list[tuple[str, Any]],
    tiny_area: float,
) -> tuple[list[ReviewIssue], dict[str, Any], list[dict[str, Any]]]:
    tiny: list[dict[str, Any]] = []
    huge: list[dict[str, Any]] = []
    out_of_bounds: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    for name, item in items:
        dets = _detections(item)
        for idx, det in enumerate(dets):
            xywh = tuple(float(v) for v in getattr(det, "xywh", (0, 0, 0, 0)))
            x, y, w, h = xywh
            box_area = area(xywh)
            if w <= 0 or h <= 0:
                out_of_bounds.append({"image": name, "box": idx, "xywh": list(xywh),
                                      "reason": "宽或高 <= 0"})
            else:
                x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
                eps = 0.005
                if x1 < -eps or y1 < -eps or x2 > 1 + eps or y2 > 1 + eps:
                    out_of_bounds.append({"image": name, "box": idx, "xywh": list(xywh),
                                          "reason": "超出图像边界"})
            if box_area < tiny_area:
                tiny.append({"image": name, "box": idx, "area": round(box_area, 6)})
            if (w >= 0.98 and h >= 0.98) or box_area >= 0.95:
                huge.append({"image": name, "box": idx, "area": round(box_area, 4)})
        # 同图重复框（限制复杂度）
        limit = min(len(dets), 200)
        for i in range(limit):
            for j in range(i + 1, limit):
                a = tuple(float(v) for v in getattr(dets[i], "xywh", (0, 0, 0, 0)))
                b = tuple(float(v) for v in getattr(dets[j], "xywh", (0, 0, 0, 0)))
                if iou(a, b) > 0.95:
                    duplicates.append({"image": name, "boxes": [i, j],
                                       "iou": round(iou(a, b), 4)})

    issues: list[ReviewIssue] = []
    if tiny:
        issues.append(ReviewIssue(
            "warning", "tiny_box", None,
            f"{len(tiny)} 个框面积小于 {tiny_area}（相对面积），大概率是噪声或误检",
            {"count": len(tiny), "threshold": tiny_area, "examples": tiny[:5]},
        ))
    if huge:
        issues.append(ReviewIssue(
            "warning", "huge_box", None,
            f"{len(huge)} 个框几乎覆盖整图，检查是否把背景/整幅图当成了目标",
            {"count": len(huge), "examples": huge[:5]},
        ))
    if duplicates:
        issues.append(ReviewIssue(
            "warning", "duplicate", None,
            f"{len(duplicates)} 组框几乎重合（IoU>0.95），存在重复标注",
            {"count": len(duplicates), "threshold": 0.95, "examples": duplicates[:5]},
        ))
    if out_of_bounds:
        issues.append(ReviewIssue(
            "warning", "out_of_bounds", None,
            f"{len(out_of_bounds)} 个框越界或宽高非法，导出训练集时会被裁掉",
            {"count": len(out_of_bounds), "examples": out_of_bounds[:5]},
        ))
    stats = {
        "tiny_boxes": len(tiny),
        "huge_boxes": len(huge),
        "duplicate_groups": len(duplicates),
        "out_of_bounds_boxes": len(out_of_bounds),
    }
    return issues, stats, out_of_bounds


def _check_classes(
    store: Any, counts: dict[str, int], total_boxes: int
) -> tuple[list[ReviewIssue], dict[str, Any]]:
    declared = _class_names(store)
    missing = [name for name in declared if counts.get(name, 0) == 0] if total_boxes else []
    imbalanced: list[dict[str, Any]] = []
    if total_boxes:
        for name, count in counts.items():
            ratio = count / total_boxes
            if 0 < ratio < 0.05:
                imbalanced.append({"class": name, "count": count, "ratio": round(ratio, 4)})
    issues: list[ReviewIssue] = []
    if imbalanced:
        detail = "、".join(f"{i['class']}({i['count']}框/{i['ratio']:.1%})" for i in imbalanced[:5])
        issues.append(ReviewIssue(
            "warning", "class_imbalance", None,
            f"{len(imbalanced)} 个类别占比低于 5%（{detail}），训练时容易被忽略",
            {"classes": imbalanced[:10], "threshold": 0.05, "total_boxes": total_boxes},
        ))
    if missing:
        issues.append(ReviewIssue(
            "warning", "missing_class", None,
            f"类别表中有 {len(missing)} 个类在标签里完全缺失：{', '.join(missing[:10])}",
            {"classes": missing, "declared": declared},
        ))
    return issues, {"missing_classes": missing, "imbalanced_classes": imbalanced}


def _check_images(
    store: Any,
    items: list[tuple[str, Any]],
    images_dir: Path | None,
    total_boxes: int,
) -> tuple[list[ReviewIssue], dict[str, Any]]:
    total_images = len(items)
    empty = [name for name, item in items if not _detections(item)]
    empty_ratio = (len(empty) / total_images) if total_images else 0.0
    issues: list[ReviewIssue] = []
    if total_images and total_boxes == 0:
        issues.append(ReviewIssue(
            "error", "empty_image", None,
            f"全部 {total_images} 张图片都没有任何标注框：标注很可能整体失败（路径/格式/模型问题）",
            {"images": total_images, "boxes": 0},
        ))
    elif total_images and empty_ratio > 0.3:
        issues.append(ReviewIssue(
            "warning", "empty_image", None,
            f"{len(empty)}/{total_images} 张图片为空（{empty_ratio:.0%}），检查是否漏标或负样本过多",
            {"count": len(empty), "ratio": round(empty_ratio, 4), "examples": empty[:10]},
        ))

    extra: dict[str, Any] = {"empty_images": len(empty), "empty_ratio": round(empty_ratio, 4)}
    if images_dir is not None:
        try:
            files = list_images(images_dir)
        except Exception as exc:  # 目录不存在/无权限 → 只提示，不算业务问题
            issues.append(ReviewIssue("info", "image_dir_missing", None,
                                      f"图片目录不可用，跳过图片/标签比对：{exc}", {}))
            return issues, extra
        image_stems = {p.stem for p in files}
        label_stems = {name for name, _ in items}
        without_label = sorted(image_stems - label_stems)
        without_image = sorted(label_stems - image_stems)
        extra.update({
            "images_on_disk": len(image_stems),
            "images_without_label": len(without_label),
            "labels_without_image": len(without_image),
        })
        if without_label or without_image:
            issues.append(ReviewIssue(
                "warning", "image_mismatch", None,
                f"图片与标签不匹配：{len(without_label)} 张图无标签、{len(without_image)} 个标签无对应图",
                {
                    "images_without_label": without_label[:10],
                    "labels_without_image": without_image[:10],
                },
            ))
    return issues, extra


def _vlm_sample(
    store: Any,
    items: list[tuple[str, Any]],
    client: Any,
    images_dir: Path | None,
    sample_vlm: int,
    classes: list[str],
) -> tuple[list[ReviewIssue], int]:
    issues: list[ReviewIssue] = []
    if sample_vlm <= 0 or not items:
        return issues, 0
    if client is None:
        issues.append(ReviewIssue("info", "vlm_skip", None,
                                  "未配置可用 LLM/VLM，跳过抽样复核（规则审阅结果不受影响）", {}))
        return issues, 0

    by_rel: dict[str, Path] = {}
    by_stem: dict[str, Path] = {}
    if images_dir is not None and images_dir.exists():
        try:
            for p in list_images(images_dir):
                rel = p.relative_to(images_dir).with_suffix("").as_posix()
                by_rel[rel] = p
                by_stem.setdefault(p.stem, p)
        except Exception:
            by_rel = {}
            by_stem = {}

    ordered = sorted(items, key=lambda pair: len(_detections(pair[1])), reverse=True)
    half = (len(ordered) + 1) // 2
    picks = ordered[:half] + ordered[half:][::-1]  # 框最多的一半 + 框最少的一半
    chosen: list[tuple[str, Any]] = []
    seen: set[str] = set()
    for name, item in picks:
        if name in seen:
            continue
        seen.add(name)
        chosen.append((name, item))
        if len(chosen) >= sample_vlm:
            break

    sampled = 0
    for name, item in chosen:
        path: Path | None = None
        file_name = getattr(item, "file_name", None)
        if name in by_rel:
            path = by_rel[name]
        elif name in by_stem:
            path = by_stem[name]
        elif images_dir is not None and file_name:
            candidate = Path(images_dir) / str(file_name)
            path = candidate if candidate.exists() else None
        if path is None:
            issues.append(ReviewIssue("info", "vlm_skip", name, "找不到对应图片文件，跳过 VLM 复核", {}))
            continue
        boxes = [
            {"label": _class_name(store, int(getattr(det, "class_id", 0))),
             "bbox": [round(float(v), 6) for v in getattr(det, "xywh", (0, 0, 0, 0))]}
            for det in _detections(item)
        ]
        sampled += 1
        try:
            text = _ask_vlm(client, prompts.review_vlm_prompt(classes, boxes, image_name=name), path)
            data = extract_json(text)
        except Exception as exc:  # VLM 失败不影响规则结论
            issues.append(ReviewIssue("warning", "vlm_error", name,
                                      f"VLM 复核失败：{type(exc).__name__}: {exc}", {}))
            continue
        if not isinstance(data, dict):
            issues.append(ReviewIssue("warning", "vlm_error", name, "VLM 返回格式不是 JSON 对象", {}))
            continue
        for entry in (data.get("missing") or [])[:10]:
            if isinstance(entry, dict):
                label = entry.get("label", "?")
                ev = {"item": entry}
            else:
                label = str(entry)
                ev = {"item": label}
            issues.append(ReviewIssue("warning", "vlm_miss", name, f"疑似漏标：{label}", ev))
        for entry in (data.get("wrong") or [])[:10]:
            if isinstance(entry, dict):
                label = entry.get("label", "?")
                reason = entry.get("reason", "未说明")
                ev = {"item": entry}
            else:
                label = str(entry)
                reason = "未说明"
                ev = {"item": label}
            issues.append(ReviewIssue("warning", "vlm_wrong", name, f"疑似错标：{label}（{reason}）", ev))
    return issues, sampled


def _suggestions(flags: dict[str, bool], stats: dict[str, Any]) -> list[str]:
    out: list[str] = []
    if flags.get("all_empty"):
        out.append("全部图片无标注：先确认 labels 目录是否指向本次运行的真实产物，再检查导出/推理是否报错被吞掉。")
    if flags.get("low_conf"):
        out.append(
            f"低置信度框占 {stats.get('low_confidence_ratio', 0):.0%}：提高模型精度或下调 conf 阈值后重跑，"
            "优先人工复核低置信度最多的前 5 张图。"
        )
    if flags.get("tiny"):
        out.append("存在极小框：用 min_area 过滤噪点，并检查是否把纹理/反光误检成了目标。")
    if flags.get("huge"):
        out.append("存在近全图框：检查标注规范，整图框通常应删除或改成区域类别。")
    if flags.get("duplicate"):
        out.append("存在重复框：导出前用 NMS（IoU 0.85~0.95）或去重工具清理，避免训练时同一目标被重复计权。")
    if flags.get("out_of_bounds"):
        out.append("存在越界框：先裁剪到图像范围（clip），再确认归一化坐标没有把像素坐标直接写入。")
    if flags.get("missing_class"):
        out.append(
            f"类别表中有 {len(stats.get('missing_classes') or [])} 个类完全没有标注："
            "确认任务类别表是否配置错误，或补充该类样本后重标。"
        )
    if flags.get("imbalance"):
        out.append("类别严重不平衡：对稀有类做重采样/过采样，或调整损失权重后再训练。")
    if flags.get("empty"):
        out.append("空图比例偏高：抽样确认这些图是真负样本还是漏标；漏标会显著拉低召回。")
    if flags.get("mismatch"):
        out.append("图片与标签文件名不匹配：统一命名（按 stem 对齐）后重新生成标签目录。")
    if flags.get("vlm"):
        out.append("VLM 抽样发现疑似漏标/错标：逐条复核 evidence 中的 bbox，确认后批量补标。")

    fallback = [
        "按 error → warning 顺序逐条处理问题，info 级可抽样确认。",
        "先跑 label.validate 与 viz.report 生成可视化报告，再人工复核异常图。",
        "把本次审阅的 issues.json 作为返修清单，修完后重跑 agent.review 对比问题数变化。",
    ]
    for item in fallback:
        if len(out) >= 3:
            break
        out.append(item)
    return out


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #
def review_labels(
    store: Any,
    *,
    images_dir: str | Path | None = None,
    provider: Any = None,
    client: Any = None,
    config: Any = None,
    sample_vlm: int = 0,
    conf_low: float = 0.35,
    tiny_area: float = 0.0005,
    max_issues: int = 200,
) -> ReviewResult:
    """审阅一个标签集：规则必跑，VLM 可选。

    参数：
        store：LabelStore（鸭子类型，需有 .images / .class_map）。
        provider：LLMProviderConfig 或已配置的 provider 名（与 client 二选一）。
        sample_vlm：抽多少张图交给 VLM 复核（0 表示关闭）。
        max_issues：问题条数上限（按 error→warning→info 截断）。
    """
    if store is None:
        raise InvalidInputError("review_labels 需要标签集（LabelStore），收到 None")
    if not (0.0 <= float(conf_low) <= 1.0):
        raise InvalidInputError(f"conf_low 必须在 0..1，收到 {conf_low}")
    if float(tiny_area) <= 0:
        raise InvalidInputError(f"tiny_area 必须 > 0，收到 {tiny_area}")

    items = _items(store)
    total_images = len(items)
    total_boxes = sum(len(_detections(item)) for _name, item in items)
    counts = _count_classes(store, items)
    classes = _class_names(store)
    img_dir = Path(images_dir) if images_dir else None

    issues: list[ReviewIssue] = []
    stats: dict[str, Any] = {
        "images": total_images,
        "boxes": total_boxes,
        "classes": len(classes),
        "class_counts": counts,
    }

    low_issues, low_stats = _check_low_confidence(store, items, float(conf_low))
    geom_issues, geom_stats, _oob = _check_box_geometry(store, items, float(tiny_area))
    class_issues, class_stats = _check_classes(store, counts, total_boxes)
    image_issues, image_stats = _check_images(store, items, img_dir, total_boxes)

    issues.extend(low_issues + geom_issues + class_issues + image_issues)
    stats.update(low_stats)
    stats.update(geom_stats)
    stats.update(class_stats)
    stats.update(image_stats)

    resolved_client = _resolve_client(client, provider, config=config) if sample_vlm > 0 else None
    vlm_issues, sampled = _vlm_sample(store, items, resolved_client, img_dir, int(sample_vlm), classes)
    provider_used = _provider_label(resolved_client) if sampled else ""
    issues.extend(vlm_issues)
    stats["sampled_for_vlm"] = sampled

    flags = {
        "all_empty": total_images > 0 and total_boxes == 0,
        "low_conf": bool(low_issues),
        "tiny": geom_stats["tiny_boxes"] > 0,
        "huge": geom_stats["huge_boxes"] > 0,
        "duplicate": geom_stats["duplicate_groups"] > 0,
        "out_of_bounds": geom_stats["out_of_bounds_boxes"] > 0,
        "missing_class": bool(class_stats["missing_classes"]),
        "imbalance": bool(class_stats["imbalanced_classes"]),
        "empty": total_boxes > 0 and image_stats.get("empty_ratio", 0) > 0.3,
        "mismatch": any(i.code == "image_mismatch" for i in issues),
        "vlm": any(i.code in ("vlm_miss", "vlm_wrong") for i in issues),
    }

    # 截断：保留最严重的问题
    truncated = len(issues) > max_issues
    if truncated:
        issues = sorted(issues, key=lambda i: _SEVERITY_ORDER.get(i.severity, 9))[: int(max_issues)]
    stats["truncated"] = truncated

    by_severity = {"error": 0, "warning": 0, "info": 0}
    for issue in issues:
        by_severity[issue.severity] = by_severity.get(issue.severity, 0) + 1
    stats["issues"] = len(issues)

    return ReviewResult(
        sample_count=sampled,
        issues=issues,
        summary=stats,
        suggestions=_suggestions(flags, stats),
        by_severity=by_severity,
        provider_used=provider_used,
    )
