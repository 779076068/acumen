"""autolabel.vlm 单测：全部离线（mock provider / 注入 client），不联网、不读真实 API key。"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from visionagent.agent.llm import LLMResponse
from visionagent.kernel.context import SkillContext
from visionagent.kernel.contracts import LLMProviderConfig, PlatformConfig
from visionagent.kernel.errors import ExternalServiceError, InvalidInputError
from visionagent.kernel.log import EventLogger
from visionagent.kernel.registry import SkillRegistry
from visionagent.kernel.runner import run_skill_direct
from visionagent.shared.labels import ClassMap
from visionagent.skills.autolabel_vlm.parser import parse_response
from visionagent.skills.autolabel_vlm.prompts import build_prompt
from visionagent.skills.autolabel_vlm.skill import VLMAutolabel

PACKAGE = "visionagent.skills.autolabel_vlm"


# --------------------------------------------------------------------------- #
# 夹具 / 工具
# --------------------------------------------------------------------------- #
@pytest.fixture()
def vlm_registry() -> SkillRegistry:
    """只加载本包，避免与并行开发中的其它 skill 互相影响。"""
    return SkillRegistry(packages=[PACKAGE])


def _mock_provider(**extra: Any) -> LLMProviderConfig:
    return LLMProviderConfig(
        name="default", kind="mock", model="mock-vlm", vision_model="mock-vlm",
        extra=dict(extra),
    )


def _config(
    tmp_path: Path,
    providers: dict[str, LLMProviderConfig] | None = None,
    default_provider: str = "default",
) -> PlatformConfig:
    cfg = PlatformConfig(
        home=tmp_path,
        default_provider=default_provider,
        providers=providers or {"default": _mock_provider()},
    )
    cfg.resolve_paths()
    cfg.ensure_dirs()
    return cfg


def _make_ctx(tmp_path: Path, config: PlatformConfig, step_id: str = "vlm") -> SkillContext:
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = EventLogger(run_dir=run_dir, run_id="run-test", echo=False)
    return SkillContext(
        run_id="run-test",
        run_dir=run_dir,
        config=config,
        logger=logger,
        step_id=step_id,
        cancel_event=threading.Event(),
    )


def _make_images(root: Path, n: int = 5, size: tuple[int, int] = (320, 240)) -> list[Path]:
    """现画 n 张 PNG（不提交二进制 fixture）。"""
    root.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i in range(n):
        img = Image.new("RGB", size, (20 + i * 5, 40, 60))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40 + i, 40, 120 + i, 120], outline=(255, 220, 0), width=3)
        path = root / f"img_{i:02d}.png"
        img.save(path)
        paths.append(path)
    return paths


def _label_txts(labels_dir: Path) -> list[str]:
    return sorted(p.name for p in labels_dir.glob("*.txt") if p.name != "classes.txt")


class _FlakyClient:
    """前 ok_calls 次返回合法 JSON，之后抛解析错误，用于"部分失败"场景。"""

    def __init__(self, ok_calls: int = 2):
        self.cfg = LLMProviderConfig(name="mock", kind="mock", model="mock", vision_model="mock")
        self.ok_calls = ok_calls
        self.calls = 0
        self._lock = threading.Lock()

    def chat_json(self, prompt: str, **kwargs: Any) -> tuple[Any, LLMResponse]:
        with self._lock:
            self.calls += 1
            call_no = self.calls
        if call_no <= self.ok_calls:
            payload = {
                "objects": [
                    {"label": "cat", "bbox": [0.5, 0.5, 0.24, 0.24], "confidence": 0.9}
                ]
            }
            return payload, LLMResponse(text=json.dumps(payload, ensure_ascii=False), model="mock")
        raise InvalidInputError("无法从模型输出解析 JSON（前 200 字符）：'not json'")


# --------------------------------------------------------------------------- #
# prompt / manifest
# --------------------------------------------------------------------------- #
def test_manifest_contract():
    manifest = VLMAutolabel.manifest()
    assert manifest.id == "autolabel.vlm"
    assert manifest.category == "autolabel"
    assert manifest.inputs["images"].required is True
    assert manifest.inputs["images"].type == "image_set"
    assert {"labels", "preview", "summary", "failures", "labels_json"} <= set(manifest.outputs)
    props = manifest.params_schema["properties"]
    for key in (
        "provider_name", "model", "classes", "prompt_language", "prompt_template",
        "conf_threshold", "max_images", "concurrency", "max_retries", "save_preview",
        "preview_limit", "preview_max_side", "image_max_side", "dedupe_iou",
        "min_box_area", "allow_new_classes", "allow_mock_fallback", "cache",
        "extra_instructions",
    ):
        assert key in props, key
    assert not manifest.params_schema.get("required")  # 全部有默认值


def test_prompt_contains_contract_and_extra_instructions():
    prompt = build_prompt(["cat", "dog"], language="zh", image_note="文件：a.jpg")
    assert "0: cat" in prompt and "1: dog" in prompt
    assert "cx" in prompt and "归一化" in prompt
    assert '{"objects": []}' in prompt
    assert "a.jpg" in prompt

    custom = build_prompt(
        ["cat"], language="zh", template="只按类别 {classes} 标注。",
        extra_instructions="只标注画面中央区域",
    )
    assert "0: cat" in custom
    assert "只标注画面中央区域" in custom

    english = build_prompt(["cat"], language="en", image_note="File: a.jpg")
    assert "normalized center" in english


# --------------------------------------------------------------------------- #
# parser 单测
# --------------------------------------------------------------------------- #
def test_parser_accepts_three_container_shapes():
    class_map = ClassMap(["cat", "dog"])
    box = {"label": "cat", "bbox": [0.5, 0.5, 0.2, 0.2], "confidence": 0.9}
    for payload in ({"objects": [box]}, {"detections": [box]}, [box]):
        outcome = parse_response(payload, class_map.copy(), image_size=(640, 480))
        assert len(outcome.detections) == 1
        det = outcome.detections[0]
        assert det.class_id == 0 and det.class_name == "cat"
        assert det.xywh == pytest.approx((0.5, 0.5, 0.2, 0.2))


def test_parser_pixel_xyxy_and_normalized_xyxy():
    class_map = ClassMap(["cat", "dog"])
    # 像素 [x1,y1,x2,y2]：100,120 → 300,400，图 640×480
    outcome = parse_response(
        {"objects": [{"label": "dog", "bbox": [100, 120, 300, 400], "confidence": 0.8}]},
        class_map, image_size=(640, 480),
    )
    det = outcome.detections[0]
    assert det.class_id == 1
    assert det.xywh == pytest.approx((0.3125, 0.541667, 0.3125, 0.583333), abs=1e-5)

    # 归一化 [x1,y1,x2,y2]（xywh 解释会越界，启发式应判为 xyxy）
    outcome = parse_response(
        {"objects": [{"label": "cat", "bbox": [0.1, 0.2, 0.5, 0.6], "confidence": 0.9}]},
        class_map, image_size=(640, 480),
    )
    assert outcome.detections[0].xywh == pytest.approx((0.3, 0.4, 0.4, 0.4), abs=1e-6)


def test_parser_label_by_chinese_name_and_id():
    class_map = ClassMap(["猫", "狗"])
    outcome = parse_response(
        {
            "objects": [
                {"label": "狗", "bbox": [0.5, 0.5, 0.2, 0.2], "confidence": 0.9},
                {"label": 0, "bbox": [0.3, 0.3, 0.1, 0.1], "confidence": 0.9},
            ]
        },
        class_map, image_size=(640, 480),
    )
    assert {d.class_id for d in outcome.detections} == {0, 1}
    assert {d.class_name for d in outcome.detections} == {"猫", "狗"}


def test_parser_drops_bad_boxes_with_stats():
    class_map = ClassMap(["cat"])
    payload = {
        "objects": [
            {"label": "cat", "bbox": [0.5, 0.5, 0.0, 0.0], "confidence": 0.9},        # 零面积
            {"label": "cat", "bbox": [0.5, 0.5, 0.2, 0.2], "confidence": 0.1},        # 低置信度
            {"label": "cat", "bbox": "bad", "confidence": 0.9},                       # 非法
            {"label": "cat", "bbox": [0.5, 0.5, 0.0001, 0.0001], "confidence": 0.9},  # 过小
            {"label": "cat", "bbox": [1200, 500, 100, 100], "confidence": 0.9},       # 完全出界
            {"bbox": [0.5, 0.5, 0.2, 0.2], "confidence": 0.9},                        # 缺 label
        ]
    }
    outcome = parse_response(payload, class_map, image_size=(1000, 1000), conf_threshold=0.4)
    assert outcome.detections == []
    stats = outcome.stats
    assert stats.raw == 6
    assert stats.dropped_zero_area == 1
    assert stats.dropped_low_conf == 1
    assert stats.dropped_invalid == 2
    assert stats.dropped_small == 1
    assert stats.dropped_out_of_bounds == 1


def test_parser_dedupes_same_class_overlap():
    class_map = ClassMap(["cat", "dog"])
    payload = {
        "objects": [
            {"label": "cat", "bbox": [0.5, 0.5, 0.2, 0.2], "confidence": 0.9},
            {"label": "cat", "bbox": [0.505, 0.505, 0.2, 0.2], "confidence": 0.8},
            {"label": "dog", "bbox": [0.5, 0.5, 0.2, 0.2], "confidence": 0.7},
        ]
    }
    outcome = parse_response(payload, class_map, image_size=(640, 480), dedupe_iou=0.85)
    assert len(outcome.detections) == 2
    assert outcome.stats.dropped_duplicate == 1
    cats = [d for d in outcome.detections if d.class_id == 0]
    assert len(cats) == 1 and cats[0].score == pytest.approx(0.9)


def test_parser_unknown_class_drop_or_add():
    payload = {
        "objects": [{"label": "truck", "bbox": [0.5, 0.5, 0.2, 0.2], "confidence": 0.9}]
    }
    class_map = ClassMap(["cat", "dog"])
    dropped = parse_response(payload, class_map, image_size=(640, 480))
    assert dropped.detections == []
    assert dropped.stats.dropped_unknown_class == 1

    added = parse_response(payload, class_map, image_size=(640, 480), allow_new_classes=True)
    assert [d.class_name for d in added.detections] == ["truck"]
    assert added.detections[0].class_id == 2
    assert added.stats.added_classes == ["truck"]
    assert class_map.names == ["cat", "dog", "truck"]


# --------------------------------------------------------------------------- #
# 端到端（mock provider）
# --------------------------------------------------------------------------- #
def test_vlm_autolabel_end_to_end(tmp_path, vlm_registry):
    _make_images(tmp_path / "images", 5)
    cfg = _config(tmp_path)

    result = run_skill_direct(
        "autolabel.vlm",
        inputs={"images": str(tmp_path / "images"), "classes": ["cat", "dog"]},
        params={"concurrency": 2, "max_retries": 0},
        workdir=tmp_path,
        config=cfg,
        registry=vlm_registry,
    )

    labels_dir = result.outputs["labels"].abs_path()
    assert _label_txts(labels_dir) == [f"img_{i:02d}.txt" for i in range(5)]
    assert (labels_dir / "classes.txt").read_text(encoding="utf-8").split() == ["cat", "dog"]
    assert (labels_dir / "data.yaml").exists()

    summary = result.outputs["summary"]
    assert summary["images_ok"] == 5
    assert summary["images_failed"] == 0
    assert summary["boxes"] > 0
    assert summary["mock"] is True
    assert summary["provider"] == "default"
    assert summary["model"] == "mock-vlm"
    assert result.outputs["failures"] == []

    preview_dir = result.outputs["preview"].abs_path()
    assert len(list(preview_dir.glob("*.jpg"))) == 5

    raw_path = result.outputs["labels_json"].abs_path()
    assert raw_path.name == "raw_results.json" and raw_path.exists()
    records = json.loads(raw_path.read_text(encoding="utf-8"))
    assert len(records) == 5
    assert all(record["objects"] for record in records)
    assert all(record["error"] is None for record in records)
    # 原始响应截断上限 4000 字
    assert all(len(record["raw_response_text"]) <= 4000 for record in records)

    assert result.metrics["llm_calls"] == 5
    assert result.metrics["cache_hits"] == 0
    assert result.metrics["boxes"] == float(summary["boxes"])
    # summary.json 也落盘了
    assert (labels_dir.parent / "summary.json").exists()


def test_images_input_accepts_records_list(tmp_path):
    """image_set：直接吃 dataset.scan 风格的 [{"path": ...}] 记录列表。"""
    images = _make_images(tmp_path / "images", 3)
    cfg = _config(tmp_path)
    ctx = _make_ctx(tmp_path, cfg)
    skill = VLMAutolabel()
    params = skill.validate_params({"concurrency": 2, "max_retries": 0})

    records = [{"path": str(path), "sha256": "fake", "width": 320, "height": 240} for path in images]
    result = skill.run(ctx, {"images": records, "classes": ["cat"]}, params)

    assert result.outputs["summary"]["images_ok"] == 3
    assert result.metrics["boxes"] == 3
    labels_dir = result.outputs["labels"].abs_path()
    assert _label_txts(labels_dir) == ["img_00.txt", "img_01.txt", "img_02.txt"]
    assert result.outputs["summary"]["images_total"] == 3


def test_partial_failures_do_not_abort(tmp_path):
    _make_images(tmp_path / "images", 4)
    cfg = _config(tmp_path)
    ctx = _make_ctx(tmp_path, cfg)
    skill = VLMAutolabel(client_factory=lambda _ctx, _cfg: _FlakyClient(ok_calls=2))
    params = skill.validate_params({"concurrency": 1, "max_retries": 0, "save_preview": False})

    result = skill.run(ctx, {"images": str(tmp_path / "images"), "classes": ["cat"]}, params)

    assert result.outputs["summary"]["images_ok"] == 2
    assert result.outputs["summary"]["images_failed"] == 2
    assert len(result.outputs["failures"]) == 2
    assert all(item["error"] for item in result.outputs["failures"])
    assert result.warnings and any("img_" in warning for warning in result.warnings)
    assert len(_label_txts(result.outputs["labels"].abs_path())) == 2


def test_all_bad_json_raises_external_service_error(tmp_path, vlm_registry):
    _make_images(tmp_path / "images", 2)
    cfg = _config(tmp_path, providers={"default": _mock_provider(mock_text="not json")})

    with pytest.raises(ExternalServiceError):
        run_skill_direct(
            "autolabel.vlm",
            inputs={"images": str(tmp_path / "images"), "classes": ["cat"]},
            params={"concurrency": 2, "max_retries": 0},
            workdir=tmp_path,
            config=cfg,
            registry=vlm_registry,
        )


def test_unknown_label_mode_drop_or_add(tmp_path, vlm_registry):
    _make_images(tmp_path / "images", 2)
    provider = _mock_provider(
        mock_objects=[{"label": "truck", "bbox": [0.5, 0.5, 0.2, 0.2], "confidence": 0.9}]
    )
    cfg = _config(tmp_path, providers={"default": provider})
    inputs = {"images": str(tmp_path / "images"), "classes": ["cat"]}

    dropped = run_skill_direct(
        "autolabel.vlm", inputs=inputs,
        params={"concurrency": 1, "max_retries": 0},
        workdir=tmp_path / "drop", config=cfg, registry=vlm_registry,
    )
    assert dropped.outputs["summary"]["boxes"] == 0
    assert dropped.outputs["summary"]["dropped"]["dropped_unknown_class"] == 2

    added = run_skill_direct(
        "autolabel.vlm", inputs=inputs,
        params={"concurrency": 1, "max_retries": 0, "allow_new_classes": True},
        workdir=tmp_path / "add", config=cfg, registry=vlm_registry,
    )
    summary = added.outputs["summary"]
    assert summary["boxes"] == 2
    assert summary["added_classes"] == ["truck"]
    assert "truck" in summary["classes"]


# --------------------------------------------------------------------------- #
# 缓存
# --------------------------------------------------------------------------- #
def test_cache_hits_skip_llm_calls(tmp_path):
    _make_images(tmp_path / "images", 3)
    cfg = _config(tmp_path)
    ctx = _make_ctx(tmp_path, cfg)
    skill = VLMAutolabel()
    params = skill.validate_params({"concurrency": 2, "max_retries": 0})
    inputs = {"images": str(tmp_path / "images"), "classes": ["cat"]}

    first = skill.run(ctx, inputs, params)
    assert first.metrics["llm_calls"] == 3
    assert first.metrics["cache_hits"] == 0

    second = skill.run(ctx, inputs, params)
    assert second.metrics["llm_calls"] == 0
    assert second.metrics["cache_hits"] == 3
    assert second.outputs["summary"]["boxes"] == first.outputs["summary"]["boxes"]
    assert len(list(ctx.out_dir("cache").glob("*.json"))) == 3


def test_corrupt_cache_is_ignored_and_requested_again(tmp_path):
    _make_images(tmp_path / "images", 2)
    cfg = _config(tmp_path)
    ctx = _make_ctx(tmp_path, cfg)
    skill = VLMAutolabel()
    params = skill.validate_params({"concurrency": 1, "max_retries": 0})
    inputs = {"images": str(tmp_path / "images"), "classes": ["cat"]}

    skill.run(ctx, inputs, params)
    cache_files = list(ctx.out_dir("cache").glob("*.json"))
    assert len(cache_files) == 2
    for path in cache_files:
        path.write_text("{ 这不是合法 JSON", encoding="utf-8")

    second = skill.run(ctx, inputs, params)
    assert second.metrics["cache_hits"] == 0
    assert second.metrics["llm_calls"] == 2


# --------------------------------------------------------------------------- #
# provider 解析 / 降级
# --------------------------------------------------------------------------- #
def test_missing_key_without_fallback_raises_invalid_input(tmp_path, monkeypatch):
    monkeypatch.delenv("VA_TEST_NO_SUCH_KEY", raising=False)
    _make_images(tmp_path / "images", 1)
    cfg = _config(
        tmp_path,
        providers={
            "real": LLMProviderConfig(
                name="real", kind="openai", api_key_env="VA_TEST_NO_SUCH_KEY"
            )
        },
    )
    ctx = _make_ctx(tmp_path, cfg)
    skill = VLMAutolabel()
    params = skill.validate_params({"provider_name": "real", "max_retries": 0})

    with pytest.raises(InvalidInputError) as excinfo:
        skill.run(ctx, {"images": str(tmp_path / "images"), "classes": ["cat"]}, params)
    assert "VA_TEST_NO_SUCH_KEY" in str(excinfo.value)


def test_mock_fallback_marks_summary(tmp_path, monkeypatch):
    monkeypatch.delenv("VA_TEST_NO_SUCH_KEY", raising=False)
    _make_images(tmp_path / "images", 1)
    cfg = _config(
        tmp_path,
        providers={
            "real": LLMProviderConfig(
                name="real", kind="openai", api_key_env="VA_TEST_NO_SUCH_KEY"
            )
        },
    )
    ctx = _make_ctx(tmp_path, cfg)
    skill = VLMAutolabel()
    params = skill.validate_params(
        {"provider_name": "real", "allow_mock_fallback": True, "max_retries": 0}
    )

    result = skill.run(ctx, {"images": str(tmp_path / "images"), "classes": ["cat"]}, params)
    summary = result.outputs["summary"]
    assert summary["mock"] is True
    assert summary["boxes"] == 1
    assert result.metrics["boxes"] == 1.0
