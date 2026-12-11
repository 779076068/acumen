"""Skill 基类：能力原子的统一契约。

子类只需声明 id/name/Inputs/Outputs/Params 并实现 run()。
"""

from __future__ import annotations

import importlib.util
from typing import Any, ClassVar

from pydantic import BaseModel, ValidationError

from .contracts import CATEGORIES, PortSpec, SkillManifest, SkillResult
from .errors import InvalidInputError


class EmptyParams(BaseModel):
    pass


class Skill:
    """所有能力的基类。实例应无状态（跨调用可复用）。"""

    id: ClassVar[str] = ""
    name: ClassVar[str] = ""
    version: ClassVar[str] = "0.1.0"
    category: ClassVar[str] = "misc"
    summary: ClassVar[str] = ""
    description: ClassVar[str] = ""
    Inputs: ClassVar[dict[str, PortSpec]] = {}
    Outputs: ClassVar[dict[str, PortSpec]] = {}
    Params: ClassVar[type[BaseModel] | None] = None
    Tags: ClassVar[list[str]] = []
    Needs: ClassVar[list[str]] = []
    GPU: ClassVar[bool] = False
    Deterministic: ClassVar[bool] = True
    TimeoutS: ClassVar[int | None] = None
    UI: ClassVar[dict[str, Any]] = {}
    Extra: ClassVar[dict[str, Any]] = {}

    _manifest_cache: ClassVar[SkillManifest | None] = None

    # -- 清单 -------------------------------------------------------------
    @classmethod
    def params_model(cls) -> type[BaseModel]:
        return cls.Params or EmptyParams

    @classmethod
    def manifest(cls) -> SkillManifest:
        if cls._manifest_cache is not None:
            return cls._manifest_cache
        if not cls.id:
            raise ValueError(f"{cls.__name__} 未声明 id")
        if cls.category not in CATEGORIES:
            raise ValueError(f"{cls.__name__} category 非法：{cls.category}")
        model = cls.params_model()
        schema = model.model_json_schema()
        # 仅保留 UI/Agent 需要的部分，去掉 title 噪音
        schema.pop("title", None)
        defaults = {k: v.default for k, v in model.model_fields.items() if v.default is not None}
        doc = (cls.__doc__ or "").strip()
        summary = cls.summary or (doc.splitlines()[0] if doc else "")
        cls._manifest_cache = SkillManifest(
            id=cls.id,
            name=cls.name or cls.id,
            version=cls.version,
            category=cls.category,
            summary=summary,
            description=cls.description or doc,
            inputs=dict(cls.Inputs),
            outputs=dict(cls.Outputs),
            params_schema=schema,
            defaults=defaults,
            tags=list(cls.Tags),
            needs=list(cls.Needs),
            gpu=cls.GPU,
            deterministic=cls.Deterministic,
            timeout_s=cls.TimeoutS,
            ui=dict(cls.UI),
        )
        return cls._manifest_cache

    # -- 参数 -------------------------------------------------------------
    @classmethod
    def validate_params(cls, params: dict[str, Any] | None) -> BaseModel:
        data = dict(params or {})
        model = cls.params_model()
        known = set(model.model_fields)
        unknown = set(data) - known
        if unknown:
            raise InvalidInputError(
                f"{cls.id} 未知参数：{', '.join(sorted(unknown))}（可用：{', '.join(sorted(known)) or '无'}）"
            )
        try:
            return model(**data)
        except ValidationError as exc:
            details = "；".join(
                f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            raise InvalidInputError(f"{cls.id} 参数校验失败：{details}") from exc

    # -- 依赖 -------------------------------------------------------------
    @classmethod
    def missing_dependencies(cls) -> list[str]:
        missing = []
        for mod in cls.Needs:
            try:
                if importlib.util.find_spec(mod) is None:
                    missing.append(mod)
            except (ImportError, ValueError):
                missing.append(mod)
        return missing

    @classmethod
    def available(cls) -> bool:
        return not cls.missing_dependencies()

    # -- 执行 -------------------------------------------------------------
    def run(self, ctx, inputs: dict[str, Any], params: BaseModel) -> SkillResult:  # pragma: no cover
        raise NotImplementedError(f"{type(self).__name__}.run() 未实现")

    # -- 展示 -------------------------------------------------------------
    def __repr__(self) -> str:  # pragma: no cover
        return f"<{type(self).__name__} {self.id}>"
