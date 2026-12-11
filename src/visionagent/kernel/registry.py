"""Skill 注册表：自动发现、校验、目录导出（UI/Agent 共用）。"""

from __future__ import annotations

import importlib
import pkgutil
import traceback
from typing import Any, Iterator

from .contracts import SkillManifest
from .errors import ConfigError, InvalidInputError
from .skill import Skill

DEFAULT_PACKAGE = "visionagent.skills"


class SkillRegistry:
    def __init__(self, autoload: bool = True, packages: list[str] | None = None):
        self._skills: dict[str, Skill] = {}
        self._classes: dict[str, type[Skill]] = {}
        self.load_errors: list[dict[str, str]] = []
        self.packages = packages or [DEFAULT_PACKAGE]
        if autoload:
            self.discover()

    # -- 注册 -------------------------------------------------------------
    def register(self, skill_cls: type[Skill], *, replace: bool = False) -> None:
        if not (isinstance(skill_cls, type) and issubclass(skill_cls, Skill)):
            raise ConfigError(f"只能注册 Skill 子类，收到 {skill_cls!r}")
        manifest = skill_cls.manifest()  # 触发校验
        sid = manifest.id
        if sid in self._classes:
            if self._classes[sid] is skill_cls:
                return  # 同一类被包 __init__ 重复导出，忽略
            if not replace:
                raise ConfigError(
                    f"skill id 冲突：{sid}（{self._classes[sid].__name__} vs {skill_cls.__name__}）"
                )
        self._classes[sid] = skill_cls
        self._skills[sid] = skill_cls()

    def register_many(self, classes: list[type[Skill]]) -> None:
        for cls in classes:
            self.register(cls)

    def discover(self, packages: list[str] | None = None) -> None:
        import warnings

        for pkg_name in packages or self.packages:
            try:
                pkg = importlib.import_module(pkg_name)
            except Exception as exc:  # pragma: no cover
                self.load_errors.append({"package": pkg_name, "error": f"import 失败：{exc}"})
                continue
            for mod in pkgutil.walk_packages(pkg.__path__, prefix=pkg_name + "."):
                if mod.name.rsplit(".", 1)[-1].startswith("_"):
                    continue
                try:
                    # 第三方库的 DeprecationWarning 不应污染 CLI 输出
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        module = importlib.import_module(mod.name)
                except Exception as exc:
                    self.load_errors.append(
                        {"package": mod.name, "error": f"{type(exc).__name__}: {exc}",
                         "traceback": traceback.format_exc()[-2000:]}
                    )
                    continue
                for attr in ("SKILLS", "SKILL"):
                    obj = getattr(module, attr, None)
                    if obj is None:
                        continue
                    classes = obj if isinstance(obj, (list, tuple)) else [obj]
                    for cls in classes:
                        try:
                            self.register(cls)
                        except Exception as exc:
                            self.load_errors.append(
                                {"package": mod.name, "error": f"注册 {getattr(cls, 'id', cls)!r} 失败：{exc}"}
                            )

    # -- 查询 -------------------------------------------------------------
    def get(self, skill_id: str) -> Skill:
        try:
            return self._skills[skill_id]
        except KeyError:
            hint = ""
            if self._skills:
                near = [s for s in self._skills if skill_id.split(".")[0] == s.split(".")[0]]
                hint = f"；同命名空间下有：{', '.join(sorted(near))}" if near else ""
            raise InvalidInputError(f"未注册的 skill：{skill_id}{hint}")

    def get_class(self, skill_id: str) -> type[Skill]:
        return self._classes[skill_id]

    def all(self) -> list[Skill]:
        return [self._skills[k] for k in sorted(self._skills)]

    def ids(self) -> list[str]:
        return sorted(self._skills)

    def by_category(self) -> dict[str, list[Skill]]:
        out: dict[str, list[Skill]] = {}
        for s in self.all():
            out.setdefault(s.category, []).append(s)
        return out

    def manifests(self) -> list[SkillManifest]:
        return [s.manifest() for s in self.all()]

    def catalog(self) -> list[dict[str, Any]]:
        """给 UI / Agent 的扁平目录。"""
        out = []
        for s in self.all():
            m = s.manifest()
            out.append({
                "id": m.id,
                "name": m.name,
                "category": m.category,
                "summary": m.summary,
                "version": m.version,
                "inputs": {k: v.model_dump() for k, v in m.inputs.items()},
                "outputs": {k: v.model_dump() for k, v in m.outputs.items()},
                "params_schema": m.params_schema,
                "defaults": m.defaults,
                "tags": m.tags,
                "needs": m.needs,
                "available": s.available(),
                "gpu": m.gpu,
                "deterministic": m.deterministic,
            })
        return out

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [s.manifest().tool_schema() for s in self.all()]

    def describe(self, skill_id: str) -> str:
        m = self.get(skill_id).manifest()
        lines = [f"# {m.name}（{m.id} v{m.version}）", "", m.summary, ""]
        if m.description:
            lines += [m.description, ""]
        lines.append("输入：")
        for k, v in m.inputs.items():
            req = "必需" if v.required else "可选"
            lines.append(f"  - {k}（{v.type}, {req}）{v.description}")
        lines.append("输出：")
        for k, v in m.outputs.items():
            lines.append(f"  - {k}（{v.type}）{v.description}")
        if m.params_schema.get("properties"):
            lines.append("参数：")
            for k, v in m.params_schema["properties"].items():
                dflt = m.defaults.get(k, "—")
                lines.append(f"  - {k}: {v.get('type', '?')} = {dflt}  {v.get('description', '')}")
        return "\n".join(lines)

    # -- 校验 -------------------------------------------------------------
    def validate(self) -> list[str]:
        problems: list[str] = []
        for sid, cls in self._classes.items():
            try:
                m = cls.manifest()
            except Exception as exc:
                problems.append(f"{sid}: manifest 非法：{exc}")
                continue
            if not m.inputs and not m.outputs:
                problems.append(f"{sid}: 未声明任何输入/输出端口")
            for port in list(m.inputs) + list(m.outputs):
                if not port.isidentifier():
                    problems.append(f"{sid}: 端口名 {port!r} 不是合法标识符")
        for err in self.load_errors:
            problems.append(f"{err['package']}: {err['error']}")
        return problems

    def __contains__(self, skill_id: str) -> bool:
        return skill_id in self._skills

    def __iter__(self) -> Iterator[Skill]:
        return iter(self.all())

    def __len__(self) -> int:
        return len(self._skills)


_registry: SkillRegistry | None = None


def get_registry(reload: bool = False) -> SkillRegistry:
    global _registry
    if _registry is None or reload:
        _registry = SkillRegistry()
    return _registry
