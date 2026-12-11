"""项目：一个项目管多个数据集 / 多个模型，各自目录隔离。

目录结构：
    projects/<project_id>/
        project.json            # 元数据（名称、描述、时间、归档标记）
        datasets/<name>/        # 数据集版本（images/ labels/ data.yaml …）
        models/<name>/          # 模型版本（权重 + meta.json）

隔离策略：
    - 数据集/模型物理隔离在项目目录内；
    - 运行记录仍放全局 runs/，但 run.json 带 `project` 字段，按项目过滤；
    - 工作流是平台级资产（共享），运行时通过 `project` 参数归属。
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

ASSET_TYPES = ("dataset", "model")
MAX_IMPORT_FILES = 50000
MAX_IMPORT_BYTES = 40 * 1024 * 1024 * 1024  # 40GB，防误操作
_NAME_RE = re.compile(r"^[A-Za-z0-9\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff._-]{0,63}$")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slugify(text: str, fallback: str = "") -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(text or "").strip().lower()).strip("-")
    s = re.sub(r"-{2,}", "-", s)
    if s:
        return s[:40]
    # 纯中文/符号名：给一个稳定短 id（显示名仍是原名）
    return fallback or f"p-{uuid.uuid4().hex[:6]}"


class ProjectMeta(BaseModel):
    id: str
    name: str
    description: str = ""
    color: str = "#c8102e"
    created_at: str = Field(default_factory=_now)
    updated_at: str = Field(default_factory=_now)
    archived: bool = False


class AssetInfo(BaseModel):
    name: str
    type: Literal["dataset", "model"]
    path: str
    size: int = 0
    files: int = 0
    created_at: str = Field(default_factory=_now)
    note: str = ""
    classes: int | None = None
    images: int | None = None


class ProjectStore:
    def __init__(self, projects_dir: str | Path, runs_dir: str | Path | None = None):
        self.root = Path(projects_dir)
        # 模型卡片要回溯「哪个工作流产出的」，需要读 runs/<id>/run.json
        self.runs_dir = Path(runs_dir) if runs_dir else Path('runs')
        self._lock = threading.RLock()

    # -- 基础 -------------------------------------------------------------
    def ensure(self) -> "ProjectStore":
        self.root.mkdir(parents=True, exist_ok=True)
        return self

    def project_dir(self, pid: str) -> Path:
        pid = (pid or "").strip()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", pid):
            raise ValueError(f"非法项目 id：{pid!r}")
        return self.root / pid

    def _meta_path(self, pid: str) -> Path:
        return self.project_dir(pid) / "project.json"

    def _read_meta(self, pid: str) -> ProjectMeta:
        path = self._meta_path(pid)
        if not path.is_file():
            raise FileNotFoundError(f"项目不存在：{pid}")
        return ProjectMeta(**json.loads(path.read_text(encoding="utf-8")))

    def _write_meta(self, meta: ProjectMeta) -> None:
        path = self._meta_path(meta.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    # -- 项目 CRUD --------------------------------------------------------
    def list(self, include_archived: bool = True) -> list[dict[str, Any]]:
        if not self.root.exists():
            return []
        out: list[dict[str, Any]] = []
        for d in sorted(self.root.iterdir()):
            if not d.is_dir() or d.name.startswith("."):
                continue
            try:
                meta = self._read_meta(d.name)
            except Exception:  # noqa: BLE001 - 坏目录跳过
                continue
            if meta.archived and not include_archived:
                continue
            assets = self.assets(meta.id)
            out.append({
                **meta.model_dump(),
                "datasets": len(assets["datasets"]),
                "models": len(assets["models"]),
                "path": str(d),
            })
        return out

    def create(self, name: str, description: str = "", color: str = "#c8102e") -> ProjectMeta:
        name = (name or "").strip()
        if not name:
            raise ValueError("项目名不能为空")
        if len(name) > 60:
            raise ValueError("项目名不能超过 60 字符")
        with self._lock:
            base = slugify(name)
            pid = base
            i = 2
            while (self.root / pid).exists():
                pid = f"{base}-{i}"
                i += 1
            meta = ProjectMeta(id=pid, name=name, description=description or "", color=color)
            for sub in ("datasets", "models"):
                (self.project_dir(pid) / sub).mkdir(parents=True, exist_ok=True)
            self._write_meta(meta)
        return meta

    def get(self, pid: str) -> ProjectMeta:
        return self._read_meta(pid)

    def update(self, pid: str, **fields: Any) -> ProjectMeta:
        with self._lock:
            meta = self._read_meta(pid)
            for key in ("name", "description", "color", "archived"):
                if key in fields and fields[key] is not None:
                    setattr(meta, key, fields[key])
            meta.updated_at = _now()
            self._write_meta(meta)
        return meta

    def delete(self, pid: str) -> dict[str, Any]:
        path = self.project_dir(pid)
        if not path.exists():
            raise FileNotFoundError(f"项目不存在：{pid}")
        with self._lock:
            shutil.rmtree(path)
        return {"ok": True, "id": pid, "path": str(path)}

    # -- 资产 -------------------------------------------------------------
    def _assets_root(self, pid: str, kind: str) -> Path:
        if kind not in ASSET_TYPES:
            raise ValueError(f"未知资产类型：{kind}")
        p = self.project_dir(pid) / ("datasets" if kind == "dataset" else "models")
        p.mkdir(parents=True, exist_ok=True)
        return p

    @staticmethod
    def _dir_stats(path: Path) -> tuple[int, int]:
        if path.is_file():
            return path.stat().st_size, 1
        size = 0
        files = 0
        for f in path.rglob("*"):
            if f.is_file():
                try:
                    size += f.stat().st_size
                except OSError:
                    continue
                files += 1
                if files > MAX_IMPORT_FILES:
                    break
        return size, files

    def assets(self, pid: str) -> dict[str, list[dict[str, Any]]]:
        self.get(pid)  # 不存在直接抛
        out: dict[str, list[dict[str, Any]]] = {"datasets": [], "models": []}
        for kind, key in (("dataset", "datasets"), ("model", "models")):
            root = self._assets_root(pid, kind)
            for d in sorted(root.iterdir()):
                if not d.is_dir():
                    continue
                meta_file = d / "asset.json"
                meta: dict[str, Any] = {}
                if meta_file.is_file():
                    try:
                        meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    except Exception:  # noqa: BLE001
                        meta = {}
                size, files = meta.get("size"), meta.get("files")
                if size is None or files is None:
                    size, files = self._dir_stats(d)

                # 数据集：图片数/类别数缺失时实时统计一次并回写
                # （外部脚本直接拷文件、或先建数据集后上传时，asset.json 会是 0）
                if kind == "dataset" and not meta.get("images"):
                    try:
                        info_obj = self._enrich_dataset(
                            AssetInfo(
                                name=d.name, type="dataset", path=str(d),
                                size=size, files=files, note=meta.get("note", ""),
                            ),
                            d,
                        )
                        if info_obj.images:
                            meta = {**meta, **info_obj.model_dump()}
                            size, files = info_obj.size, info_obj.files
                            meta_file.write_text(
                                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
                            )
                    except Exception:  # noqa: BLE001 - 统计失败不影响列表
                        pass

                classes = meta.get("classes")
                workflow, run_id = "", ""
                if kind == "model":
                    workflow = str(meta.get("workflow") or "")
                    run_id = str(meta.get("run_id") or "")
                    if not workflow:
                        # 老资产只留了一句「来自运行 <id>」，读的时候补出工作流名
                        workflow, run_id = self._trace_model_origin(meta.get("note", ""), run_id)
                out[key].append({
                    "name": d.name,
                    "type": kind,
                    "path": str(d),
                    "size": size,
                    "files": files,
                    "created_at": meta.get("created_at") or _now(),
                    "note": meta.get("note", ""),
                    "classes": len(classes) if isinstance(classes, list) else classes,
                    "images": meta.get("images"),
                    "workflow": workflow,
                    "run_id": run_id,
                })
        return out

    def _trace_model_origin(self, note: str, run_id: str = "") -> tuple[str, str]:
        """从资产备注里找出产出它的运行，再查出工作流名。

        模型卡片要能回答「这权重是哪个流程训出来的」，否则一堆 best.onnx 分不清。
        """
        import re

        rid = run_id
        if not rid:
            match = re.search(r"运行\s+([A-Za-z0-9._-]+)", str(note or ""))
            if match:
                rid = match.group(1)
        if not rid:
            return "", ""
        run_json = Path(self.runs_dir) / rid / "run.json"
        try:
            raw = json.loads(run_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return "", rid
        return str(raw.get("workflow") or ""), rid

    def import_asset(
        self,
        pid: str,
        kind: str,
        source: str | Path,
        *,
        name: str | None = None,
        copy: bool = True,
        note: str = "",
    ) -> AssetInfo:
        """把一个本地目录/文件复制进项目（默认复制，不移动源）。"""
        src = Path(str(source or "")).expanduser()
        if not str(source or "").strip():
            raise ValueError("source 不能为空")
        if not src.is_absolute():
            raise ValueError("请传绝对路径（相对路径在不同工作目录下不可靠）")
        if ".." in src.parts:
            raise ValueError("路径不能包含 ..")
        if not src.exists():
            raise FileNotFoundError(f"源路径不存在：{src}")

        asset_name = name or src.stem
        if not _NAME_RE.match(asset_name):
            raise ValueError("资产名只能用中英文、数字、点、下划线、短横线（≤64 字符）")

        size, files = self._dir_stats(src)
        if files > MAX_IMPORT_FILES:
            raise ValueError(f"文件数 {files} 超过上限 {MAX_IMPORT_FILES}")
        if size > MAX_IMPORT_BYTES:
            raise ValueError(f"体积 {size} 超过上限 {MAX_IMPORT_BYTES}")

        with self._lock:
            root = self._assets_root(pid, kind)
            target = root / asset_name
            suffix = 2
            while target.exists():
                target = root / f"{asset_name}-{suffix}"
                suffix += 1
            if copy:
                if src.is_dir():
                    shutil.copytree(src, target)
                else:
                    target.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, target / src.name)
            else:  # 仅登记（不复制），用链接文件指向源目录
                if not src.is_dir():
                    raise ValueError("不复制时只支持目录（用链接登记）")
                target.mkdir(parents=True, exist_ok=True)
                (target / "LINK.txt").write_text(str(src), encoding="utf-8")

            info = AssetInfo(
                name=target.name, type=kind, path=str(target),
                size=size, files=files, note=note,
            )
            # 数据集顺手读类别数/图片数，便于列表展示
            if kind == "dataset":
                info = self._enrich_dataset(info, target)
                self._repair_copied_yaml(target)
            (target / "asset.json").write_text(
                json.dumps(info.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return info

    def _repair_copied_yaml(self, path: Path) -> None:
        """数据集复制进项目后，data.yaml 里的 path 还指着原来的运行目录。

        不修的话：删掉那次运行，项目数据集的 data.yaml 就成了死链，训练直接报错。
        """
        yaml_file = path / "data.yaml"
        if not yaml_file.is_file():
            return
        try:
            import yaml

            data = yaml.safe_load(yaml_file.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001 - 改不动就不改，别影响导入
            return
        if not isinstance(data, dict):
            return
        changed = False
        target_path = str(path.resolve()).replace("\\", "/")
        if str(data.get("path") or "").replace("\\", "/") != target_path:
            data["path"] = target_path
            changed = True
        names = data.get("names")
        if not names:
            classes_file = path / "classes.txt"
            if classes_file.is_file():
                loaded = [ln.strip() for ln in classes_file.read_text(encoding="utf-8").splitlines()
                          if ln.strip()]
                if loaded:
                    data["names"] = loaded
                    data["nc"] = len(loaded)
                    changed = True
        if changed:
            try:
                yaml_file.write_text(
                    yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
                )
            except OSError:
                pass

    def _enrich_dataset(self, info: AssetInfo, path: Path) -> AssetInfo:
        try:
            classes_file = path / "classes.txt"
            if classes_file.is_file():
                names = [ln.strip() for ln in classes_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
                info.classes = len(names)
            else:
                yaml_file = next(iter(path.glob("data.yaml")), None) or next(iter(path.glob("*.yaml")), None)
                if yaml_file:
                    import yaml

                    data = yaml.safe_load(yaml_file.read_text(encoding="utf-8")) or {}
                    names = data.get("names")
                    if isinstance(names, (list, dict)):
                        info.classes = len(names)
            images = 0
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
                images += len(list(path.rglob(ext)))
            info.images = images
        except Exception:  # noqa: BLE001
            pass
        return info

    # -- 回收站（软删除） --------------------------------------------------
    def trash_root(self, pid: str) -> Path:
        self.get(pid)
        path = self.project_dir(pid) / ".trash"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def asset_dir(self, pid: str, kind: str, name: str) -> Path:
        """定位一个资产（目录或单文件），供下载/预览用。"""
        if not _NAME_RE.match(name or ""):
            raise ValueError("非法资产名")
        target = self._assets_root(pid, kind) / name
        if not target.exists():
            raise FileNotFoundError(f"资产不存在：{name}")
        return target

    def delete_asset(self, pid: str, kind: str, name: str, purge: bool = False) -> dict[str, Any]:
        """删除资产。

        默认**软删除**：移到项目内 `.trash/<kind>__<name>__<时间戳>/`，可恢复；
        purge=True 时才会真正从磁盘抹除。
        """
        if not _NAME_RE.match(name or ""):
            raise ValueError("非法资产名")
        target = self._assets_root(pid, kind) / name
        if not target.exists():
            raise FileNotFoundError(f"资产不存在：{name}")

        if purge:
            with self._lock:
                shutil.rmtree(target) if target.is_dir() else target.unlink()
            return {"ok": True, "name": name, "type": kind, "purged": True,
                    "message": f"已从磁盘永久删除 `{name}`"}

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        trash_name = f"{kind}__{name}__{stamp}"
        trash_path = self.trash_root(pid) / trash_name
        with self._lock:
            shutil.move(str(target), str(trash_path))   # 同盘 rename，瞬时且不占额外空间
        return {
            "ok": True,
            "name": name,
            "type": kind,
            "purged": False,
            "trash_name": trash_name,
            "message": f"已把 `{name}` 移到回收站（可恢复；彻底删除请用回收站）",
        }

    def list_trash(self, pid: str) -> list[dict[str, Any]]:
        root = self.trash_root(pid)
        out: list[dict[str, Any]] = []
        for d in sorted(root.iterdir(), key=lambda p: p.name, reverse=True):
            if not d.is_dir():
                continue
            parts = d.name.split("__")
            kind = parts[0] if len(parts) >= 2 else "dataset"
            name = parts[1] if len(parts) >= 2 else d.name
            stamp = parts[2] if len(parts) >= 3 else ""
            size, files = self._dir_stats(d)
            out.append({
                "trash_name": d.name,
                "name": name,
                "type": kind,
                "deleted_at": stamp,
                "size": size,
                "files": files,
                "path": str(d),
            })
        return out

    def _resolve_trash_entry(self, pid: str, trash_name: str) -> Path:
        raw = (trash_name or "").strip()
        if not raw or "/" in raw or "\\" in raw or raw in (".", "..") or ".." in raw:
            raise ValueError("回收站条目名不合法")
        root = self.trash_root(pid).resolve()
        candidate = root / raw
        if candidate.is_symlink():
            raise ValueError("拒绝操作符号链接")
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(root) or resolved == root:
            raise ValueError("回收站条目路径越界")
        return resolved

    def restore_trash(self, pid: str, trash_name: str) -> dict[str, Any]:
        trash_path = self._resolve_trash_entry(pid, trash_name)
        if not trash_path.is_dir():
            raise FileNotFoundError(f"回收站里没有：{trash_name}")
        parts = trash_name.split("__")
        if len(parts) < 2:
            raise ValueError("回收站条目名不合法")
        kind, name = parts[0], parts[1]
        if kind not in ("dataset", "model") or not _NAME_RE.match(name or ""):
            raise ValueError("回收站条目名不合法")
        target = self._assets_root(pid, kind) / name
        if target.exists():
            # 目标已存在 → 加时间后缀，避免覆盖
            suffix = datetime.now().strftime("%Y%m%d-%H%M%S")
            target = self._assets_root(pid, kind) / f"{name}-restored-{suffix}"
        with self._lock:
            shutil.move(str(trash_path), str(target))
        return {"ok": True, "name": target.name, "type": kind,
                "message": f"已恢复为 `{target.name}`"}

    def purge_trash(self, pid: str, trash_name: str) -> dict[str, Any]:
        trash_path = self._resolve_trash_entry(pid, trash_name)
        if not trash_path.exists():
            raise FileNotFoundError(f"回收站里没有：{trash_name}")
        with self._lock:
            shutil.rmtree(trash_path) if trash_path.is_dir() else trash_path.unlink()
        return {"ok": True, "trash_name": trash_name, "message": "已从磁盘永久删除"}


def count_runs_by_project(runs_dir: str | Path) -> dict[str, int]:
    """扫描 runs/*/run.json，统计每个项目的运行数（用于项目列表）。"""
    counts: dict[str, int] = {}
    root = Path(runs_dir)
    if not root.exists():
        return counts
    for d in root.iterdir():
        if not d.is_dir():
            continue
        f = d / "run.json"
        if not f.is_file():
            continue
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        pid = data.get("project") or ""
        if pid:
            counts[pid] = counts.get(pid, 0) + 1
    return counts
