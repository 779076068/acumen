"""权重解析：用户说资产名，磁盘上叫 best.pt，还得找得到。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from visionagent.shared.weights import resolve_weight, run_project, search_dirs


class _Cfg:
    def __init__(self, root: Path):
        self.cache_dir = str(root / ".cache" / "visionagent")
        self.data_dir = str(root / "data")
        self.projects_dir = str(root / "projects")


class _Ctx:
    def __init__(self, root: Path, project: str = "p-1"):
        self.config = _Cfg(root)
        self.run_dir = root / "runs" / "r1"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if project:
            (self.run_dir / "run.json").write_text(
                json.dumps({"project": project, "run_id": "r1"}), encoding="utf-8")


def _asset(root: Path, pid: str, name: str, filename: str = "best.pt") -> Path:
    d = root / "projects" / pid / "models" / name
    d.mkdir(parents=True, exist_ok=True)
    f = d / filename
    f.write_bytes(b"x" * 32)
    return f


def test_search_dirs_include_project_models(tmp_path):
    ctx = _Ctx(tmp_path, project="p-1")
    dirs = search_dirs(ctx)
    assert any(str(d).endswith("projects/p-1/models".replace("/", str(Path("/")))) or
               d == Path(ctx.config.projects_dir) / "p-1" / "models" for d in dirs), dirs


def test_resolve_by_asset_name(tmp_path):
    ctx = _Ctx(tmp_path, project="p-1")
    target = _asset(tmp_path, "p-1", "mask-demo-pt")
    found = resolve_weight("mask-demo-pt", dirs=search_dirs(ctx))
    assert found == target.resolve()


def test_resolve_by_asset_and_file(tmp_path):
    ctx = _Ctx(tmp_path, project="p-1")
    target = _asset(tmp_path, "p-1", "mask-demo-pt")
    found = resolve_weight("mask-demo-pt/best.pt", dirs=search_dirs(ctx))
    assert found == target.resolve()


def test_absolute_path_still_wins(tmp_path):
    ctx = _Ctx(tmp_path, project="p-1")
    _asset(tmp_path, "p-1", "mask-demo-pt")
    direct = tmp_path / "elsewhere.pt"
    direct.write_bytes(b"y")
    assert resolve_weight(str(direct), dirs=search_dirs(ctx)) == direct.resolve()


def test_unknown_name_returns_none(tmp_path):
    ctx = _Ctx(tmp_path, project="p-1")
    assert resolve_weight("no-such-model", dirs=search_dirs(ctx)) is None


def test_run_project_reads_run_json(tmp_path):
    ctx = _Ctx(tmp_path, project="p-9")
    assert run_project(ctx) == "p-9"
