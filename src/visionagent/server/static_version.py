"""静态资源指纹。

`index.html` 里的 `?v=` 用这个戳，前端再拿 `/api/health` 的 `assets_v` 和它对比：
对不上说明页面加载的是旧脚本/旧样式，自动刷新一次即可。

单独一个模块是为了避开循环 import（app.py 和 routers/api.py 都要用）。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .. import __version__

STATIC_DIR = Path(__file__).resolve().parent / "static"

_CACHE_TTL = 2.0
_cache: dict[str, Any] = {"at": 0.0, "stamp": "0"}


def assets_stamp() -> str:
    """取 css/js 的最新 mtime 作为版本戳。缓存 2 秒，避免每次请求遍历目录。"""
    now = time.time()
    if now - float(_cache["at"]) < _CACHE_TTL:
        return str(_cache["stamp"])
    latest = 0.0
    try:
        for p in STATIC_DIR.rglob("*"):
            if p.suffix.lower() in (".css", ".js") and p.is_file():
                latest = max(latest, p.stat().st_mtime)
    except OSError:  # pragma: no cover
        pass
    stamp = str(int(latest)) or __version__.replace(".", "")
    _cache.update({"at": now, "stamp": stamp})
    return stamp
