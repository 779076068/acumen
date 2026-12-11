"""Web 控制台（FastAPI + 原生静态前端）。"""

from .app import STATIC_DIR, create_app

__all__ = ["create_app", "STATIC_DIR"]
