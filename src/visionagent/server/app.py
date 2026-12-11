"""FastAPI 应用工厂：create_app(cfg)（`va serve` 与测试共用）。"""

from __future__ import annotations

from ..brand import PRODUCT_NAME

import logging
import mimetypes
import re
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from .. import __version__
from ..kernel.config import PlatformConfig, load_config
from .static_version import STATIC_DIR, assets_stamp
from ..kernel.errors import (
    ConfigError,
    InvalidInputError,
    VisionAgentError,
    WorkflowValidationError,
)
from .auth import AuthError, current_user
from .routers import api as api_router
from .routers import auth as auth_router
from .routers import chat as chat_router
from .routers import datasets as datasets_router
from .routers import files as files_router
from .routers import projects as projects_router
from .routers import providers as providers_router
from .routers import runs as runs_router
from .routers import vlm as vlm_router
from .state import ApiError, ServerState

LOGGER = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Windows 上的 Python 不认 woff/woff2，不注册会以 octet-stream 返回（浏览器虽能嗅探，但不够规范）
mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("font/woff", ".woff")
mimetypes.add_type("font/ttf", ".ttf")

# 不需要登录即可访问的 API（登录自身与健康检查）
PUBLIC_API_PREFIXES = ("/api/auth/", "/api/health")

# 仅管理员可写的路径（操作员只读与运行）
ADMIN_WRITE_PREFIXES = (
    "/api/providers", "/api/users", "/api/projects", "/api/workflows", "/api/agent/plan", "/api/models", "/api/vlm",
)


def _is_public(path: str) -> bool:
    return any(path == p.rstrip("/") or path.startswith(p) for p in PUBLIC_API_PREFIXES)


def _admin_only(method: str, path: str) -> bool:
    if path.startswith("/api/models/browse") or path.startswith("/api/models/drives"):
        # 整盘浏览属于管理员能力（导入模型时用），操作员不可枚举文件系统
        return True
    if method in ("POST", "PUT", "PATCH", "DELETE"):
        if any(path.startswith(p) for p in ADMIN_WRITE_PREFIXES):
            return True
    if method == "DELETE" and path.startswith("/api/runs"):
        return True
    return False


def _error_body(exc: BaseException, message: str | None = None) -> dict[str, Any]:
    text = message or str(exc) or type(exc).__name__
    return {
        "ok": False,
        "error": getattr(exc, "kind", "error"),
        "message": text,
        "detail": text,
    }


def create_app(config: PlatformConfig | None = None) -> FastAPI:
    """构建 Web 控制台。传入的 config 决定 home/runs/data/workflows 的落点。"""
    cfg = config or load_config()
    app = FastAPI(
        title=f"{PRODUCT_NAME} 控制台",
        description="工作流优先的视觉数据平台：Skill 目录、工作流运行、事件流与产物浏览。",
        version=__version__,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    state = ServerState(cfg)
    app.state.va = state
    app.state.state = state

    # 上次进程退出时正在跑的运行会留下"执行中"的僵尸记录，启动时先收尾
    try:
        state.reconcile_interrupted_runs()
    except Exception as exc:  # noqa: BLE001 - 收尾失败不该挡住启动
        LOGGER.warning("收尾中断运行失败：%s", exc)

    # -- 认证初始化 -------------------------------------------------------
    if cfg.auth_enabled:
        initial = state.users.ensure_admin()
        if initial:
            LOGGER.warning(
                "已创建初始管理员：用户名 admin，初始密码 %s"
                "（同时写入 config/initial_admin_password.txt，请登录后立即修改）", initial
            )
    else:
        LOGGER.warning("认证已关闭（VISIONAGENT_AUTH=off）：所有请求按本机管理员处理")

    @app.middleware("http")
    async def _static_no_cache(request: Request, call_next):
        """静态资源强制协商缓存：改了 JS/CSS 后刷新就生效，不用手动强刷。

        字体例外：文件名固定但内容较大，命中一次后可长期缓存（部署换字体时改版本号即可）。
        """
        response = await call_next(request)
        path = request.url.path
        if path.startswith("/static/"):
            if path.endswith((".woff2", ".woff", ".ttf")):
                response.headers["Cache-Control"] = "public, max-age=604800"
            elif path.endswith((".js", ".css", ".html")):
                response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response

    @app.middleware("http")
    async def _require_login(request: Request, call_next):
        if not cfg.auth_enabled:
            return await call_next(request)
        path = request.url.path
        if not path.startswith("/api/") or _is_public(path):
            return await call_next(request)
        user = current_user(request)
        if user is None:
            return JSONResponse(
                status_code=401,
                content={"ok": False, "error": "unauthorized", "message": "请先登录",
                         "detail": "请先登录", "login": "/#/login"},
            )
        if _admin_only(request.method, path) and user.get("role") != "admin":
            return JSONResponse(
                status_code=403,
                content={"ok": False, "error": "forbidden", "message": "操作员没有修改权限（需要管理员）",
                         "detail": "需要管理员权限"},
            )
        return await call_next(request)

    # -- 异常 → 统一 JSON -------------------------------------------------
    @app.exception_handler(ApiError)
    async def _handle_api_error(_request: Request, exc: ApiError) -> JSONResponse:
        body = _error_body(exc)
        if exc.issues:
            body["issues"] = exc.issues
        body.update(exc.extra or {})
        return JSONResponse(status_code=exc.status_code, content=jsonable_encoder(body))

    @app.exception_handler(InvalidInputError)
    async def _handle_invalid_input(_request: Request, exc: InvalidInputError) -> JSONResponse:
        return JSONResponse(status_code=400, content=_error_body(exc))

    @app.exception_handler(WorkflowValidationError)
    async def _handle_workflow_invalid(
        _request: Request, exc: WorkflowValidationError
    ) -> JSONResponse:
        body = _error_body(exc)
        body["issues"] = exc.issues
        return JSONResponse(status_code=400, content=jsonable_encoder(body))

    @app.exception_handler(ConfigError)
    async def _handle_config_error(_request: Request, exc: ConfigError) -> JSONResponse:
        return JSONResponse(status_code=500, content=_error_body(exc))

    @app.exception_handler(AuthError)
    async def _handle_auth_error(_request: Request, exc: AuthError) -> JSONResponse:
        return JSONResponse(status_code=getattr(exc, "status", 401), content=_error_body(exc))

    @app.exception_handler(VisionAgentError)
    async def _handle_platform_error(_request: Request, exc: VisionAgentError) -> JSONResponse:
        return JSONResponse(status_code=400, content=_error_body(exc))

    @app.exception_handler(RequestValidationError)
    async def _handle_validation(_request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = []
        for item in exc.errors():
            errors.append({
                "where": ".".join(str(x) for x in item.get("loc", ())),
                "message": item.get("msg", ""),
                "type": item.get("type", ""),
            })
        body = {
            "ok": False,
            "error": "request_invalid",
            "message": "请求参数格式错误：" + "；".join(
                f"{e['where']}: {e['message']}" for e in errors
            ),
            "detail": "请求参数格式错误",
            "errors": errors,
        }
        return JSONResponse(status_code=422, content=jsonable_encoder(body))

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail
        if detail == "Not Found":
            detail = "接口不存在（请检查路径；API 文档见 /api/docs）"
        body = {
            "ok": False,
            "error": "http_error",
            "message": str(detail),
            "detail": str(detail),
        }
        return JSONResponse(status_code=exc.status_code, content=jsonable_encoder(body))

    @app.exception_handler(Exception)
    async def _handle_unexpected(_request: Request, exc: Exception) -> JSONResponse:
        LOGGER.exception("未处理异常：%s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "ok": False,
                "error": "internal_error",
                "message": f"服务器内部错误：{type(exc).__name__}: {exc}",
                "detail": "服务器内部错误（详细堆栈见服务端日志）",
            },
        )

    # -- 路由 -------------------------------------------------------------
    app.include_router(auth_router.router, prefix="/api")
    app.include_router(api_router.router, prefix="/api")
    app.include_router(chat_router.router, prefix="/api")
    app.include_router(providers_router.router, prefix="/api")
    app.include_router(projects_router.router, prefix="/api")
    app.include_router(datasets_router.router, prefix="/api")
    app.include_router(runs_router.router, prefix="/api")
    app.include_router(files_router.router, prefix="/api")
    app.include_router(vlm_router.router, prefix="/api")

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    else:  # pragma: no cover - 打包漏文件时给出明确日志
        LOGGER.error("静态资源目录不存在：%s", STATIC_DIR)

    @app.get("/", include_in_schema=False)
    def index() -> Response:
        """首页 = index.html，但把静态资源引用换成"当前内容指纹"。

        为什么不在 index.html 里写死 `?v=0.9.0`：那个版本号不会随代码变，
        浏览器会一直用旧缓存，改了 CSS 之后必须手动 Ctrl+F5 才看得到。
        这里每次请求都按磁盘上 css/js 的最新 mtime 生成 ?v=，改完刷新即生效。
        """
        page = STATIC_DIR / "index.html"
        try:
            html = page.read_text(encoding="utf-8")
        except OSError:  # pragma: no cover - 打包漏文件
            return FileResponse(str(page), media_type="text/html",
                                headers={"Cache-Control": "no-store"})
        stamp = assets_stamp()
        html = re.sub(
            r'(/static/[^"\'\s>]+?\.(?:css|js))(?:\?[^"\'\s>]*)?',
            lambda m: f"{m.group(1)}?v={stamp}",
            html,
        )
        return Response(content=html, media_type="text/html",
                        headers={"Cache-Control": "no-store"})

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/manual", include_in_schema=False)
    @app.get("/docs", include_in_schema=False)
    def manual() -> FileResponse:
        """短链直达使用说明书（实际文件在 /static/manual.html）。"""
        return FileResponse(
            str(STATIC_DIR / "manual.html"),
            media_type="text/html",
            headers={"Cache-Control": "no-cache"},
        )

    LOGGER.info(
        "Web 控制台就绪：home=%s skills=%d workflows_dir=%s",
        cfg.home,
        state.skill_count,
        cfg.workflows_dir,
    )
    return app
