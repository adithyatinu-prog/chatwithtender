"""FastAPI application entrypoint with CORS, security headers, and request IDs."""

import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from chatwithtender import __version__
from chatwithtender.api.deps import get_cached_settings
from chatwithtender.api.routes import router
from chatwithtender.logging_setup import request_id_ctx, setup_logging

logger = setup_logging()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_cached_settings()
    app = FastAPI(
        title="ChatWithTender API",
        version=__version__,
        description="Grounded RAG API for Indian government tender PDFs.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
    )

    @app.middleware("http")
    async def security_and_request_id_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        token = request_id_ctx.set(req_id)
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001
            logger.exception("Unhandled error during %s %s", request.method, request.url.path)
            response = JSONResponse(
                status_code=500,
                content={"detail": "Internal server error."},
            )
        finally:
            request_id_ctx.reset(token)

        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    app.include_router(router)
    return app


app = create_app()
