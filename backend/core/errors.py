"""Request-ID correlation context and standardized sanitized error handlers."""

from __future__ import annotations

from contextvars import ContextVar
import logging
import re
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")
_VALID_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

logger = logging.getLogger("voice_ai_platform.errors")


def resolve_request_id(raw_header: str | None) -> str:
    """Validate inbound X-Request-ID header or generate a safe UUIDv4."""
    if raw_header:
        candidate = raw_header.strip()
        if _VALID_REQUEST_ID_RE.match(candidate):
            return candidate
    return str(uuid4())


def get_current_request_id() -> str:
    """Return the active request correlation ID for the current execution context."""
    return request_id_ctx.get("-")


def _status_code_label(status_code: int) -> str:
    mapping = {
        400: "bad_request",
        401: "unauthorized",
        403: "forbidden",
        404: "not_found",
        409: "conflict",
        413: "payload_too_large",
        422: "validation_error",
        429: "rate_limit_or_capacity_exceeded",
        503: "service_unavailable",
        504: "gateway_timeout",
    }
    return mapping.get(status_code, "internal_error" if status_code >= 500 else "http_error")


def build_error_payload(
    *,
    code: str,
    message: str,
    request_id: str | None = None,
    details: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construct a consistent JSON error payload containing `error` and `detail`."""
    rid = request_id or get_current_request_id()
    error_obj: dict[str, Any] = {
        "code": code,
        "message": message,
        "request_id": rid,
    }
    if details:
        error_obj["details"] = details
    return {
        "error": error_obj,
        "detail": message,
    }


def register_exception_handlers(app: FastAPI) -> None:
    """Install centralized HTTP, validation, and fallback exception handlers."""

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        rid = getattr(request.state, "request_id", None) or get_current_request_id()
        message = str(exc.detail) if exc.detail else "Request failed."
        if exc.status_code >= 500:
            # Never leak internal exception messages on 5xx if accidentally set.
            if "traceback" in message.lower() or "\\" in message or "/" in message:
                message = "An internal server error occurred."

        headers = dict(exc.headers) if exc.headers else {}
        headers["X-Request-ID"] = rid
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(
                code=_status_code_label(exc.status_code),
                message=message,
                request_id=rid,
            ),
            headers=headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        rid = getattr(request.state, "request_id", None) or get_current_request_id()
        sanitized_details: list[dict[str, Any]] = []
        for err in exc.errors()[:10]:
            loc_parts = [str(part) for part in err.get("loc", ()) if part != "body"]
            sanitized_details.append(
                {
                    "field": ".".join(loc_parts) or "request",
                    "message": str(err.get("msg", "Invalid value.")),
                }
            )
        summary = (
            sanitized_details[0]["message"]
            if sanitized_details
            else "Request validation failed."
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=build_error_payload(
                code="validation_error",
                message=summary,
                request_id=rid,
                details=sanitized_details,
            ),
            headers={"X-Request-ID": rid},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        rid = getattr(request.state, "request_id", None) or get_current_request_id()
        logger.exception("Unhandled exception request_id=%s path=%s", rid, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=build_error_payload(
                code="internal_error",
                message="An unexpected internal server error occurred.",
                request_id=rid,
            ),
            headers={"X-Request-ID": rid},
        )
