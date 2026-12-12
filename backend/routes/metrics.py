"""Authenticated runtime metrics endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, status

from backend.core.dependencies import Principal, get_current_principal

router = APIRouter(tags=["Metrics"])


@router.get(
    "/metrics",
    status_code=status.HTTP_200_OK,
    summary="Retrieve runtime request, security, concurrency, and inference metrics",
)
def get_metrics_endpoint(
    request: Request,
    _principal: Principal = Depends(get_current_principal),
) -> dict:
    """Return bounded in-memory metrics for authenticated operators."""
    collector = request.app.state.metrics_collector
    ws_manager = request.app.state.ws_manager
    model_manager = request.app.state.model_manager
    return collector.snapshot(
        active_ws_connections=ws_manager.active_count,
        in_flight_inference=model_manager.in_flight_inference_count,
        max_concurrent_inference=model_manager.settings.MAX_CONCURRENT_INFERENCE,
    )
