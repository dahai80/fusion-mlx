# SPDX-License-Identifier: Apache-2.0
"""Fusion-MLX server middleware — auth, rate limiting, body guards, error handlers."""

from .auth import (
    RateLimiter,
    check_rate_limit,
    check_rate_limit_or_x_api_key,
    configure_rate_limiter,
    rate_limiter,
    require_model_hub_source,
    verify_api_key,
    verify_api_key_or_x_api_key,
    verify_management_access,
)
from .auth_precheck import (
    AuthPrecheckMiddleware,
    install_auth_precheck_middleware,
)
from .body_depth import (
    RequestBodyDepthMiddleware,
    install_request_body_depth_middleware,
)
from .body_size import RequestBodyLimitMiddleware, install_request_body_limit_middleware
from .exception_handlers import install_exception_handlers, scheduler_queue_full_handler
from .internal_key import InternalKeyMiddleware, install_internal_key_middleware
from .probe_fastpath import (
    ProbeFastPathMiddleware,
    install_probe_fastpath_middleware,
)
from .request_id import RequestIdMiddleware, install_request_id_middleware
from .route_guard import RouteGuardMiddleware, install_route_guard_middleware

__all__ = [
    "AuthPrecheckMiddleware",
    "ProbeFastPathMiddleware",
    "RateLimiter",
    "RequestIdMiddleware",
    "RequestBodyDepthMiddleware",
    "RequestBodyLimitMiddleware",
    "RouteGuardMiddleware",
    "check_rate_limit",
    "check_rate_limit_or_x_api_key",
    "configure_rate_limiter",
    "install_auth_precheck_middleware",
    "install_exception_handlers",
    "install_probe_fastpath_middleware",
    "install_internal_key_middleware",
    "install_request_body_depth_middleware",
    "install_request_body_limit_middleware",
    "install_request_id_middleware",
    "install_route_guard_middleware",
    "rate_limiter",
    "require_model_hub_source",
    "scheduler_queue_full_handler",
    "verify_api_key",
    "verify_api_key_or_x_api_key",
    "verify_management_access",
]
