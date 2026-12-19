# SPDX-License-Identifier: Apache-2.0
"""Shared engine resolve/release helpers for API route modules.

R-P1-1 (#0908 audit): previously duplicated identically in
openai_routes.py and anthropic_routes.py.
"""

from __future__ import annotations

import logging

from ..pool.execution_identity import ExpectedExecutionIdentity

log = logging.getLogger(__name__)


async def resolve_engine(model_name: str, pool, adapter_path=None):
    if pool is not None:
        return await pool.get_engine(model_name, _lease=True, adapter_path=adapter_path)
    from ..service.helpers import get_engine

    log.debug("pool None, falling back to cfg.engine for %s", model_name)
    return get_engine(model_name)


def expected_from_request(request) -> ExpectedExecutionIdentity | None:
    """Convert #2018 request expectation fields to ExpectedExecutionIdentity.

    Any nonempty field activates pinned execution. An adapter digest
    without an adapter selector is rejected before engine generation.
    """
    expected = ExpectedExecutionIdentity(
        expected_model_path=getattr(request, "expected_model_path", None) or None,
        expected_snapshot_revision=getattr(request, "expected_snapshot_revision", None)
        or None,
        expected_engine_generation=getattr(request, "expected_engine_generation", None)
        or None,
        expected_adapter_sha256=getattr(request, "expected_adapter_sha256", None)
        or None,
    )
    if not expected.is_pinned():
        return None
    if expected.expected_adapter_sha256 and not adapter_path_set(request):
        from ..pool.execution_identity import ExecutionIdentityMismatch

        raise ExecutionIdentityMismatch(
            field="adapter_sha256",
            reason=(
                "expected_adapter_sha256 requires the request to select an "
                "adapter via the adapters field"
            ),
        )
    return expected


def adapter_path_set(request) -> bool:
    return bool(getattr(request, "adapters", None))


async def resolve_engine_with_identity(
    model_name: str,
    pool,
    adapter_path=None,
    expected=None,
):
    """Resolve a leased engine plus its execution identity (#2018)."""
    if pool is not None and hasattr(pool, "get_engine_with_identity"):
        return await pool.get_engine_with_identity(
            model_name,
            adapter_path=adapter_path,
            expected=expected,
        )
    from ..pool.execution_identity import ExecutionIdentityMismatch

    raise ExecutionIdentityMismatch(
        field="engine_generation",
        reason="engine pool does not support identity-pinned execution",
    )


async def release_engine(model_name: str, pool, adapter_path=None):
    if pool is not None:
        await pool.release_engine(model_name, adapter_path=adapter_path)
