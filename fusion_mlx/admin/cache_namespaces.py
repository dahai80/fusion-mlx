# SPDX-License-Identifier: Apache-2.0
import hashlib
import logging
import re
import threading

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from ..middleware.auth import request_principal
from .auth import require_admin

logger = logging.getLogger(__name__)
_NAMESPACE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class CacheNamespaceRegistry:
    def __init__(self, max_namespaces: int = 256):
        self._lock = threading.RLock()
        self._namespaces = {"default"}
        self._assignments = {}
        self._max_namespaces = max(1, int(max_namespaces))

    @staticmethod
    def _principal_id(principal: str | None) -> str:
        if not principal:
            return "local"
        if re.fullmatch(r"[0-9a-f]{64}", principal):
            return principal
        return hashlib.sha256(principal.encode("utf-8")).hexdigest()

    def resolve(self, principal: str | None) -> str:
        with self._lock:
            return self._assignments.get(self._principal_id(principal), "default")

    def create(self, namespace: str) -> str:
        if not _NAMESPACE_RE.fullmatch(namespace):
            raise ValueError("Namespace must be 1-64 lowercase alphanumeric, _ or -")
        with self._lock:
            if (
                namespace not in self._namespaces
                and len(self._namespaces) >= self._max_namespaces
            ):
                raise ValueError("Cache namespace limit reached")
            self._namespaces.add(namespace)
        logger.info("cache namespace registered: %s", namespace)
        return namespace

    def assign(self, principal: str, namespace: str) -> None:
        with self._lock:
            if namespace not in self._namespaces:
                raise ValueError("Namespace is not registered")
            self._assignments[self._principal_id(principal)] = namespace
        logger.info("cache namespace assigned: namespace=%s", namespace)

    def authorize(self, principal: str | None, namespace: str) -> str:
        resolved = self.resolve(principal)
        if namespace != resolved:
            raise PermissionError("Cache namespace is not assigned to this principal")
        return resolved

    def snapshot(self) -> list[dict[str, str]]:
        with self._lock:
            return [{"cache_namespace": name} for name in sorted(self._namespaces)]


REGISTRY = CacheNamespaceRegistry()


class CacheNamespaceRequest(BaseModel):
    cache_namespace: str = Field(min_length=1, max_length=64)
    principal: str | None = Field(default=None, max_length=256)


router = APIRouter(prefix="/api/cache", tags=["admin-cache-namespaces"])


@router.get("/namespaces")
def list_cache_namespaces(is_admin: bool = Depends(require_admin)):
    return {"namespaces": REGISTRY.snapshot()}


@router.post("/namespaces")
def create_cache_namespace(
    body: CacheNamespaceRequest,
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    try:
        namespace = REGISTRY.create(body.cache_namespace)
        principal = body.principal or request_principal(request)
        REGISTRY.assign(principal, namespace)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"cache_namespace": namespace, "assigned": True}
