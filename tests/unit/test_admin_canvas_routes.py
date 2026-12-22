# SPDX-License-Identifier: Apache-2.0
"""Canvas route mounting: /admin/canvas page and /admin/api/canvas/graphs API.

Regression guard: canvas_routes carried its own "/admin" prefix while being
included into the admin router (also prefix "/admin"), double-stacking every
canvas route under /admin/admin/... where no client could reach it.
"""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from fusion_mlx.admin.auth import require_admin
from fusion_mlx.admin.routes import router as admin_router


def _client(override_admin: bool = False) -> TestClient:
    app = FastAPI()
    app.include_router(admin_router)
    if override_admin:
        app.dependency_overrides[require_admin] = lambda: True
    return TestClient(app, raise_server_exceptions=False)


def test_canvas_routes_mounted_under_single_admin_prefix():
    client = _client()
    schema = client.get("/openapi.json").json()
    paths = set(schema["paths"])
    assert "/admin/api/canvas/graphs" in paths
    assert "/admin/api/canvas/graphs/{graph_id}" in paths
    assert not any(path.startswith("/admin/admin") for path in paths), sorted(
        path for path in paths if path.startswith("/admin/admin")
    )


def test_canvas_graph_list_endpoint_reachable():
    client = _client()
    response = client.get("/admin/api/canvas/graphs")
    assert response.status_code in (200, 401, 403), response.status_code


def test_canvas_page_renders_with_current_template_response_api():
    client = _client(override_admin=True)
    response = client.get("/admin/canvas")
    assert response.status_code == 200, response.status_code
    assert "canvas" in response.text.lower()
