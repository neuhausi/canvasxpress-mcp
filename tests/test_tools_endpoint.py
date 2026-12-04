"""P0: self-describing server — GET /tools (metadata) + POST /call/{tool} (dispatch).

Offline; drives the route coroutines directly with hand-built Starlette Requests,
the same pattern as tests/test_strict_rest.py.
"""

import asyncio
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from starlette.requests import Request  # noqa: E402

import server  # noqa: E402


def _get(path="/tools", query=""):
    return Request({"type": "http", "method": "GET", "headers": [],
                    "query_string": query.encode(), "path": path,
                    "path_params": {}})


def _post(path, body, path_params):
    raw = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode()
    sent = {"done": False}

    async def receive():
        if sent["done"]:
            return {"type": "http.disconnect"}
        sent["done"] = True
        return {"type": "http.request", "body": raw, "more_body": False}

    return Request({"type": "http", "method": "POST",
                    "headers": [(b"content-type", b"application/json")],
                    "query_string": b"", "path": path,
                    "path_params": path_params}, receive=receive)


def test_tools_lists_all_with_descriptions():
    resp = asyncio.run(server.rest_tools(_get()))
    assert resp.status_code == 200
    payload = json.loads(resp.body)
    assert payload["count"] >= 27
    assert len(payload["tools"]) == payload["count"]
    # Every tool's every parameter carries a non-empty description (the 0.2.0 work
    # the schema-driven UI depends on).
    for t in payload["tools"]:
        assert t.get("name")
        props = t.get("inputSchema", {}).get("properties", {})
        for pname, pspec in props.items():
            assert pspec.get("description"), \
                "tool %s param %s has no description" % (t["name"], pname)


def test_call_known_tool():
    req = _post("/call/validate_canvasxpress_config",
                {"data": {}, "config": {"graphType": "Bar"}},
                {"tool": "validate_canvasxpress_config"})
    resp = asyncio.run(server.rest_call(req))
    assert resp.status_code == 200
    payload = json.loads(resp.body)
    assert payload["tool"] == "validate_canvasxpress_config"
    assert payload["result"] is not None


def test_call_unknown_tool_404():
    req = _post("/call/does_not_exist", {}, {"tool": "does_not_exist"})
    resp = asyncio.run(server.rest_call(req))
    assert resp.status_code == 404


def test_call_non_object_body_400():
    req = _post("/call/validate_canvasxpress_config", [1, 2, 3],
                {"tool": "validate_canvasxpress_config"})
    resp = asyncio.run(server.rest_call(req))
    assert resp.status_code == 400
