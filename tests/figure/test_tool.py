"""reconstruct_figure_from_url tool: happy path, SSRF refusal at the tool boundary, per-caller rate
limit, kill switch, and the whole-call deadline. Offline — server._fetch_binary_url is stood in."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import server  # noqa: E402
from cx_figure import fetch as cxfetch  # noqa: E402

FIX = os.path.join(os.path.dirname(__file__), "..", "fixtures", "figure")
LIC = '<link rel="license" href="https://creativecommons.org/licenses/by/4.0/">'


def _b(path):
    with open(os.path.join(FIX, path), "rb") as f:
        return f.read()


def _tool():
    # The @mcp.tool decorator may wrap the function; call the underlying callable.
    fn = server.reconstruct_figure_from_url
    return getattr(fn, "fn", getattr(fn, "__wrapped__", fn))


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(cxfetch, "robots_allows", lambda *a, **k: True)
    monkeypatch.setattr(server, "FIGURE_DISABLED", False)
    monkeypatch.setattr(server, "generation_block_reason", lambda: None)
    monkeypatch.setattr(server, "_figure_caller", lambda: "test-caller")
    server._FIGURE_CALLS.clear()


def _serve(monkeypatch, mapping):
    def fake(url, accept, max_bytes=None):
        if url not in mapping:
            raise ValueError("unexpected fetch: %s" % url)
        ct, body = mapping[url]
        return url, ct, body
    monkeypatch.setattr(server, "_fetch_binary_url", fake)


def _tier1_page():
    return ("<html><head>%s</head><body><figure><h4>Figure 1. Example.</h4>"
            "<img src='https://x.test/f.png'></figure></body></html>" % LIC).encode()


def test_happy_path_tier1(monkeypatch):
    _serve(monkeypatch, {"https://x.test/a": ("text/html", _tier1_page()),
                         "https://x.test/f.png": ("image/png", _b("tier1/plain.png"))})
    out = _tool()("https://x.test/a", 1)
    assert "error" not in out
    assert out["provenance"]["tier"] == 1
    assert out["config"].get("graphType")
    assert "dashboard_spec" not in out


def test_want_dashboard_spec(monkeypatch):
    _serve(monkeypatch, {"https://x.test/a": ("text/html", _tier1_page()),
                         "https://x.test/f.png": ("image/png", _b("tier1/plain.png"))})
    out = _tool()("https://x.test/a", 1, want_dashboard=True)
    assert out["dashboard_spec"]["schemaVersion"] == "1.4"
    assert out["dashboard_spec"]["panels"]["chart"]["dataRef"] == "figure"


@pytest.mark.parametrize("bad", ["http://127.0.0.1/x", "http://foo.internal/y", "http://10.0.0.1/z"])
def test_refuses_private_urls(bad):
    out = _tool()(bad, 1)       # real _fetch_binary_url guard (not stubbed here)
    assert "error" in out and "data" not in out


def test_rate_limited_sixth_call(monkeypatch):
    monkeypatch.setattr(server, "FIGURE_LIMIT_PER_MIN", 5)
    _serve(monkeypatch, {"https://x.test/a": ("text/html", _tier1_page()),
                         "https://x.test/f.png": ("image/png", _b("tier1/plain.png"))})
    results = [_tool()("https://x.test/a", 1) for _ in range(6)]
    assert all("error" not in r for r in results[:5])
    assert "rate limited" in results[5]["error"]


def test_kill_switch(monkeypatch):
    monkeypatch.setattr(server, "FIGURE_DISABLED", True)
    out = _tool()("https://x.test/a", 1)
    assert "disabled" in out["error"]


def test_deadline_times_out(monkeypatch):
    # A non-CanvasXpress image + no data links would go to vision; a past deadline stops first.
    monkeypatch.setattr(server, "FIGURE_DEADLINE_S", 1e-6)
    _serve(monkeypatch, {"https://x.test/a": ("text/html", _tier1_page()),
                         "https://x.test/f.png": ("image/png", _b("samples/bar.png"))})
    out = _tool()("https://x.test/a", 1)
    assert out["error"] == "timed out"
    assert out["provenance"]["stopped_at"] in ("resolve_data", "vision")
