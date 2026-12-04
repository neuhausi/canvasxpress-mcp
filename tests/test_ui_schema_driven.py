"""P1: /ui is schema-driven — no per-tool markup; loads /tools and dispatches via /call.

Offline; inspects the served HTML string.
"""

import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

import server  # noqa: E402


def test_no_hardcoded_tool_panels():
    h = server._UI_HTML
    # The old page had twelve id="panel-<tab>" blocks; the schema-driven page has none.
    assert 'id="panel-' not in h


def test_loader_and_dispatch_present():
    h = server._UI_HTML
    assert "/tools" in h          # enumerates tools
    assert "/call/" in h          # generic dispatch
    assert "fetch(BASE" in h      # loads from the server at runtime


def test_engine_loaded_from_dist():
    assert "/dist/canvasXpress" in server._UI_HTML


def test_descriptions_rendered_into_dom_not_title_attr():
    h = server._UI_HTML
    # tool description shown in the context toolbar (from t.description), param
    # description as visible help text (from spec.description)
    assert "t.description" in h
    assert 'cx-tb-desc' in h
    assert "spec.description" in h
    assert 'class="help"' in h          # visible help, not a hover title
    assert "(no description)" in h      # explicit placeholder when a desc is missing
    # descriptions must not be routed only into a title= attribute
    assert "title=" not in h.replace('rel="icon"', "")


def test_install_panel_sources():
    h = server._UI_HTML
    assert "github.com/neuhausi/canvasxpress-mcp" in h
    assert "org.canvasxpress/mcp" in h
