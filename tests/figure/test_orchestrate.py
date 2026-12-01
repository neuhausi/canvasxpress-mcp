"""Orchestrator tier ladder: one case per tier (1 exact, 3 data-rebuild, 2 vision), offline via an
injected fetch and a stub extractor. Asserts provenance.tier + confidence + the rebuilt graphType."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from cx_figure import orchestrate   # noqa: E402
from cx_figure import fetch as cxfetch   # noqa: E402

FIX = os.path.join(os.path.dirname(__file__), "..", "fixtures", "figure")
LIC = '<link rel="license" href="https://creativecommons.org/licenses/by/4.0/">'


def _b(path):
    with open(os.path.join(FIX, path), "rb") as f:
        return f.read()


def _server(mapping):
    """Return a fetch(url, accept) that serves bytes from a {url: (content_type, bytes)} map."""
    def fetch(url, accept):
        if url not in mapping:
            raise ValueError("unexpected fetch: %s" % url)
        ct, body = mapping[url]
        return url, ct, body
    return fetch


@pytest.fixture(autouse=True)
def _no_robots(monkeypatch):
    monkeypatch.setattr(cxfetch, "robots_allows", lambda *a, **k: True)


def test_tier1_exact():
    page = ("<html><head>%s</head><body><figure><h4>Figure 1. Example.</h4>"
            "<img src='https://x.test/fig1.png'></figure></body></html>" % LIC)
    srv = _server({
        "https://x.test/art": ("text/html", page.encode()),
        "https://x.test/fig1.png": ("image/png", _b("tier1/plain.png")),
    })
    out = orchestrate.reconstruct("https://x.test/art", 1, fetch=srv)
    assert out["provenance"]["tier"] == 1
    assert out["provenance"]["confidence"] == "exact"
    assert out["config"].get("graphType")      # the embedded chart round-trips


def test_tier3_data_rebuild():
    page = ("<html><head>%s</head><body><figure><h4>Figure 2. Volcano plot of differentially "
            "expressed genes (padj < 0.05).</h4><img src='https://x.test/v.png'></figure>"
            "<section>Data availability: the data are in "
            "<a href='https://x.test/de_fig2_comparisonA.csv'>S2 Table</a>.</section>"
            "</body></html>" % LIC)
    srv = _server({
        "https://x.test/art": ("text/html", page.encode()),
        "https://x.test/v.png": ("image/png", _b("samples/bar.png")),      # non-CX -> tier1 None
        "https://x.test/de_fig2_comparisonA.csv": ("text/csv", _b("supplements/de_fig2_comparisonA.csv")),
    })
    out = orchestrate.reconstruct("https://x.test/art", 2, fetch=srv)
    assert out["provenance"]["tier"] == 3
    assert out["provenance"]["method"] == "data"
    assert out["provenance"]["confidence"] == "high"
    assert out["config"]["graphType"] == "Volcano"
    assert len(out["data"]["y"]["vars"]) == 23


def test_tier2_vision():
    page = ("<html><head>%s</head><body><figure><h4>Figure 3. Bar chart of counts by group.</h4>"
            "<img src='https://x.test/b.png'></figure></body></html>" % LIC)
    srv = _server({
        "https://x.test/art": ("text/html", page.encode()),
        "https://x.test/b.png": ("image/png", _b("samples/bar.png")),
    })

    def stub_extract(image_bytes, caption):
        return {"normalized": {"graphType": "Bar", "title": "Bar", "xLabel": "Group",
                               "yLabel": "Count", "categories": ["A", "B"],
                               "series": [{"name": "s", "values": [1, 2]}]}, "declined": False}

    out = orchestrate.reconstruct("https://x.test/art", 3, fetch=srv, extractor=stub_extract)
    assert out["provenance"]["tier"] == 2
    assert out["provenance"]["confidence"] == "medium"   # caption supplied axis titles
    assert out["config"]["graphType"] == "Bar"


def test_tier2_declined_volcano_without_data():
    # A volcano whose data links do not resolve -> vision -> declined.
    page = ("<html><head>%s</head><body><figure><h4>Figure 4. Volcano plot.</h4>"
            "<img src='https://x.test/v2.png'></figure></body></html>" % LIC)
    srv = _server({
        "https://x.test/art": ("text/html", page.encode()),
        "https://x.test/v2.png": ("image/png", _b("samples/bar.png")),
    })

    def stub_extract(image_bytes, caption):
        return {"normalized": {"graphType": "Volcano", "title": "Volcano"}, "declined": True}

    out = orchestrate.reconstruct("https://x.test/art", 4, fetch=srv, extractor=stub_extract)
    assert out["provenance"]["tier"] == 2
    assert out.get("declined") == "Volcano"
