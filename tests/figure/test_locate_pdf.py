"""PDF figure locator corpus. PDFs are not committed: each case carries source.json (url + sha256);
the test downloads the PDF to a cache dir outside the repo, verifies the hash, and asserts the
locator reproduces expected.json (page, caption, crop bbox within tolerance). Skips cleanly offline.
"""

import glob
import hashlib
import json
import os
import sys
import tempfile
import urllib.request

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

pytest.importorskip("pypdfium2")
from cx_figure import locate_pdf   # noqa: E402

CORPUS = os.path.join(os.path.dirname(__file__), "..", "fixtures", "figure", "corpus-pdf")
DIRS = sorted(d for d in glob.glob(os.path.join(CORPUS, "*")) if os.path.isdir(d))
CACHE = os.environ.get("CX_FIGURE_PDF_CACHE", os.path.join(tempfile.gettempdir(), "cx_figure_pdf_cache"))
BBOX_TOL = 20


def _fetch_pdf(url, sha256):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, sha256 + ".pdf")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "canvasxpress-mcp/1.0",
                                                    "Accept": "application/pdf"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
    except Exception as exc:  # noqa: BLE001
        pytest.skip("offline or fetch failed for %s: %s" % (url, exc))
    if hashlib.sha256(raw).hexdigest() != sha256:
        pytest.skip("PDF at %s changed (sha256 mismatch) — refresh the corpus" % url)
    with open(path, "wb") as f:
        f.write(raw)
    return raw


@pytest.mark.parametrize("slug_dir", DIRS, ids=[os.path.basename(d) for d in DIRS])
def test_pdf_corpus_case(slug_dir):
    with open(os.path.join(slug_dir, "source.json")) as f:
        src = json.load(f)
    with open(os.path.join(slug_dir, "expected.json")) as f:
        exp = json.load(f)
    raw = _fetch_pdf(src["url"], src["sha256"])
    loc = locate_pdf.locate_figure_pdf(raw, src["figure"])
    assert loc["page"] == exp["page"]
    assert exp["caption_contains"] in loc["caption"]
    for got, want in zip(loc["bbox"], exp["bbox"]):
        assert abs(got - want) <= BBOX_TOL, "bbox %s vs %s (tol %d)" % (loc["bbox"], exp["bbox"], BBOX_TOL)


def test_pdf_corpus_has_at_least_five():
    assert len(DIRS) >= 5, "expected >=5 CC-BY PDF corpus articles, found %d" % len(DIRS)
