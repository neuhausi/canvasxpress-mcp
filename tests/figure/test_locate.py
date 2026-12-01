"""Offline corpus test for the HTML figure locator.

For each snapshot under tests/fixtures/figure/corpus/<slug>/, load the trimmed page.html and run
locate_figure with an injected fetch that serves ONLY the saved figure image for its expected URL.
Asserts the locator reproduces the committed expected.json (image selection by sha256, caption
match, data links, licence). Fully offline — no network.
"""

import glob
import hashlib
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from cx_figure import locate as cxlocate   # noqa: E402
from cx_figure import fetch as cxfetch     # noqa: E402

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "..", "fixtures", "figure", "corpus")
DIRS = sorted(d for d in glob.glob(os.path.join(CORPUS_DIR, "*")) if os.path.isdir(d))


def _load(slug_dir):
    with open(os.path.join(slug_dir, "expected.json")) as f:
        exp = json.load(f)
    with open(os.path.join(slug_dir, "page.html"), encoding="utf-8") as f:
        html = f.read()
    with open(os.path.join(slug_dir, exp["image_name"]), "rb") as f:
        img = f.read()
    return exp, html, img


def _local_fetch(expected_url, img_bytes):
    def fetch(url, accept):
        if url != expected_url:
            raise AssertionError("locator chose %r, expected %r" % (url, expected_url))
        return url, "image/jpeg", img_bytes
    return fetch


@pytest.mark.parametrize("slug_dir", DIRS, ids=[os.path.basename(d) for d in DIRS])
def test_corpus_case(slug_dir):
    exp, html, img = _load(slug_dir)
    loc = cxlocate.locate_figure(
        html, exp["figure"], exp["base_url"],
        fetch=_local_fetch(exp["image_url"], img))
    assert loc["image_url"] == exp["image_url"]
    assert hashlib.sha256(loc["image_bytes"]).hexdigest() == exp["image_sha256"]
    assert exp["caption_contains"] in loc["caption"]
    assert loc["data_links"] == exp["data_links_expected"]
    assert cxfetch.detect_licence(html) == exp["licence"]


def test_corpus_has_at_least_ten_articles():
    assert len(DIRS) >= 10, "expected >=10 CC-BY corpus articles, found %d" % len(DIRS)
