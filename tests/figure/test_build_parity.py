"""Builder parity: the Python port build_from_normalized.build() must be byte-identical to the
canonical JS buildFromNormalized() on every sample normalized spec.

The JS outputs (parity/<type>.js.json) are produced by the canvas-side parity-check harness from the
prototype's JS; here we re-serialize both sides through Python's json (sort_keys) so only structure +
numeric VALUES are compared, immune to each engine's float-repr spelling.
"""

import glob
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from cx_figure.build_from_normalized import build   # noqa: E402

PARITY = os.path.join(os.path.dirname(__file__), "..", "fixtures", "figure", "parity")
SPECS = sorted(glob.glob(os.path.join(PARITY, "*.normalized.json")))


def _canon(obj):
    return json.dumps(obj, sort_keys=True)


@pytest.mark.parametrize("spec_path", SPECS, ids=[os.path.basename(p).split(".")[0] for p in SPECS])
def test_python_port_matches_js(spec_path):
    name = os.path.basename(spec_path).replace(".normalized.json", "")
    with open(spec_path) as f:
        norm = json.load(f)
    with open(os.path.join(PARITY, name + ".js.json")) as f:
        js_out = json.load(f)
    py_out = build(norm)
    assert _canon(py_out) == _canon(js_out), "Python port diverges from JS for %s" % name


def test_all_eleven_specs_present():
    assert len(SPECS) == 11, "expected 11 parity specs, found %d" % len(SPECS)
