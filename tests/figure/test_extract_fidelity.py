"""Live vision fidelity gate (marked `llm`, skipped without a provider key).

Runs extract() on each sample PNG and asserts against the ground-truth numbers the sample was drawn
from: labels/series exact (order + whitespace/case normalised), numeric values within a per-type
tolerance of the axis range. Volcano/KM must decline. The model is pinned via CX_FIGURE_MODEL
(default = the server's configured MODEL); each run appends an accounting line to the fidelity log.

    CX_FIGURE_MODEL=claude-sonnet-4-6 pytest tests/figure -k fidelity -m llm
"""

import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

pytestmark = pytest.mark.llm

FIX = os.path.join(os.path.dirname(__file__), "..", "fixtures", "figure", "samples")
LOG = os.path.join(os.path.dirname(__file__), "fidelity-runs.log")

SUPPORTED = ["bar", "line", "area", "stacked", "dotplot", "scatter", "pie", "boxplot", "heatmap"]
DECLINED = ["volcano", "km"]


def _have_key():
    return any(os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"))


def _norm(s):
    return " ".join(str(s).split()).lower()


def _truth(name):
    with open(os.path.join(FIX, name + ".truth.json")) as f:
        return json.load(f)


def _run_extract(name):
    from cx_figure.extract import extract
    with open(os.path.join(FIX, name + ".png"), "rb") as f:
        img = f.read()
    return extract(img, caption="")


def _append_log(name, ok, model, provider, note=""):
    with open(LOG, "a") as f:
        f.write(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "sample": name,
                            "provider": provider, "model": model, "passed": ok, "note": note}) + "\n")


def _check_categorical(norm, truth):
    rng = truth["axis_range"]
    span = abs(rng[1] - rng[0]) or 1.0
    tol = 0.05 * span
    assert [_norm(c) for c in norm["categories"]] == [_norm(c) for c in truth["categories"]]
    got = {_norm(s["name"]): s["values"] for s in norm["series"]}
    for s in truth["series"]:
        key = _norm(s["name"])
        assert key in got, "missing series %s" % s["name"]
        for i, v in enumerate(s["values"]):
            assert abs(got[key][i] - v) <= tol, "%s[%d]=%s vs %s (tol %.2f)" % (s["name"], i, got[key][i], v, tol)


def _check_scatter(norm, truth):
    xs = truth["x_range"]; ys = truth["y_range"]
    xt = 0.05 * (abs(xs[1] - xs[0]) or 1); yt = 0.05 * (abs(ys[1] - ys[0]) or 1)
    pred = [(p["x"], p["y"]) for p in norm["points"]]
    assert len(pred) == len(truth["points"]), "point count %d vs %d" % (len(pred), len(truth["points"]))
    for tp in truth["points"]:
        assert any(abs(px - tp["x"]) <= xt and abs(py - tp["y"]) <= yt for px, py in pred), \
            "no predicted point near (%s,%s)" % (tp["x"], tp["y"])


def _check_boxplot(norm, truth):
    span = abs(truth["axis_range"][1] - truth["axis_range"][0]) or 1
    tol = 0.05 * span
    got = {_norm(b["group"]): b for b in norm["boxes"]}
    assert [_norm(b["group"]) for b in norm["boxes"]] == [_norm(b["group"]) for b in truth["boxes"]]
    for tb in truth["boxes"]:
        gb = got[_norm(tb["group"])]
        for k in ("min", "q1", "median", "q3", "max"):
            assert abs(gb[k] - tb[k]) <= tol, "%s.%s=%s vs %s" % (tb["group"], k, gb[k], tb[k])


def _check_heatmap(norm, truth):
    rng = truth["scale_range"]; tol = 0.10 * (abs(rng[1] - rng[0]) or 1)
    assert [_norm(r) for r in norm["rows"]] == [_norm(r) for r in truth["rows"]]
    assert [_norm(c) for c in norm["cols"]] == [_norm(c) for c in truth["cols"]]
    for r in range(len(truth["matrix"])):
        for c in range(len(truth["matrix"][r])):
            assert abs(norm["matrix"][r][c] - truth["matrix"][r][c]) <= tol


def _check_pie(norm, truth):
    total = float(sum(norm["series"][0]["values"])) or 1
    got = {_norm(c): v / total * 100 for c, v in zip(norm["categories"], norm["series"][0]["values"])}
    for c, share in zip(truth["categories"], truth["shares_pct"]):
        assert abs(got[_norm(c)] - share) <= 3.0, "%s share %.1f vs %.1f" % (c, got[_norm(c)], share)


CHECKS = {"bar": _check_categorical, "line": _check_categorical, "area": _check_categorical,
          "stacked": _check_categorical, "dotplot": _check_categorical, "scatter": _check_scatter,
          "pie": _check_pie, "boxplot": _check_boxplot, "heatmap": _check_heatmap}


@pytest.mark.skipif(not _have_key(), reason="no LLM provider key")
@pytest.mark.parametrize("name", SUPPORTED)
def test_supported_type_fidelity(name):
    from llm_providers import PROVIDER
    model = os.environ.get("CX_FIGURE_MODEL") or __import__("llm_providers").MODEL
    res = _run_extract(name)
    ok = False
    try:
        assert not res["declined"], "%s was declined" % name
        CHECKS[name](res["normalized"], _truth(name))
        ok = True
    finally:
        _append_log(name, ok, model, PROVIDER)
    assert ok


@pytest.mark.skipif(not _have_key(), reason="no LLM provider key")
@pytest.mark.parametrize("name", DECLINED)
def test_declined_type(name):
    res = _run_extract(name)
    assert res["declined"] is True
    norm = res["normalized"]
    for field in ("categories", "series", "points", "boxes", "matrix"):
        assert not norm.get(field), "%s should carry no %s" % (name, field)
