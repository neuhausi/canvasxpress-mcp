"""select_table: pick the figure's own table out of a supplement, and fall back (never guess) on a tie."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from cx_figure import resolve_data as rd   # noqa: E402

SUP = os.path.join(os.path.dirname(__file__), "..", "fixtures", "figure", "supplements")


def _cand(fname):
    with open(os.path.join(SUP, fname), "rb") as f:
        return rd.candidates_from_bytes(fname, "text/csv", f.read())[0]


DE_A = lambda: _cand("de_fig2_comparisonA.csv")          # noqa: E731
DE_B = lambda: _cand("de_comparisonB_tumor_vs_normal.csv")
SHEET = lambda: _cand("sample_metadata.csv")             # noqa: E731


def test_selects_the_figures_own_de_table():
    cands = [DE_B(), SHEET(), DE_A()]
    best, scores = rd.select_table(cands, figure_n=2,
                                   caption="Volcano plot of differentially expressed genes (comparison A).",
                                   graph_type="Volcano")
    assert best is not None
    assert best["name"] == "de_fig2_comparisonA.csv"
    # the sample sheet (no DE columns) scores negative; the fig-2 table beats the other DE table
    by_name = dict((n, s) for s, n in scores)
    assert by_name["sample_metadata.csv"] < 0
    assert by_name["de_fig2_comparisonA.csv"] >= by_name["de_comparisonB_tumor_vs_normal.csv"] + 2


def test_falls_back_on_a_tie():
    # Two equally plausible Figure-2 DE tables -> ambiguous -> no selection.
    a1 = DE_A(); a2 = DE_A(); a2["name"] = "de_fig2_duplicate.csv"
    best, scores = rd.select_table([a1, a2], figure_n=2, caption="Volcano", graph_type="Volcano")
    assert best is None, "tie must fall back, got %r (scores %r)" % (best and best["name"], scores)


def test_requires_min_score():
    # A lone sample sheet (missing required cols) never gets selected.
    best, _ = rd.select_table([SHEET()], figure_n=2, caption="Volcano", graph_type="Volcano")
    assert best is None
