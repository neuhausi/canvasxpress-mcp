"""map_columns + build_from_table: rebuild a volcano (and a KM) from a supplement table, with numeric
fidelity assertions against the table itself."""

import csv
import io
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from cx_figure import resolve_data as rd   # noqa: E402

SUP = os.path.join(os.path.dirname(__file__), "..", "fixtures", "figure", "supplements")


def _table(fname):
    with open(os.path.join(SUP, fname), "rb") as f:
        return rd.candidates_from_bytes(fname, "text/csv", f.read())[0]


def _rows(fname):
    with open(os.path.join(SUP, fname)) as f:
        return list(csv.reader(f))


def test_volcano_rebuilt_from_table():
    table = _table("de_fig2_comparisonA.csv")
    mapping = rd.map_columns(table, {"graphType": "Volcano"})
    assert mapping["method"] == "data"
    out = rd.build_from_table(table, mapping, "Volcano", title="Figure 2",
                              cutoffs={"fc": [1, -1], "p": 0.05})

    # Ground truth straight from the CSV.
    raw = _rows("de_fig2_comparisonA.csv")[1:]
    valid = [(g, float(fc), float(p)) for g, fc, p in raw if p not in ("NA", "")]
    assert len(out["data"]["y"]["vars"]) == len(valid) == 23           # row count = genes with padj
    assert out["_dropped"] == 2

    xs = [r[0] for r in out["data"]["y"]["data"]]
    ys = [r[1] for r in out["data"]["y"]["data"]]
    tfc = [fc for _, fc, _ in valid]
    tlod = [-math.log10(p) for _, _, p in valid]
    # x / y extents within 2% of the table's range
    assert abs(min(xs) - min(tfc)) <= 0.02 * (max(tfc) - min(tfc))
    assert abs(max(xs) - max(tfc)) <= 0.02 * (max(tfc) - min(tfc))
    assert abs(max(ys) - max(tlod)) <= 0.02 * (max(tlod) - min(tlod))
    # significant points by the caption cutoffs match the table's count EXACTLY
    sig_built = sum(1 for x, y in zip(xs, ys) if abs(x) > 1 and y > -math.log10(0.05))
    sig_truth = sum(1 for _, fc, p in valid if abs(fc) > 1 and p < 0.05)
    assert sig_built == sig_truth == 8
    assert out["config"]["graphType"] == "Volcano"
    assert out["config"]["xAxis"] == ["logFC"] and out["config"]["yAxis"] == ["negLog10P"]
    assert out["config"].get("showDecorations") is True


def test_km_rebuilt_from_table():
    table = _table("km_survival.csv")
    mapping = rd.map_columns(table, {"graphType": "KM"})
    assert mapping["method"] == "data"
    assert mapping["time_name"] == "OS_time" and mapping["event_name"] == "OS_status"
    out = rd.build_from_table(table, mapping, "KM", title="Overall survival")
    rows = _rows("km_survival.csv")[1:]
    assert len(out["data"]["y"]["vars"]) == len(rows) == 60       # subject count
    groups = set(out["data"]["x"]["Group"])
    assert groups == {"Treated", "Control"}                       # curve count = group count
    assert out["config"]["graphType"] == "KaplanMeier" and out["config"]["colorBy"] == "Group"


def test_xlsx_and_zip_candidates():
    # candidates_from_bytes must split a workbook into one candidate per sheet.
    openpyxl = pytest.importorskip("openpyxl")  # optional 'figure' extra
    wb = openpyxl.Workbook()
    ws1 = wb.active; ws1.title = "DE"; ws1.append(["gene", "logFC", "padj"]); ws1.append(["A", 1.0, 0.01])
    ws2 = wb.create_sheet("meta"); ws2.append(["sample", "group"]); ws2.append(["S1", "ctrl"])
    buf = io.BytesIO(); wb.save(buf)
    cands = rd.candidates_from_bytes("supp.xlsx", "", buf.getvalue())
    assert {c["name"] for c in cands} == {"supp.xlsx#DE", "supp.xlsx#meta"}
