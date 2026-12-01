"""Python port of the JS buildFromNormalized() (prototype round-trip page).

Builds a CanvasXpress {data, config} from a normalized chart extraction. Byte-identical to the JS
original on all eleven sample normalized specs (gated by tests/figure/test_build_parity.py). The JS
copy stays canonical for the published artifact; any change to one must be mirrored in the other and
the parity gate re-run.

Volcano / KM are declined (their data cannot be read from a picture) — the JS page declines them
before calling the builder; here build() returns {"declined": <graphType>} for them.
"""


def _num(value):
    """Match JS JSON.stringify number output: integer-valued numbers emit as int (no trailing .0),
    so e.g. 6.0 -> 6 (JS writes "6", not "6.0"). Non-integers stay float."""
    f = float(value)
    i = int(f)
    return i if f == i else f


def _box_points(b):
    # Synthesize 40 points reproducing a 5-number summary: 10 evenly-spread per IQR segment.
    segs = [(b["min"], b["q1"]), (b["q1"], b["median"]), (b["median"], b["q3"]), (b["q3"], b["max"])]
    pts = []
    for lo, hi in segs:
        lo = float(lo); hi = float(hi)
        for i in range(10):
            pts.append(lo + (hi - lo) * (i / 9))
    return pts


DECLINED = {"Volcano", "KM"}


def build(norm):
    """Return {data, config} for a supported chart, or {"declined": graphType} for Volcano/KM.
    Raises ValueError on an unhandled/incomplete shape (mirrors the JS throw)."""
    if not isinstance(norm, dict):
        raise ValueError("not an object")
    g = norm.get("graphType")
    if g in DECLINED:
        return {"declined": g}
    title = norm["title"] if isinstance(norm.get("title"), str) else ""
    x_label = norm["xLabel"] if isinstance(norm.get("xLabel"), str) else ""
    y_label = norm["yLabel"] if isinstance(norm.get("yLabel"), str) else ""

    if g == "Scatter2D":
        pts = norm.get("points")
        if not isinstance(pts, list) or not pts:
            raise ValueError("no points")
        ids, rows, ser = [], [], []
        for i, p in enumerate(pts):
            ids.append("p" + str(i))
            rows.append([_num(p["x"]), _num(p["y"])])
            ser.append(str("series" if p.get("series") is None else p["series"]))
        uniq = {}
        for s in ser:
            uniq[s] = 1
        n = len(uniq)
        return {
            "data": {"y": {"vars": ids, "smps": ["x", "y"], "data": rows}, "z": {"Series": ser}},
            "config": {"graphType": "Scatter2D", "xAxis": ["x"], "yAxis": ["y"],
                       "colorBy": "Series" if n > 1 else None, "title": title,
                       "xAxisTitle": x_label, "yAxisTitle": y_label, "showLegend": n > 1},
        }

    if g == "Boxplot":
        boxes = norm.get("boxes")
        if not isinstance(boxes, list) or not boxes:
            raise ValueError("no boxes")
        bsmps, brow, bgrp, border, idx = [], [], [], [], 0
        for bi, box in enumerate(boxes):
            name = str(("group " + str(bi + 1)) if box.get("group") is None else box["group"])
            border.append(name)
            for p in _box_points(box):
                bsmps.append("o" + str(idx)); idx += 1
                brow.append(_num(p)); bgrp.append(name)
        return {
            "data": {"y": {"vars": ["value"], "smps": bsmps, "data": [brow]}, "x": {"Group": bgrp}},
            "config": {"graphType": "Boxplot", "groupingFactors": ["Group"], "colorBy": "Group",
                       "title": title, "smpTitle": x_label, "xAxisTitle": y_label,
                       "showLegend": len(boxes) > 1, "groupingFactorLevelsOrder": {"Group": border}},
        }

    if g == "Heatmap":
        rows, cols, mx = norm.get("rows"), norm.get("cols"), norm.get("matrix")
        if not (isinstance(rows, list) and rows and isinstance(cols, list) and cols and isinstance(mx, list)):
            raise ValueError("incomplete heatmap")
        mdata = [[_num((mx[r] if isinstance(mx[r], list) else [])[c]) for r in range(len(rows))]
                 for c in range(len(cols))]
        return {
            "data": {"y": {"vars": [str(c) for c in cols], "smps": [str(r) for r in rows], "data": mdata}},
            "config": {"graphType": "Heatmap", "title": title},
        }

    if g == "Pie":
        pcats, pser = norm.get("categories"), norm.get("series")
        if not isinstance(pcats, list) or not pcats:
            raise ValueError("no categories")
        if not isinstance(pser, list) or not pser or not isinstance(pser[0].get("values"), list):
            raise ValueError("no values")
        return {
            "data": {"y": {"vars": [str(c) for c in pcats], "smps": ["value"],
                           "data": [[_num(v)] for v in pser[0]["values"]]}},
            "config": {"graphType": "Pie", "title": title, "xAxis": ["value"], "showLegend": True,
                       "showPieSampleLabel": False, "pieSegmentLabels": "outside", "pieSegmentPrecision": 0},
        }

    if g in ("Bar", "Line", "Area", "Stacked", "Dotplot"):
        cats, series = norm.get("categories"), norm.get("series")
        if not isinstance(cats, list) or not cats:
            raise ValueError("no categories")
        if not isinstance(series, list) or not series:
            raise ValueError("no series")
        vars_, rows = [], []
        for k, s in enumerate(series):
            vars_.append(str(("series " + str(k + 1)) if s.get("name") is None else s["name"]))
            rows.append([_num(v) for v in s["values"]] if isinstance(s.get("values"), list) else [])
        return {
            "data": {"y": {"vars": vars_, "smps": [str(c) for c in cats], "data": rows}},
            "config": {"graphType": g, "title": title, "smpTitle": x_label, "xAxisTitle": y_label,
                       "showLegend": len(vars_) > 1},
        }

    raise ValueError("unsupported graphType: " + str(g))
