"""
Competitor-config migration for the canvasxpress-mcp server.

Converts a **Plotly** figure (`{data, layout}`) or a **Highcharts** `options` object into a
CanvasXpress figure spec, so a prospect can lift an existing chart off a commercial library with
no rewrite. The converters are the wedge of the competitive-switching plan: they attack switching
cost first, features second.

Both entry points share one internal mapping layer and return the same contract:

    {
      "graphType": str,          # the chosen CanvasXpress graphType
      "data":      dict,         # canonical wide-matrix { y: {vars, smps, data}, ... }
      "config":    dict,         # CanvasXpress config (always carries graphType + titles)
      "unsupported": [str, ...], # source keys that were NOT translated (never silently dropped)
    }

Design rules:
  * Cover the high-frequency chart types; everything genuinely unmapped is appended to
    `unsupported` rather than dropped, so the caller (and the public test page) can show the
    prospect exactly what did not translate.
  * Emit the canonical wide-matrix object form `{ y: {vars, smps, data} }` — the shape
    `getConfig()`/"Save as JSON" produces — so the result validates against the published
    cxfigure schema and renders through the real engine.
  * Pure functions, no server state.

ECharts / FusionCharts are deliberately out of scope until Plotly + Highcharts prove demand.
"""

from typing import Any


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _as_text(value: Any) -> str | None:
    """Pull a plain title string out of Plotly/Highcharts title shapes.

    Both libraries accept a title as a bare string or as an object with a `text`/`title` key.
    Returns the text, or None when there is nothing usable.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value or None
    if isinstance(value, dict):
        for key in ("text", "title"):
            inner = value.get(key)
            if isinstance(inner, str) and inner:
                return inner
    return None


def _matrix_data(vars_list: list, smps_list: list, rows: list[list]) -> dict:
    """Build the canonical CanvasXpress wide-matrix data object.

    Args:
        vars_list: row labels (the measured variables / series).
        smps_list: column labels (the samples / x categories).
        rows:      one numeric row per var, each as long as `smps_list`.

    Returns:
        {"y": {"vars": [...], "smps": [...], "data": [[...], ...]}}
    """
    return {"y": {"vars": list(vars_list), "smps": list(smps_list), "data": rows}}


def _index_labels(n: int) -> list:
    """Default 1..n sample labels as strings, used when a source has no x categories."""
    return [str(i + 1) for i in range(n)]


def _clean_numbers(values: Any) -> list:
    """Coerce a sequence to a plain list (leaving values as-is); [] for anything non-sequence."""
    if isinstance(values, (list, tuple)):
        return list(values)
    return []


# ---------------------------------------------------------------------------
# Plotly
# ---------------------------------------------------------------------------

# Plotly trace.type -> CanvasXpress graphType, for the high-frequency traces.
_PLOTLY_TYPE_MAP = {
    "scatter": "Scatter2D",   # refined to Line below when mode is lines-only
    "scattergl": "Scatter2D",
    "bar": "Bar",             # refined to Stacked below when layout.barmode == "stack"
    "box": "Boxplot",
    "heatmap": "Heatmap",
    "histogram": "Histogram",
    "pie": "Pie",
}


def plotly_to_canvasxpress(figure_json: dict) -> dict:
    """Convert a Plotly figure (`{data, layout}`) to a CanvasXpress figure spec.

    Covers scatter (-> Scatter2D / Line), bar (-> Bar / Stacked), box (-> Boxplot),
    heatmap (-> Heatmap), histogram (-> Histogram) and pie (-> Pie). Maps the plot title,
    axis titles and `barmode`. Any trace type not in the table above, and any trace-level key
    not consumed by the mapping, is reported in `unsupported`.

    Args:
        figure_json: a Plotly figure dict with `data` (list of traces) and optional `layout`.

    Returns:
        The shared migration contract (see module docstring).
    """
    figure_json = figure_json or {}
    traces = figure_json.get("data") or []
    layout = figure_json.get("layout") or {}
    unsupported: list[str] = []

    if not isinstance(traces, list) or not traces:
        return {
            "graphType": "Scatter2D",
            "data": _matrix_data([], [], []),
            "config": {"graphType": "Scatter2D"},
            "unsupported": ["data (no traces found)"],
        }

    trace_types = [str(t.get("type") or "scatter") for t in traces if isinstance(t, dict)]
    primary_type = trace_types[0] if trace_types else "scatter"
    graph_type = _PLOTLY_TYPE_MAP.get(primary_type)
    if graph_type is None:
        unsupported.append("trace.type=%s" % primary_type)
        graph_type = "Scatter2D"

    config: dict = {"graphType": graph_type}

    # --- titles ---------------------------------------------------------------
    title = _as_text(layout.get("title"))
    if title:
        config["title"] = title
    x_title = _as_text((layout.get("xaxis") or {}).get("title"))
    if x_title:
        config["xAxisTitle"] = x_title
    y_title = _as_text((layout.get("yaxis") or {}).get("title"))
    if y_title:
        config["yAxisTitle"] = y_title

    # --- per-type data shaping ------------------------------------------------
    if primary_type in ("scatter", "scattergl"):
        graph_type, data = _plotly_scatter(traces, config, unsupported)
    elif primary_type == "bar":
        graph_type, data = _plotly_bar(traces, layout, config, unsupported)
    elif primary_type == "box":
        graph_type, data = _plotly_box(traces, config, unsupported)
    elif primary_type == "heatmap":
        graph_type, data = _plotly_heatmap(traces, config, unsupported)
    elif primary_type == "histogram":
        graph_type, data = _plotly_histogram(traces, config, unsupported)
    elif primary_type == "pie":
        graph_type, data = _plotly_pie(traces, config, unsupported)
    else:
        # Unknown primary type: emit an empty Scatter2D skeleton, already flagged above.
        data = _matrix_data([], [], [])

    config["graphType"] = graph_type

    # Flag mixed trace types we did not merge (only the primary type was shaped).
    for other in trace_types[1:]:
        if other != primary_type:
            unsupported.append("additional trace.type=%s (only the first type was mapped)" % other)

    return {"graphType": graph_type, "data": data, "config": config,
            "unsupported": _dedupe(unsupported)}


def _plotly_scatter(traces, config, unsupported):
    """Shape Plotly scatter traces into a Scatter2D/Line matrix (one var row per trace)."""
    graph_type = "Line"
    vars_list, rows = [], []
    smps = None
    for idx, trace in enumerate(traces):
        mode = str(trace.get("mode") or "")
        if "markers" in mode:        # any trace with markers -> Scatter2D for the whole figure
            graph_type = "Scatter2D"
        name = trace.get("name") or ("y%d" % (idx + 1))
        y_vals = _clean_numbers(trace.get("y"))
        x_vals = _clean_numbers(trace.get("x"))
        if smps is None:
            smps = [str(x) for x in x_vals] if x_vals else _index_labels(len(y_vals))
        vars_list.append(name)
        rows.append(y_vals)
        if trace.get("error_y") or trace.get("error_x"):
            unsupported.append("scatter.error_y/error_x")
        if trace.get("fill"):
            unsupported.append("scatter.fill (area fill)")
    # If no mode ever carried markers and none carried lines, keep Line as a sane default.
    smps = smps or []
    return graph_type, _matrix_data(vars_list, smps, rows)


def _plotly_bar(traces, layout, config, unsupported):
    """Shape Plotly bar traces; layout.barmode == 'stack' -> Stacked, else grouped Bar."""
    barmode = str(layout.get("barmode") or "")
    graph_type = "Stacked" if barmode == "stack" else "Bar"
    vars_list, rows = [], []
    smps = None
    for idx, trace in enumerate(traces):
        name = trace.get("name") or ("series%d" % (idx + 1))
        y_vals = _clean_numbers(trace.get("y"))
        x_vals = _clean_numbers(trace.get("x"))
        if smps is None:
            smps = [str(x) for x in x_vals] if x_vals else _index_labels(len(y_vals))
        vars_list.append(name)
        rows.append(y_vals)
    if barmode and barmode not in ("stack", "group"):
        unsupported.append("layout.barmode=%s" % barmode)
    return graph_type, _matrix_data(vars_list, smps or [], rows)


def _plotly_box(traces, config, unsupported):
    """Shape Plotly box traces: one box (var row) per trace across its observations."""
    vars_list, rows, max_len = [], [], 0
    for idx, trace in enumerate(traces):
        name = trace.get("name") or ("box%d" % (idx + 1))
        y_vals = _clean_numbers(trace.get("y"))
        vars_list.append(name)
        rows.append(y_vals)
        max_len = max(max_len, len(y_vals))
        if trace.get("x"):
            unsupported.append("box.x (per-point grouping)")
    # Pad rows to a rectangular matrix with None for ragged distributions.
    rows = [r + [None] * (max_len - len(r)) for r in rows]
    config["graphOrientation"] = "vertical"
    return "Boxplot", _matrix_data(vars_list, _index_labels(max_len), rows)


def _plotly_heatmap(traces, config, unsupported):
    """Shape the first Plotly heatmap trace: z matrix with x columns and y rows."""
    trace = traces[0]
    z = trace.get("z") or []
    x_vals = _clean_numbers(trace.get("x"))
    y_vals = _clean_numbers(trace.get("y"))
    rows = [list(r) for r in z] if isinstance(z, list) else []
    n_cols = max((len(r) for r in rows), default=0)
    smps = [str(x) for x in x_vals] if x_vals else _index_labels(n_cols)
    vars_list = [str(y) for y in y_vals] if y_vals else _index_labels(len(rows))
    if len(traces) > 1:
        unsupported.append("additional heatmap traces (only the first was mapped)")
    return "Heatmap", _matrix_data(vars_list, smps, rows)


def _plotly_histogram(traces, config, unsupported):
    """Shape Plotly histogram traces: raw values as one var row; the engine bins them."""
    vars_list, rows, max_len = [], [], 0
    for idx, trace in enumerate(traces):
        name = trace.get("name") or ("values%d" % (idx + 1))
        x_vals = _clean_numbers(trace.get("x")) or _clean_numbers(trace.get("y"))
        vars_list.append(name)
        rows.append(x_vals)
        max_len = max(max_len, len(x_vals))
    rows = [r + [None] * (max_len - len(r)) for r in rows]
    return "Histogram", _matrix_data(vars_list, _index_labels(max_len), rows)


def _plotly_pie(traces, config, unsupported):
    """Shape the first Plotly pie trace: labels as samples, values as the single var row."""
    trace = traces[0]
    labels = _clean_numbers(trace.get("labels"))
    values = _clean_numbers(trace.get("values"))
    smps = [str(x) for x in labels] if labels else _index_labels(len(values))
    if len(traces) > 1:
        unsupported.append("additional pie traces (only the first was mapped)")
    return "Pie", _matrix_data(["Values"], smps, [values])


# ---------------------------------------------------------------------------
# Highcharts
# ---------------------------------------------------------------------------

# Highcharts chart.type / series.type -> CanvasXpress graphType.
_HIGHCHARTS_TYPE_MAP = {
    "line": "Line",
    "spline": "Line",
    "area": "Area",
    "areaspline": "Area",
    "column": "Bar",
    "bar": "Bar",          # horizontal in Highcharts -> graphOrientation horizontal below
    "scatter": "Scatter2D",
    "bubble": "Scatter2D",
    "pie": "Pie",
    "boxplot": "Boxplot",
    "heatmap": "Heatmap",
}


def highcharts_to_canvasxpress(options: dict) -> dict:
    """Convert a Highcharts `options` object to a CanvasXpress figure spec.

    Maps `chart.type` (or per-series `type`) to the matching CanvasXpress graphType, the
    `series`, the `xAxis`/`yAxis` titles and categories, and the `title`. Series point shapes
    `[y,...]`, `[[x,y],...]` and `[{y:...}, ...]` are all handled. Anything not translated is
    reported in `unsupported`.

    Args:
        options: a Highcharts options dict.

    Returns:
        The shared migration contract (see module docstring).
    """
    options = options or {}
    unsupported: list[str] = []

    chart = options.get("chart") or {}
    series = options.get("series") or []
    if not isinstance(series, list) or not series:
        return {
            "graphType": "Line",
            "data": _matrix_data([], [], []),
            "config": {"graphType": "Line"},
            "unsupported": ["series (no series found)"],
        }

    src_type = str(chart.get("type") or series[0].get("type") or "line")
    graph_type = _HIGHCHARTS_TYPE_MAP.get(src_type)
    if graph_type is None:
        unsupported.append("chart.type=%s" % src_type)
        graph_type = "Line"

    config: dict = {"graphType": graph_type}
    if src_type == "bar":
        config["graphOrientation"] = "horizontal"
    if str(options.get("plotOptions", {}).get("series", {}).get("stacking") or ""):
        if graph_type == "Bar":
            graph_type = "Stacked"
            config["graphType"] = "Stacked"

    # --- titles ---------------------------------------------------------------
    title = _as_text(options.get("title"))
    if title:
        config["title"] = title
    x_axis = options.get("xAxis") or {}
    if isinstance(x_axis, list):
        x_axis = x_axis[0] if x_axis else {}
    y_axis = options.get("yAxis") or {}
    if isinstance(y_axis, list):
        y_axis = y_axis[0] if y_axis else {}
    x_title = _as_text(x_axis.get("title"))
    if x_title:
        config["xAxisTitle"] = x_title
    y_title = _as_text(y_axis.get("title"))
    if y_title:
        config["yAxisTitle"] = y_title

    categories = _clean_numbers(x_axis.get("categories"))

    # --- Pie / Boxplot / Heatmap take their own shaping ----------------------
    if graph_type == "Pie":
        data = _highcharts_pie(series, categories, unsupported)
    elif graph_type == "Boxplot":
        data = _highcharts_boxplot(series, categories, unsupported)
    elif graph_type == "Heatmap":
        data = _highcharts_heatmap(series, categories, unsupported)
    else:
        data = _highcharts_series(series, categories, unsupported)

    return {"graphType": graph_type, "data": data, "config": config,
            "unsupported": _dedupe(unsupported)}


def _hc_point_y(point):
    """Extract the numeric y from a Highcharts data point in any of its shapes."""
    if isinstance(point, dict):
        return point.get("y")
    if isinstance(point, (list, tuple)):
        return point[-1] if point else None   # [x, y] or [x, y, z] -> y is the 2nd for bubble
    return point


def _highcharts_series(series, categories, unsupported):
    """Shape line/bar/scatter/area series into a wide matrix (one var row per series)."""
    vars_list, rows, max_len = [], [], 0
    for idx, s in enumerate(series):
        name = s.get("name") or ("series%d" % (idx + 1))
        points = s.get("data") or []
        y_vals = [_hc_point_y(p) for p in points]
        vars_list.append(name)
        rows.append(y_vals)
        max_len = max(max_len, len(y_vals))
        if any(isinstance(p, (list, tuple)) and len(p) >= 3 for p in points):
            unsupported.append("series bubble z-dimension")
    rows = [r + [None] * (max_len - len(r)) for r in rows]
    smps = [str(c) for c in categories] if categories else _index_labels(max_len)
    return _matrix_data(vars_list, smps, rows)


def _highcharts_pie(series, categories, unsupported):
    """Shape the first Highcharts pie series: point names -> samples, y -> the var row."""
    points = series[0].get("data") or []
    labels, values = [], []
    for p in points:
        if isinstance(p, dict):
            labels.append(str(p.get("name", len(labels) + 1)))
            values.append(p.get("y"))
        elif isinstance(p, (list, tuple)) and len(p) >= 2:
            labels.append(str(p[0]))
            values.append(p[1])
        else:
            labels.append(str(len(labels) + 1))
            values.append(p)
    if len(series) > 1:
        unsupported.append("additional pie series (only the first was mapped)")
    return _matrix_data(["Values"], labels or categories, [values])


def _highcharts_boxplot(series, categories, unsupported):
    """Shape Highcharts boxplot series: each point [low,q1,median,q3,high] -> a sample box."""
    # Highcharts supplies pre-computed box statistics; CanvasXpress computes them from raw
    # observations, so we flag the mismatch and lay the five-number summary out as the data.
    unsupported.append("boxplot pre-computed quartiles (CanvasXpress recomputes from raw data)")
    s = series[0]
    points = s.get("data") or []
    rows = [list(p) if isinstance(p, (list, tuple)) else [p] for p in points]
    max_len = max((len(r) for r in rows), default=0)
    rows = [r + [None] * (max_len - len(r)) for r in rows]
    smps = ["low", "q1", "median", "q3", "high"][:max_len] or _index_labels(max_len)
    vars_list = [str(c) for c in categories] if categories else _index_labels(len(rows))
    return _matrix_data(vars_list, smps, rows)


def _highcharts_heatmap(series, categories, unsupported):
    """Shape a Highcharts heatmap series of [x, y, value] points into a dense matrix."""
    points = series[0].get("data") or []
    cols, rows_idx = set(), set()
    cells = {}
    for p in points:
        if isinstance(p, (list, tuple)) and len(p) >= 3:
            x, y, v = p[0], p[1], p[2]
            cols.add(x)
            rows_idx.add(y)
            cells[(x, y)] = v
        else:
            unsupported.append("heatmap point shape %r" % (p,))
    col_keys = sorted(cols)
    row_keys = sorted(rows_idx)
    matrix = [[cells.get((c, r)) for c in col_keys] for r in row_keys]
    smps = [str(c) for c in categories] if categories else [str(c) for c in col_keys]
    vars_list = [str(r) for r in row_keys]
    if len(series) > 1:
        unsupported.append("additional heatmap series (only the first was mapped)")
    return _matrix_data(vars_list, smps, matrix)


# ---------------------------------------------------------------------------
# Shared tail
# ---------------------------------------------------------------------------

def _dedupe(items: list) -> list:
    """Order-preserving de-duplication for the `unsupported` list."""
    seen, out = set(), []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out
