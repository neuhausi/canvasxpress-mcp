"""Adapter: scanpy-style request -> CanvasXpress figure, for the MCP tool.

Raw AnnData must not pass through the model, so the wire ``payload`` carries the
already-derived arrays each plot needs (coordinates, per-group matrices, value lists,
ranking names+scores). This module shapes those arrays into the CanvasXpress migration
contract. No code is executed.
"""

_KIND_NAMES = ("umap", "dotplot", "violin", "heatmap", "rank_genes_groups")


def _umap(payload):
    coords = payload.get("coords") or []
    color = payload.get("color")
    color_name = payload.get("color_name", "color")
    # Points (cells) are VARIABLES; UMAP1/UMAP2 are the two SAMPLES; data is n_cells x 2.
    points = [str(i) for i in range(len(coords))]
    data = {"y": {"vars": points, "smps": ["UMAP1", "UMAP2"],
                  "data": [[row[0], row[1]] for row in coords]}}
    config = {"graphType": "Scatter2D", "xAxis": ["UMAP1"], "yAxis": ["UMAP2"]}
    if color is not None:
        data["z"] = {color_name: list(color)}
        config["colorBy"] = color_name
    return {"graphType": "Scatter2D", "data": data, "config": config, "unsupported": []}


def _dotplot(payload):
    genes = payload.get("genes") or []
    groups = payload.get("groups") or []
    # Multidimensional Heatmap: color = mean (data), size = fraction (data2 via sizeByData).
    data = {"y": {"vars": genes, "smps": groups,
                  "data": payload.get("mean") or [], "data2": payload.get("fraction") or []}}
    config = {"graphType": "Heatmap", "sizeByData": "data2", "sizeBy": "Fraction expressing",
              "sizeByContinuous": True,
              "colorSpectrum": ["#f7fbff", "#9ecae1", "#2171b5", "#08306b"],
              "variablesClustered": True}
    return {"graphType": "Heatmap", "data": data, "config": config, "unsupported": []}


def _violin(payload):
    genes = payload.get("genes") or []
    smps = payload.get("cells") or [str(i) for i in range(len(((payload.get("values") or [[]]))[0]))]
    data = {"y": {"vars": genes, "smps": smps, "data": payload.get("values") or []}}
    config = {"graphType": "Boxplot", "showViolinBoxplot": True}
    if payload.get("groupby") is not None:
        data["x"] = {payload["groupby"]: list(payload.get("group_values") or [])}
        config["groupingFactors"] = [payload["groupby"]]
    return {"graphType": "Boxplot", "data": data, "config": config, "unsupported": []}


def _heatmap(payload):
    genes = payload.get("genes") or []
    cells = payload.get("cells") or []
    data = {"y": {"vars": genes, "smps": cells, "data": payload.get("values") or []}}
    config = {"graphType": "Heatmap"}
    if payload.get("groupby") is not None:
        data["x"] = {payload["groupby"]: list(payload.get("group_values") or [])}
        config["smpOverlays"] = [payload["groupby"]]
    return {"graphType": "Heatmap", "data": data, "config": config, "unsupported": []}


def _rank_genes_groups(payload):
    smps, labels, scores = [], [], []
    for group, entries in (payload.get("groups") or {}).items():
        for gene, score in entries:
            smps.append("%s:%s" % (group, gene))
            labels.append(group)
            scores.append(score)
    data = {"y": {"vars": ["score"], "smps": smps, "data": [scores]},
            "x": {"group": labels}}
    return {"graphType": "Bar", "data": data,
            "config": {"graphType": "Bar", "groupingFactors": ["group"]}, "unsupported": []}


_DISPATCH = {
    "umap": _umap,
    "dotplot": _dotplot,
    "violin": _violin,
    "heatmap": _heatmap,
    "rank_genes_groups": _rank_genes_groups,
}


def scanpy_to_canvasxpress(kind, payload):
    """Convert a scanpy-style array payload to the CanvasXpress migration contract.

    Args:
        kind: one of umap, dotplot, violin, heatmap, rank_genes_groups.
        payload: the already-derived arrays for that plot (see the per-kind helpers;
            e.g. umap -> {"coords": [[x,y],...], "color": [...], "color_name": str}).

    Returns:
        ``{"graphType", "data", "config", "unsupported"}``.
    """
    handler = _DISPATCH.get(kind)
    if handler is None:
        return {"graphType": None, "data": {}, "config": {},
                "unsupported": ["kind=%r (expected one of %s)" % (kind, ", ".join(_KIND_NAMES))]}
    return handler(payload or {})
