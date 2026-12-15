"""Adapter: seaborn-style request -> CanvasXpress figure, for the MCP tool.

The heavy lifting lives in the user-owned ``canvasxpress-seaborn`` integration package
(``canvasxpress_seaborn.convert``); this module only validates the requested plot kind,
rebuilds a DataFrame from the structured wire payload, and dispatches. No code is
executed — input is data, mirroring ``cx_migrate.plotly_to_canvasxpress``.
"""

# The seaborn functions this tool exposes (names resolved lazily so the server still
# loads if the optional integration package is not installed on this host).
_KIND_NAMES = ("boxplot", "violinplot", "heatmap", "clustermap", "scatterplot")


def _converter(kind):
    """Return the ``canvasxpress_seaborn.convert`` function for ``kind``, or None."""
    if kind not in _KIND_NAMES:
        return None
    from canvasxpress_seaborn import convert as _convert
    return getattr(_convert, kind)


def seaborn_to_canvasxpress(kind, data, **options):
    """Convert a seaborn-style call to the CanvasXpress migration contract.

    Args:
        kind: one of ``boxplot``, ``violinplot``, ``heatmap``, ``clustermap``,
            ``scatterplot``.
        data: the DataFrame as a structured payload — either
            ``{"columns": [...], "records": [[...], ...]}`` (long/wide table) or a dict of
            column -> list. For ``heatmap``/``clustermap`` a wide numeric table is expected.
        **options: the seaborn mapping kwargs (``x``, ``y``, ``hue``, ``order``, ...).

    Returns:
        ``{"graphType", "data", "config", "unsupported"}``.
    """
    converter = _converter(kind)
    if converter is None:
        return {
            "graphType": None,
            "data": {},
            "config": {},
            "unsupported": ["kind=%r (expected one of %s)" % (kind, ", ".join(_KIND_NAMES))],
        }
    return converter(data, **(options or {}))
