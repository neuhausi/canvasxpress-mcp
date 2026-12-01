"""Read a chart image into a normalized spec (Tier-2 vision). The caption is a HINT for titles,
units and group names only — never a source of values (those come from the pixels)."""

import json
import os
import re

# The NORMALIZED_SPEC instruction, mirrored from the prototype round-trip page's Tier-2 prompt.
NORMALIZED_SPEC = (
    'Extract this chart image into a normalized JSON object and reply with ONLY that JSON.\n'
    'Choose "graphType" to match the chart, then include ONLY the fields that type uses:\n'
    '{\n'
    '  "graphType": "Bar" | "Line" | "Area" | "Stacked" | "Dotplot" | "Scatter2D" | "Pie" | "Boxplot" | "Heatmap" | "Volcano" | "KM",\n'
    '  "title": string, "xLabel": string, "yLabel": string,\n'
    '  // Bar / Line / Area / Stacked / Dotplot:\n'
    '  "categories": [string],\n'
    '  "series": [ { "name": string, "values": [number] } ],\n'
    '  // Scatter2D:\n'
    '  "points": [ { "series": string, "x": number, "y": number } ],\n'
    '  // Pie: use "categories" (slice labels) and ONE "series" whose values are the slice amounts\n'
    '  // Boxplot (read the five marks per box):\n'
    '  "boxes": [ { "group": string, "min": number, "q1": number, "median": number, "q3": number, "max": number } ],\n'
    '  // Heatmap:\n'
    '  "rows": [string], "cols": [string], "matrix": [[number]]\n'
    '}\n'
    'Guidance on type: grouped bars -> "Bar"; bars stacked on top of each other -> "Stacked"; '
    'filled trend -> "Area"; stacked dots -> "Dotplot"; lines -> "Line"; a cloud of dots -> "Scatter2D"; '
    'slices -> "Pie"; box-and-whisker -> "Boxplot"; a colored grid -> "Heatmap"; '
    'a dense fold-change vs -log10(p) cloud with cutoff lines -> "Volcano"; stepped survival curves over time -> "KM".\n'
    'For "Volcano" or "KM" set ONLY graphType and title (their data cannot be read from a picture, so omit all other fields). '
    'For every other type, read values as accurately as you can from the axes, gridlines, labels and legend; approximate between gridlines. '
    'Use legend names for series, or "series" for a single unlabeled one. Omit every field that does not apply to the chosen graphType.'
)

DECLINED = {"Volcano", "KM"}


def _model():
    # Pin the fidelity-relevant model; default to the server's configured model.
    from llm_providers import MODEL
    return os.environ.get("CX_FIGURE_MODEL") or MODEL


def _parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in model reply")
    return json.loads(text[start:end + 1])


def extract(image_bytes, caption="", media_type="image/png", model=None):
    """Return {normalized, declined}. `declined` is True for Volcano/KM (no readable data)."""
    from llm_providers import complete
    user = NORMALIZED_SPEC
    if caption:
        user += ("\n\nThe figure caption is: " + caption.strip() +
                 "\nUse it for axis titles, units and group names where the image is ambiguous; "
                 "never invent values from it.")
    text, usage = complete(
        system="You are a precise chart-digitizing assistant.",
        user=user,
        model=model or _model(),
        temperature=0.0,
        max_tokens=2000,
        images=[{"bytes": image_bytes, "media_type": media_type}],
    )
    norm = _parse_json(text)
    return {"normalized": norm, "declined": norm.get("graphType") in DECLINED, "usage": usage}
