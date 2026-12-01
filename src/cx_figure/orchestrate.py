"""Run the reconstruction tier ladder and return {data, config, provenance}.

Ladder: Tier 1 (exact — data embedded in the PNG) -> Tier 3 (rebuild a volcano/KM from the paper's
data table) -> Tier 2 (vision reconstruction from the pixels). Confidence is rule-derived, never
model-asserted.
"""

import re
import time

from cx_figure import fetch as cxfetch
from cx_figure import locate as cxlocate
from cx_figure import tier1
from cx_figure import resolve_data as rd
from cx_figure.build_from_normalized import build as build_norm

_VOLCANO_RE = re.compile(r"volcano|differential(?:ly)? express|log2?\s*fold", re.I)
_KM_RE = re.compile(r"kaplan|\bsurvival\b|progression[- ]free|overall survival|hazard ratio", re.I)


class FigureTimeout(RuntimeError):
    """Raised when the whole-call deadline is reached before a tier produced a result."""

    def __init__(self, stopped_at):
        super().__init__("timed out at %s" % stopped_at)
        self.stopped_at = stopped_at


def _past(deadline_ts):
    import time as _t
    return deadline_ts is not None and _t.monotonic() > deadline_ts


def _classify(caption):
    if _VOLCANO_RE.search(caption or ""):
        return "Volcano"
    if _KM_RE.search(caption or ""):
        return "KM"
    return None


def _strip_internal(built):
    built.pop("_dropped", None)
    return built


def reconstruct(url, figure, fetch=None, extractor=None, ask_llm=None, deadline_ts=None):
    """Reconstruct figure N at `url`. Returns {data?, config?, declined?, provenance}.

    deadline_ts (time.monotonic seconds) bounds the whole call: before each expensive stage the
    budget is checked and FigureTimeout(stopped_at) is raised if exceeded, so the call never hangs."""
    fetch = fetch or cxfetch._server_fetch()
    extract = extractor or (lambda img, caption: __import__(
        "cx_figure.extract", fromlist=["extract"]).extract(img, caption))

    prov = {"source_url": url, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    doc = cxfetch.fetch_document(url, fetch=fetch)
    prov["final_url"] = doc["final_url"]
    prov["licence"] = doc["licence"]
    prov["figure"] = figure

    if doc["kind"] == "pdf":
        from cx_figure import locate_pdf
        loc = locate_pdf.locate_figure_pdf(doc["bytes"], figure)
    else:
        html = doc["bytes"].decode("utf-8", errors="replace")
        loc = cxlocate.locate_figure(html, figure, doc["final_url"], fetch=fetch)
    caption = loc.get("caption", "")
    data_links = loc.get("data_links", [])
    image_bytes = loc["image_bytes"]
    prov["caption"] = caption[:200]

    # Tier 1 — exact payload embedded in the image.
    decoded = tier1.decode(image_bytes)
    if decoded and "encrypted" not in decoded:
        prov.update(tier=1, method="embedded", confidence="exact")
        return {"data": decoded["data"], "config": decoded["config"], "provenance": prov}
    if decoded and decoded.get("encrypted"):
        prov["note"] = "embedded data is password-protected"

    # Tier 3 — rebuild a volcano / KM from the paper's data table.
    graph_type = _classify(caption)
    if _past(deadline_ts):
        raise FigureTimeout("resolve_data")
    if graph_type and data_links:
        candidates = rd.resolve_links(data_links, fetch=fetch)
        best, scores = rd.select_table(candidates, figure, caption, graph_type)
        if best is not None:
            mapping = rd.map_columns(best, {"graphType": graph_type}, ask_llm=ask_llm)
            cutoffs = _caption_cutoffs(caption) if graph_type == "Volcano" else None
            built = _strip_internal(rd.build_from_table(best, mapping, graph_type,
                                                        title=caption[:80], cutoffs=cutoffs))
            prov.update(tier=3, method=mapping["method"], table=best["name"],
                        confidence="high" if mapping["method"] == "data" else "medium")
            return {"data": built["data"], "config": built["config"], "provenance": prov}
        prov["table_candidates"] = [name for _s, name in scores][:8]

    # Tier 2 — vision reconstruction from the pixels.
    if _past(deadline_ts):
        raise FigureTimeout("vision")
    res = extract(image_bytes, caption)
    if res.get("usage"):
        prov["_llm_usage"] = res["usage"]
    norm = res["normalized"]
    if res.get("declined"):
        prov.update(tier=2, method="vision", confidence="low",
                    declined=norm.get("graphType"))
        return {"declined": norm.get("graphType"), "provenance": prov}
    built = build_norm(norm)
    titled = bool(norm.get("xLabel") or norm.get("yLabel"))
    prov.update(tier=2, method="vision",
                confidence="medium" if titled else "low")
    return {"data": built["data"], "config": built["config"], "provenance": prov}


def _caption_cutoffs(caption):
    """Pull stated fold-change / p cutoffs from a volcano caption, if present."""
    out = {}
    fc = re.search(r"fold[- ]change[^0-9]{0,12}(\d+(?:\.\d+)?)", caption, re.I) or \
        re.search(r"\blog2?\s*fc[^0-9]{0,8}(\d+(?:\.\d+)?)", caption, re.I)
    if fc:
        v = float(fc.group(1))
        out["fc"] = [v, -v]
    p = re.search(r"(?:p\s*(?:value|adj)?|fdr|q)\s*[<=]\s*(0?\.\d+)", caption, re.I)
    if p:
        out["p"] = float(p.group(1))
    return out or None
