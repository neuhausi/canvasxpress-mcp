"""Reconstruct a CanvasXpress chart from an uploaded image (the iOS Figure-Capture path).

Owned by the iOS Figure-Capture plan; the URL path lives in ``orchestrate``. The tier ladder here is
the image-only subset: Tier 1 first (a saved CanvasXpress PNG embeds its exact {data, config}), else
Tier 2 vision (``extract`` -> ``build_from_normalized``). There is no Tier 3 — a photo carries no
data-table link. Bytes are processed in memory and never stored, logged or echoed back.
"""

from cx_figure import tier1
from cx_figure.build_from_normalized import build as build_norm

# Magic-byte signatures for formats the vision providers do not accept; the app always sends JPEG,
# so a HEIC body is a client bug and is rejected with a clear message rather than silently failing.
_HEIC_BRANDS = (b"heic", b"heix", b"heis", b"hevc", b"mif1", b"msf1", b"heif")


def _is_heic(image_bytes) -> bool:
    """True for an ISO-BMFF HEIC/HEIF container (``....ftyp<brand>``)."""
    if len(image_bytes) < 12 or image_bytes[4:8] != b"ftyp":
        return False
    return image_bytes[8:12].lower() in _HEIC_BRANDS


def reconstruct_from_image(image_bytes, media_type="image/jpeg", caption=None,
                           want_dashboard=False, extractor=None):
    """Reconstruct a chart image. Returns {data?, config?, declined?, provenance, dashboard_spec?}.

    Args:
        image_bytes: the raw image (JPEG/PNG). HEIC is rejected.
        media_type: the uploaded content type (passed to the vision provider when Tier 1 misses).
        caption: an optional user-supplied hint for titles/units only (never a source of values).
        want_dashboard: also return a single-panel canvasxpress-dashboards spec.
        extractor: test seam — a callable(image_bytes, caption, media_type) -> extract() result.

    Raises:
        ValueError on a HEIC body (the one hard input error; everything else is returned, not raised).
    """
    if _is_heic(image_bytes):
        raise ValueError("HEIC is not supported; send a JPEG or PNG")

    prov = {"source": "image", "figure": "uploaded image"}

    # Tier 1 — a saved CanvasXpress PNG round-trips exactly; a screenshot or photo will not decode,
    # and a password-protected figure reports encrypted and falls through to vision.
    decoded = tier1.decode(image_bytes)
    if decoded and "encrypted" not in decoded:
        prov.update(tier=1, method="embedded", confidence="exact")
        out = {"data": decoded["data"], "config": decoded["config"], "provenance": prov}
        return _with_dashboard(out, want_dashboard)
    if decoded and decoded.get("encrypted"):
        prov["note"] = "embedded data is password-protected"

    # Tier 2 — vision reconstruction from the pixels.
    extract = extractor or (lambda img, cap, mt: __import__(
        "cx_figure.extract", fromlist=["extract"]).extract(img, caption=cap or "", media_type=mt))
    res = extract(image_bytes, caption, media_type)
    if res.get("usage"):
        prov["_llm_usage"] = res["usage"]
    norm = res["normalized"]
    if res.get("declined"):
        prov.update(tier=2, method="vision", confidence="low", declined=norm.get("graphType"))
        return {"declined": norm.get("graphType"), "provenance": prov}
    built = build_norm(norm)
    if built.get("declined"):
        prov.update(tier=2, method="vision", confidence="low", declined=built["declined"])
        return {"declined": built["declined"], "provenance": prov}
    titled = bool(norm.get("xLabel") or norm.get("yLabel"))
    prov.update(tier=2, method="vision", confidence="medium" if titled else "low")
    out = {"data": built["data"], "config": built["config"], "provenance": prov}
    return _with_dashboard(out, want_dashboard)


def _with_dashboard(out, want_dashboard):
    if want_dashboard and "data" in out:
        from cx_figure.to_dashboard_spec import to_spec
        out["dashboard_spec"] = to_spec({"data": out["data"], "config": out["config"],
                                         "provenance": out["provenance"]})
    return out
