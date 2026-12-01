"""Locate "figure N" in a PDF-only article: the figure image (rasterised), its page, caption, and
data-availability links. Same output shape as the HTML locator (locate.py).

Uses pypdfium2 (pure wheel, no JVM). Finds the page whose text carries the "Figure N" caption, then
rasterises the page region ABOVE the caption at ~200 dpi — this yields a correct crop whether the
figure is a raster image XObject or vector drawing, so one path covers both.
"""

import io
import re

from cx_figure.locate import _ACCESSION_PATTERNS

_DPI = 200
_SCALE = _DPI / 72.0
# A CAPTION label, not an in-text citation: "Figure N." / "Fig N." / "Fig. N:" — the number is
# followed by a period or colon and (usually) a title. "(Fig 1)" / "Fig 1 shows" are citations and
# are deliberately NOT matched.
_CAP_RE_TMPL = r"(?:figure|fig)\.?\s*0*%d\s*[.:]"


def _require_pdfium():
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("figure reconstruction is not installed on this server "
                           "(pip install canvasxpress-mcp[figure])") from exc
    return pdfium


def _pdf_data_links(text):
    """Bare http(s) URLs + accession IDs in the PDF text, in order, de-duplicated."""
    links, seen = [], set()

    def add(v):
        v = v.strip().rstrip(".,);")
        if v and v not in seen and not re.search(r"\s", v):
            seen.add(v); links.append(v)

    for m in re.finditer(r"https?://[^\s)>\]]+", text):
        add(m.group(0))
    for pattern in _ACCESSION_PATTERNS:
        for m in re.finditer(pattern, text):
            add(m.group(0))
    return links


def _full_text(doc):
    parts = []
    for i in range(len(doc)):
        tp = doc[i].get_textpage()
        parts.append(tp.get_text_range())
        tp.close()
    return "\n".join(parts)


def _caption_charbox(textpage, n):
    """Return (char_index, (l, b, r, t)) of the 'Figure N' caption label on this page, or None."""
    text = textpage.get_text_range()
    m = re.search(_CAP_RE_TMPL % int(n), text, re.I)
    if not m:
        return None
    # Map the regex hit to a char box (search() gives robust char indices for the exact token).
    label = text[m.start():m.end()]
    searcher = textpage.search(label, match_case=False)
    found = searcher.get_next()
    searcher.close()
    idx = found[0] if found else m.start()
    try:
        box = textpage.get_charbox(idx)   # (left, bottom, right, top) in page points
    except Exception:  # noqa: BLE001
        return None
    return idx, box, text[m.start():m.start() + 300]


def locate_figure_pdf(pdf_bytes, n):
    """Resolve figure N in a PDF. Returns {image_bytes(PNG), page, bbox, caption, data_links}.

    page is 1-based. bbox is the caption's rectangle in full-page 200-dpi pixels (top-left origin):
    [left, top, right, bottom]."""
    pdfium = _require_pdfium()
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        for i in range(len(doc)):
            page = doc[i]
            tp = page.get_textpage()
            hit = _caption_charbox(tp, n)
            tp.close()
            if not hit:
                continue
            _idx, (l, b, r, t), caption = hit
            h_pts = page.get_height()
            # Render the strip above the caption (crop removes everything from the caption top down).
            bitmap = page.render(scale=_SCALE, crop=(0, t, 0, 0))
            pil = bitmap.to_pil().convert("RGB")
            buf = io.BytesIO()
            pil.save(buf, format="PNG")
            bbox = [round(l * _SCALE), round((h_pts - t) * _SCALE),
                    round(r * _SCALE), round((h_pts - b) * _SCALE)]
            data_links = _pdf_data_links(_full_text(doc))
            return {"image_bytes": buf.getvalue(), "page": i + 1, "bbox": bbox,
                    "caption": re.sub(r"\s+", " ", caption).strip(), "data_links": data_links}
        raise ValueError("figure %s not found in the PDF" % n)
    finally:
        doc.close()
