"""Locate "figure N" in an article's HTML: its image bytes, caption, and any data-availability links."""

import re
from urllib.parse import urljoin

from cx_figure.fetch import _server_fetch

_IMAGE_ACCEPT = ("image/png", "image/jpeg", "image/webp", "image/svg+xml")

# Accession / repository patterns found in "Data availability" prose.
_ACCESSION_PATTERNS = (
    r"GSE\d+",                       # GEO series
    r"[SED]RP\d{6,}",                # SRA study
    r"E-\w+-\d+",                    # ArrayExpress
    r"PXD\d{4,}",                    # PRIDE
    r"10\.\d{4,}/[^\s\"'<>)]+",      # DOI (figshare / Zenodo / Dryad etc.)
)
_REPO_HOST_RE = re.compile(r"(figshare|zenodo|datadryad|dryad|doi\.org|osf\.io)", re.I)
_DATA_WORDS_RE = re.compile(r"(data availab|supplement|additional file|supporting information)", re.I)


def _figure_blocks(html):
    """Yield (block_html,) for each <figure>…</figure>. Falls back to None if there are none."""
    return re.findall(r"<figure\b[^>]*>(.*?)</figure>", html, re.I | re.S)


def _caption_text(block):
    # Strip the whole figure block to text: the "Figure N." label often lives in an <h4>/<span>
    # label OUTSIDE <figcaption> (e.g. PMC's <h4 class="obj_head">), so the label and the caption
    # body are both needed. Attribute text (alt=, title=) is dropped with the tags.
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", block)).strip()


def _matches_figure(caption, n):
    """True if the caption labels this as figure N (Figure N / Fig. N / Fig N, exact number)."""
    return bool(re.search(r"\b(?:figure|fig\.?)\s*0*%d\b" % int(n), caption, re.I))


def _best_image_url(block, base_url):
    """Pick the largest image candidate in a figure block: highest-width srcset entry, else src."""
    best_url, best_w = None, -1
    for m in re.finditer(r"<img\b[^>]*>", block, re.I):
        tag = m.group(0)
        srcset = re.search(r'srcset=["\']([^"\']+)["\']', tag, re.I)
        if srcset:
            for part in srcset.group(1).split(","):
                bits = part.strip().split()
                if not bits:
                    continue
                w = int(re.sub(r"\D", "", bits[1])) if len(bits) > 1 and re.search(r"\d", bits[1]) else 0
                if w >= best_w:
                    best_w, best_url = w, bits[0]
        src = re.search(r'\bsrc=["\']([^"\']+)["\']', tag, re.I)
        if src and best_url is None:
            best_url, best_w = src.group(1), max(best_w, 0)
    # A link wrapping the figure sometimes points at the full-resolution image. Only honour it when
    # the href PATH (before any query string) ends in an image extension — PMC wraps figures in a
    # "tileshop" *.html viewer whose query string merely ends in .jpg, which is not the image.
    for m in re.finditer(r'<a\b[^>]*href=["\']([^"\']+)["\']', block, re.I):
        href = m.group(1)
        path = href.split("?", 1)[0].split("#", 1)[0]
        if re.search(r"\.(?:png|jpe?g|webp|svg)$", path, re.I):
            best_url = href
            break
    return urljoin(base_url, best_url) if best_url else None


def extract_data_links(html):
    """hrefs under data-availability/supplementary context plus accession IDs in the prose, in
    document order, de-duplicated."""
    links, seen = [], set()

    def add(value):
        value = value.strip()
        # Reject malformed hrefs (whitespace or markup leaking in from truncated/garbled HTML).
        if not value or value in seen or re.search(r'[\s<>"]', value):
            return
        seen.add(value)
        links.append(value)

    for m in re.finditer(r'<a\b[^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', html, re.I | re.S):
        href, text = m.group(1), re.sub(r"<[^>]+>", " ", m.group(2))
        context = html[max(0, m.start() - 400):m.start()]
        if _REPO_HOST_RE.search(href) or _DATA_WORDS_RE.search(text) or _DATA_WORDS_RE.search(context):
            add(href)
    text = re.sub(r"<[^>]+>", " ", html)
    for pattern in _ACCESSION_PATTERNS:
        for m in re.finditer(pattern, text):
            add(m.group(0))
    return links


def locate_figure(html, n, base_url, fetch=None):
    """Resolve figure N to {image_bytes, image_url, caption, data_links}.

    Args:
        html: the article HTML (str).
        n: the figure number.
        base_url: the article's final URL, for resolving relative image URLs.
        fetch: optional fetch primitive (defaults to the server's _fetch_binary_url) — tests inject one.
    """
    fetch = fetch or _server_fetch()
    for block in _figure_blocks(html):
        caption = _caption_text(block)
        if not _matches_figure(caption, n):
            continue
        image_url = _best_image_url(block, base_url)
        if not image_url:
            raise ValueError("figure %s found but it has no image" % n)
        _final, _ctype, image_bytes = fetch(image_url, _IMAGE_ACCEPT)
        return {"image_bytes": image_bytes, "image_url": image_url,
                "caption": caption, "data_links": extract_data_links(html)}
    raise ValueError("figure %s not found in the document" % n)
