"""Fetch an open-access article document (HTML or PDF) for figure reconstruction.

Thin layer over the server's guarded binary fetch primitive ``_fetch_binary_url`` (SSRF-guarded on
every redirect hop, content-type allowlisted, size-capped). This module adds the robots.txt check,
the licence read and the open-access gate. Nothing here references internal plans or the dev server.
"""

import re
from urllib.parse import urlparse

# Small allowlist of hosts whose article pages are reliably open access. When a page carries no
# explicit CC licence we only proceed if its host is here; otherwise we refuse rather than guess.
OA_HOSTS = (
    "pmc.ncbi.nlm.nih.gov", "www.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov",
    "journals.plos.org", "elifesciences.org", "www.biorxiv.org", "www.medrxiv.org",
    "www.frontiersin.org", "www.mdpi.com", "mdpi.com",
    "bmcbioinformatics.biomedcentral.com", "biomedcentral.com",
)

_PAYWALL_MARKERS = (
    'class="paywall"', 'id="paywall"', "Get access to this article",
    "Purchase PDF", "Buy this article", "accessDenied",
)

_HTML_ACCEPT = ("text/html",)
_PDF_ACCEPT = ("application/pdf",)
_robots_cache: dict = {}


def _server_fetch():
    # Lazy import so cx_figure imports without pulling the whole MCP server in test collection.
    from server import _fetch_binary_url
    return _fetch_binary_url


def robots_allows(url, user_agent="canvasxpress-mcp"):
    """True if robots.txt permits fetching ``url`` for ``user_agent``. Cached per host; a robots.txt
    that cannot be read is treated as permissive (standard convention)."""
    import urllib.robotparser
    parsed = urlparse(url)
    host = parsed.hostname or ""
    key = (parsed.scheme, host, parsed.port)
    parser = _robots_cache.get(key)
    if parser is None:
        parser = urllib.robotparser.RobotFileParser()
        robots_url = "%s://%s%s/robots.txt" % (
            parsed.scheme, host, (":%d" % parsed.port) if parsed.port else "")
        parser.set_url(robots_url)
        try:
            parser.read()
        except Exception:  # noqa: BLE001  — unreadable robots.txt ⇒ allow
            parser = None
        _robots_cache[key] = parser
    if parser is None:
        return True
    return parser.can_fetch(user_agent, url)


def detect_licence(html, final_url=""):
    """Return a CC licence string found in the page, or None. Reads dc.rights, <link rel=license>,
    and any creativecommons.org/licenses/ href."""
    m = re.search(r'creativecommons\.org/(?:licenses|publicdomain)/([a-z0-9.\-/]+)', html, re.I)
    if m:
        token = m.group(1).rstrip("/").split("/")
        code = token[0].upper()
        ver = token[1] if len(token) > 1 and re.match(r"\d", token[1]) else ""
        return ("CC0" if code == "ZERO" else "CC " + code.upper()) + ((" " + ver) if ver else "")
    m = re.search(r'<meta[^>]+name=["\']dc\.rights["\'][^>]+content=["\']([^"\']+)', html, re.I)
    if m and "creativecommons" in m.group(1).lower():
        return detect_licence(m.group(1), final_url)
    m = re.search(r'<link[^>]+rel=["\']license["\'][^>]+href=["\']([^"\']+)', html, re.I)
    if m and "creativecommons" in m.group(1).lower():
        return detect_licence(m.group(1), final_url)
    if re.search(r'Creative Commons Attribution', html, re.I):
        v = re.search(r'Attribution[^<.]{0,40}?(\d\.\d)', html)
        return "CC BY" + ((" " + v.group(1)) if v else "")
    return None


def _is_paywalled(html):
    low = html
    for marker in _PAYWALL_MARKERS:
        if marker.lower() in low.lower():
            return True
    return False


def fetch_document(url, fetch=None):
    """Fetch an open-access article. Returns {kind: 'html'|'pdf', final_url, bytes, licence}.

    Honours robots.txt; refuses paywalled pages and pages with neither a CC licence nor a
    known open-access host. Never circumvents an access control.
    """
    fetch = fetch or _server_fetch()
    if not robots_allows(url):
        raise ValueError("robots.txt disallows fetching this URL")
    final_url, content_type, raw = fetch(url, _HTML_ACCEPT + _PDF_ACCEPT)
    host = (urlparse(final_url).hostname or "").lower()
    if content_type == "application/pdf" or raw[:5] == b"%PDF-":
        # A PDF's licence is read later (P3) from its text; gate on host for now.
        if host not in OA_HOSTS:
            raise ValueError("PDF host %s is not on the open-access allowlist" % host)
        return {"kind": "pdf", "final_url": final_url, "bytes": raw, "licence": None}
    html = raw.decode("utf-8", errors="replace")
    if _is_paywalled(html):
        raise ValueError("page shows a paywall/access-control marker; refusing")
    licence = detect_licence(html, final_url)
    if licence is None and host not in OA_HOSTS:
        raise ValueError("no CC licence found and host %s is not on the open-access allowlist" % host)
    return {"kind": "html", "final_url": final_url, "bytes": raw, "licence": licence}
