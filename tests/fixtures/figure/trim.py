"""Reproducibly trim a saved article page to the small part the figure locator needs.

Keeps: the licence metadata, every <figure> element, and the data-availability / supplementary
region. Everything else is dropped so a fixture stays small (target <=300 KB per article). Used by
build_corpus.py; committed fixtures are the trimmed output, not the full page.

    python3 trim.py < full-page.html > page.html
"""

import re
import sys

_LICENCE_RE = re.compile(
    r'(<meta[^>]+dc\.rights[^>]*>'
    r'|<link[^>]+rel=["\']license["\'][^>]*>'
    r'|<[^>]*creativecommons\.org/(?:licenses|publicdomain)/[^>]*>'
    r'|[^<>]*Creative Commons Attribution[^<>]*)', re.I)
_FIGURE_RE = re.compile(r"<figure\b[^>]*>.*?</figure>", re.I | re.S)
_DATA_HEADING_RE = re.compile(
    r"(data availab|supplementary (?:material|data|information)|additional file|supporting information|accession)",
    re.I)


def trim(html):
    parts = ["<!DOCTYPE html><html><head><meta charset=\"utf-8\">"]
    for m in _LICENCE_RE.finditer(html):
        parts.append(m.group(0).strip())
    parts.append("</head><body>")
    for m in _FIGURE_RE.finditer(html):
        parts.append(m.group(0))
    # Data-availability region: from each matching heading, keep a window of following markup
    # (enough to carry the anchors + accession IDs the locator scans for). Merge overlapping
    # windows and snap each to tag boundaries so a window never cuts inside a tag/attribute
    # (which would leave an unterminated href= that mangles later parsing).
    ranges = []
    for m in _DATA_HEADING_RE.finditer(html):
        ranges.append((max(0, m.start() - 200), min(len(html), m.end() + 3000)))
    ranges.sort()
    merged = []
    for lo, hi in ranges:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    for lo, hi in merged:
        nxt = html.find("<", lo)
        lo = nxt if nxt != -1 and nxt < hi else lo
        prev = html.rfind(">", lo, hi)
        hi = prev + 1 if prev != -1 else hi
        parts.append("<section>" + html[lo:hi] + "</section>")
    parts.append("</body></html>")
    out = "\n".join(parts)
    # Collapse long runs of whitespace to keep the fixture small without changing structure.
    return re.sub(r"[ \t]{2,}", " ", out)


if __name__ == "__main__":
    sys.stdout.write(trim(sys.stdin.read()))
