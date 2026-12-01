"""Build / refresh the HTML figure corpus from a curated list of CC-BY / CC0 article URLs.

Dev tool — NOT run in CI. It fetches each article live (through the server's guarded primitive),
trims it, downloads the figure image the locator selects, and writes the committed snapshot:

    corpus/<slug>/page.html       trimmed article (figure blocks + data section + licence)
    corpus/<slug>/figure-<n>.png  the selected figure image (as fetched; extension follows type)
    corpus/<slug>/expected.json   {figure, caption_contains, image_sha256, data_links_expected, licence}
    corpus/<slug>/LICENSE.md      citation + CC licence (redistribution basis)

Only CC-BY / CC-BY-4.0 / CC0 articles are kept; anything else is reported and skipped.

    PYTHONPATH=../../../src python3 build_corpus.py
"""

import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))

from cx_figure import fetch as cxfetch        # noqa: E402
from cx_figure import locate as cxlocate       # noqa: E402

# (slug, url, figure_number, citation). Figures chosen only for "present + CC-BY"; simplicity
# is not required for the locator corpus (that mattered only for the P0 by-eye proof).
CORPUS = [
    ("riedel-barplots", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9366861/", 6,
     "Riedel et al. Clin Sci (Lond) 2022;136(15):1139-1156. DOI 10.1042/CS20220287."),
]

# Discovery pool: numeric PMC article ids from an eutils "open access"[filter] search. build_corpus
# fetches each, keeps it only when it is CC-BY/CC0 and some figure 1..6 resolves to a real image,
# until TARGET_TOTAL fixtures exist. Re-running is cheap (existing fixtures are skipped).
TARGET_TOTAL = 10
CANDIDATES = [
    13811599, 13811407, 13811255, 13811680, 13810489, 13809889, 13809887, 13809880, 13810443,
    13809935, 13810154, 13809599, 13810720, 13811171, 13810702, 13810914, 13811053, 13810816,
    13810862, 13810991, 13809255, 13809252, 13809169, 13809660, 13809185, 13809226, 13809068,
    13809627, 13809077, 13809662, 13809218, 13809197, 13809228, 13809114, 13809059, 13809158,
]

_OK_LICENCES = re.compile(r"^(CC BY(?:\s|$)|CC0)", re.I)


def _ext_for(content_type, url):
    if "png" in content_type:
        return "png"
    if "jpeg" in content_type or url.lower().endswith((".jpg", ".jpeg")):
        return "jpg"
    if "webp" in content_type:
        return "webp"
    if "svg" in content_type:
        return "svg"
    return "img"


def build_one(slug, url, n, citation):
    import time
    from server import _fetch_binary_url
    # NCBI/PMC throttles bursts (returns a short placeholder with no licence); retry politely.
    doc = None
    for attempt in range(4):
        doc = cxfetch.fetch_document(url)
        if doc["kind"] != "html" or _OK_LICENCES.match(doc["licence"] or ""):
            break
        print("   retry %s (licence %r, %d bytes)" % (slug, doc["licence"], len(doc["bytes"])))
        time.sleep(3 * (attempt + 1))
    if doc["kind"] != "html":
        print("SKIP %s: not html (%s)" % (slug, doc["kind"]))
        return False
    licence = doc["licence"] or ""
    if not _OK_LICENCES.match(licence):
        print("SKIP %s: licence %r is not CC-BY/CC0" % (slug, licence))
        return False
    html = doc["bytes"].decode("utf-8", errors="replace")
    sys.path.insert(0, HERE)
    import trim as trimmer
    trimmed = trimmer.trim(html)
    base = doc["final_url"]

    # Resolve the figure against the TRIMMED html (what the test will load), fetching the real image.
    captured = {}

    def grab(image_url, accept):
        final, ctype, raw = _fetch_binary_url(image_url, accept)
        captured["url"], captured["ctype"], captured["bytes"] = final, ctype, raw
        return final, ctype, raw

    loc = cxlocate.locate_figure(trimmed, n, base, fetch=grab)
    ext = _ext_for(captured.get("ctype", ""), captured.get("url", ""))
    sha = hashlib.sha256(loc["image_bytes"]).hexdigest()

    out = os.path.join(HERE, "corpus", slug)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "page.html"), "w", encoding="utf-8") as f:
        f.write(trimmed)
    with open(os.path.join(out, "figure-%d.%s" % (n, ext)), "wb") as f:
        f.write(loc["image_bytes"])
    expected = {
        "figure": n,
        "base_url": base,
        "image_name": "figure-%d.%s" % (n, ext),
        "image_url": loc["image_url"],
        "caption_contains": re.sub(r"\s+", " ", loc["caption"])[:60],
        "image_sha256": sha,
        "data_links_expected": loc["data_links"],
        "licence": licence,
    }
    with open(os.path.join(out, "expected.json"), "w", encoding="utf-8") as f:
        json.dump(expected, f, indent=2)
    with open(os.path.join(out, "LICENSE.md"), "w", encoding="utf-8") as f:
        f.write("# %s\n\n%s\n\nLicence: **%s** — redistributed here under its Creative Commons "
                "terms with attribution. Source: %s\n" % (slug, citation, licence, base))
    size = len(trimmed.encode("utf-8")) + len(loc["image_bytes"])
    print("OK   %s: fig %d, %s, %d bytes, %d data_links" % (slug, n, licence, size, len(loc["data_links"])))
    return True


def _citation_from_html(html, pmcid):
    import re as _re
    t = _re.search(r'<meta[^>]+name=["\']citation_title["\'][^>]+content=["\']([^"\']+)', html, _re.I)
    j = _re.search(r'<meta[^>]+name=["\']citation_journal_title["\'][^>]+content=["\']([^"\']+)', html, _re.I)
    y = _re.search(r'<meta[^>]+name=["\']citation_date["\'][^>]+content=["\']([^"\']+)', html, _re.I)
    return "%s. %s %s. PMC%s." % (
        (t.group(1) if t else "PMC%s" % pmcid), (j.group(1) if j else ""),
        (y.group(1)[:4] if y else ""), pmcid)


def discover_one(pmcid):
    """Try PMC<pmcid>: if CC-BY/CC0, find the first figure 1..6 that resolves to a real image.
    Returns (slug, url, n, citation) or None."""
    import time
    from server import _fetch_binary_url
    url = "https://pmc.ncbi.nlm.nih.gov/articles/PMC%s/" % pmcid
    doc = None
    for attempt in range(4):
        doc = cxfetch.fetch_document(url)
        if doc["kind"] != "html" or _OK_LICENCES.match(doc["licence"] or ""):
            break
        time.sleep(3 * (attempt + 1))
    if doc["kind"] != "html" or not _OK_LICENCES.match(doc["licence"] or ""):
        print("skip PMC%s: %r" % (pmcid, doc["licence"]))
        return None
    html = doc["bytes"].decode("utf-8", errors="replace")
    sys.path.insert(0, HERE)
    import trim as trimmer
    trimmed = trimmer.trim(html)
    for n in range(1, 7):
        try:
            cxlocate.locate_figure(trimmed, n, doc["final_url"], fetch=_fetch_binary_url)
        except Exception:  # noqa: BLE001
            continue
        return ("pmc%s" % pmcid, url, n, _citation_from_html(html, pmcid))
    print("skip PMC%s: no resolvable figure 1..6" % pmcid)
    return None


def main():
    import time
    rows = list(CORPUS)
    existing = set(os.path.basename(p) for p in __import__("glob").glob(os.path.join(HERE, "corpus", "*")))
    done = 0
    for row in rows:
        try:
            if build_one(*row):
                done += 1
        except Exception as exc:  # noqa: BLE001
            print("FAIL %s: %s" % (row[0], exc))
    for pmcid in CANDIDATES:
        if done >= TARGET_TOTAL:
            break
        slug = "pmc%s" % pmcid
        if slug in existing:
            done += 1
            continue
        try:
            found = discover_one(pmcid)
            if found and build_one(*found):
                done += 1
        except Exception as exc:  # noqa: BLE001
            print("FAIL PMC%s: %s" % (pmcid, exc))
        time.sleep(2)
    print("\n%d corpus articles present (target %d)" % (done, TARGET_TOTAL))


if __name__ == "__main__":
    main()
