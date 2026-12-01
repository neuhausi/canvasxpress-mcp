"""Build / refresh the PDF figure corpus from a curated list of CC-BY article PDFs (PLOS = CC BY 4.0).

Dev tool — NOT run in CI. PDFs are NOT committed: for each article it downloads the PDF, records its
sha256, locates the figure, and writes the committed snapshot (no PDF bytes):

    corpus-pdf/<slug>/source.json    {url, sha256, licence, figure}
    corpus-pdf/<slug>/expected.json  {page, caption_contains, bbox, data_links_sample}
    corpus-pdf/<slug>/LICENSE.md     citation + CC licence

    PYTHONPATH=../../../src python3 build_corpus_pdf.py
"""

import hashlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))

from cx_figure import locate_pdf   # noqa: E402

# (slug, doi, figure, citation). PLOS ONE articles are CC BY 4.0.
CANDIDATES = [
    ("plos-covid-dlco", "10.1371/journal.pone.0290893", 1,
     "Longitudinal pulmonary function after COVID-19. PLOS ONE 2023. doi:10.1371/journal.pone.0290893"),
    ("plos-business-impact", "10.1371/journal.pone.0289034", 1,
     "Academic business research impact. PLOS ONE 2023. doi:10.1371/journal.pone.0289034"),
    ("plos-supply-chain", "10.1371/journal.pone.0293741", 1,
     "Supply chain resilience (grounded theory + SEM). PLOS ONE 2023. doi:10.1371/journal.pone.0293741"),
    ("plos-reviewers", "10.1371/journal.pone.0284212", 1,
     "Discovering friendly suggested reviewers. PLOS ONE 2023. doi:10.1371/journal.pone.0284212"),
    ("plos-ethics-checks", "10.1371/journal.pone.0288900", 1,
     "Enhanced ethics checks. PLOS ONE 2023. doi:10.1371/journal.pone.0288900"),
    ("plos-sleep-app", "10.1371/journal.pone.0295158", 1,
     "Sleep-health app productivity RCT. PLOS ONE 2023. doi:10.1371/journal.pone.0295158"),
    ("plos-squid-opm-meg", "10.1371/journal.pone.0262669", 1,
     "Comparing SQUID and OPM-MEG systems. PLOS ONE 2022;17(1):e0262669."),
    ("plos-pso-multiagent", "10.1371/journal.pone.0275849", 1,
     "Multi-agent particle swarm optimization. PLOS ONE 2022. doi:10.1371/journal.pone.0275849"),
]
TARGET = 5


def _pdf_url(doi):
    return "https://journals.plos.org/plosone/article/file?id=%s&type=printable" % doi


def build_one(slug, doi, figure, citation):
    from server import _fetch_binary_url
    url = _pdf_url(doi)
    try:
        _final, ctype, raw = _fetch_binary_url(url, ("application/pdf",))
    except Exception as exc:  # noqa: BLE001
        print("skip %s: fetch failed (%s)" % (slug, exc))
        return False
    if raw[:5] != b"%PDF-":
        print("skip %s: not a PDF" % slug)
        return False
    try:
        loc = locate_pdf.locate_figure_pdf(raw, figure)
    except Exception as exc:  # noqa: BLE001
        print("skip %s: figure %d not located (%s)" % (slug, figure, exc))
        return False
    out = os.path.join(HERE, "corpus-pdf", slug)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "source.json"), "w") as f:
        json.dump({"url": url, "sha256": hashlib.sha256(raw).hexdigest(),
                   "licence": "CC BY 4.0", "figure": figure}, f, indent=2)
    with open(os.path.join(out, "expected.json"), "w") as f:
        json.dump({"page": loc["page"], "caption_contains": re.sub(r"\s+", " ", loc["caption"])[:50],
                   "bbox": loc["bbox"], "data_links_sample": loc["data_links"][:5]}, f, indent=2)
    with open(os.path.join(out, "LICENSE.md"), "w") as f:
        f.write("# %s\n\n%s\n\nLicence: **CC BY 4.0** — redistributed with attribution. PDF not "
                "committed; downloaded at test time and verified by sha256. Source: %s\n"
                % (slug, citation, url))
    print("OK   %s: fig %d page %d, bbox %s, %d data_links"
          % (slug, figure, loc["page"], loc["bbox"], len(loc["data_links"])))
    return True


def main():
    done = 0
    for row in CANDIDATES:
        if done >= TARGET:
            break
        try:
            if build_one(*row):
                done += 1
        except Exception as exc:  # noqa: BLE001
            print("FAIL %s: %s" % (row[0], exc))
        time.sleep(2)
    print("\n%d/%d PDF corpus articles built" % (done, TARGET))


if __name__ == "__main__":
    main()
