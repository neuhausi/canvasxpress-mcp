"""Turn a reconstruction {data, config, provenance} into a canvasxpress-dashboards single-panel spec
(schemaVersion 1.4): one chart panel (dataRef "figure" + the reconstructed config unchanged) and one
text provenance panel, on a 12-column grid. Emitting the spec is the deliverable; publishing is never
automated here."""

import json
import re
import sys


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "-", (text or "figure").lower()).strip("-")[:48] or "figure"


def _esc(s):
    return (str("" if s is None else s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def _provenance_html(prov):
    link = prov.get("source_url") or prov.get("final_url") or ""
    rows = [
        '<div style="font-weight:700;font-size:16px">Provenance</div>',
        '<div style="font-size:14px;color:var(--cxd-muted)">',
    ]
    if link:
        rows.append('Source: <a href="%s" target="_blank" rel="noopener">%s</a><br>'
                    % (_esc(link), _esc(link)))
    rows.append("Figure %s &middot; tier %s &middot; method %s &middot; confidence %s%s%s"
                % (_esc(prov.get("figure")), _esc(prov.get("tier")), _esc(prov.get("method")),
                   _esc(prov.get("confidence")),
                   (" &middot; licence " + _esc(prov["licence"])) if prov.get("licence") else "",
                   (" &middot; " + _esc(prov["note"])) if prov.get("note") else ""))
    rows.append("</div>")
    return "".join(rows)


def to_spec(recon, title=None):
    """recon = {data, config, provenance}. Returns a schemaVersion-1.4 dashboard spec (dict)."""
    prov = recon.get("provenance", {})
    config = dict(recon.get("config") or {})
    title = title or config.get("title") or ("Figure %s" % prov.get("figure", ""))
    return {
        "$schema": "https://canvasxpress.org/dashboards/schema/1.4.json",
        "schemaVersion": "1.4",
        "id": "figure-reconstruction-" + _slug(title),
        "title": title,
        "data": {"figure": {"kind": "inline", "value": recon["data"]}},
        "panels": {
            "chart": {"title": title, "dataRef": "figure", "config": config},
            "provenance": {"type": "text", "html": _provenance_html(prov)},
        },
        "layout": {"cols": 12, "items": [
            {"panel": "chart", "x": 0, "y": 0, "w": 12, "h": 10},
            {"panel": "provenance", "x": 0, "y": 10, "w": 12, "h": 3},
        ]},
    }


def main(path):
    with open(path) as f:
        recon = json.load(f)
    sys.stdout.write(json.dumps(to_spec(recon), indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
