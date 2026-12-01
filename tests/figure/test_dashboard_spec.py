"""to_dashboard_spec: offline shape check of the emitted single-panel dashboard spec (schemaVersion
1.4). Live validateSpec() + npm test run in the dashboards repo (P6 commands)."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from cx_figure.to_dashboard_spec import to_spec   # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "fixtures", "figure", "out", "volcano.json")


def _recon():
    with open(OUT) as f:
        return json.load(f)


def test_spec_shape():
    spec = to_spec(_recon())
    assert spec["schemaVersion"] == "1.4"
    assert isinstance(spec["id"], str) and spec["id"]
    # chart panel references the inline figure data and carries the reconstructed config unchanged
    assert spec["panels"]["chart"]["dataRef"] == "figure"
    assert spec["panels"]["chart"]["config"]["graphType"] == "Volcano"
    assert spec["data"]["figure"]["kind"] == "inline"
    assert spec["data"]["figure"]["value"] == _recon()["data"]
    # a text provenance panel with the source link + tier/confidence
    prov_html = spec["panels"]["provenance"]["html"]
    assert spec["panels"]["provenance"]["type"] == "text"
    assert "tier 3" in prov_html and "confidence high" in prov_html and "CC BY 4.0" in prov_html
    assert "journals.plos.org" in prov_html
    # 12-col layout, both panels placed
    assert spec["layout"]["cols"] == 12
    placed = {it["panel"] for it in spec["layout"]["items"]}
    assert placed == {"chart", "provenance"}
    for it in spec["layout"]["items"]:
        for k in ("x", "y", "w", "h"):
            assert isinstance(it[k], int)


def test_config_is_not_mutated_into_source():
    recon = _recon()
    spec = to_spec(recon)
    spec["panels"]["chart"]["config"]["title"] = "changed"
    assert recon["config"].get("title") != "changed"   # to_spec copied the config
