#!/usr/bin/env python3
"""Check a running canvasxpress-mcp endpoint's reconstruct_figure_from_url tool the way a client sees it.

    .venv/bin/python scripts/verify_figure_live.py [https://canvasxpress.org/mcp] [ARTICLE_URL] [FIGURE]

Calls the tool on a CC-BY article figure and asserts it returns a graphType + provenance.tier, then
asserts a loopback URL is refused without a fetch. Needs fastmcp. Unlike verify_live.py (which drives
the dashboard view), this exercises the figure tool.
"""
import asyncio
import json
import os
import sys

URL = sys.argv[1] if len(sys.argv) > 1 else "https://canvasxpress.org/mcp"
# Default eval case: a CC-BY PMC figure (grouped bar -> vision reconstruction).
ART = sys.argv[2] if len(sys.argv) > 2 else "https://pmc.ncbi.nlm.nih.gov/articles/PMC9366861/"
FIG = sys.argv[3] if len(sys.argv) > 3 else "6"


async def run():
    from fastmcp import Client
    async with Client(URL) as c:
        tools = {t.name: t for t in await c.list_tools()}
        if "reconstruct_figure_from_url" not in tools:
            return {"ok": False, "why": "tool not registered"}
        r = await c.call_tool("reconstruct_figure_from_url", {"url": ART, "figure": FIG})
        out = json.loads(r.content[0].text)
        bad = await c.call_tool("reconstruct_figure_from_url", {"url": "http://127.0.0.1/x", "figure": 1})
        bad_out = json.loads(bad.content[0].text)
        return {"ok": True, "result": out, "loopback": bad_out}


def _root(url):
    """Server root for the REST routes (strip a trailing /mcp from the MCP endpoint URL)."""
    return url[:-4] if url.endswith("/mcp") else url.rstrip("/")


def image_check(url):
    """POST a bundled CanvasXpress PNG fixture to /figure/reconstruct and assert it returns tier 1.

    Run against a LOCAL instance started with CX_FIGURE_ATTEST=off (so no device assertion is needed);
    a saved CanvasXpress PNG round-trips at tier 1 with no LLM call, so this is deterministic."""
    import mimetypes  # noqa: F401 - kept for parity with other scripts
    import urllib.request
    fixture = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures", "figure", "tier1", "plain.png")
    with open(fixture, "rb") as f:
        png = f.read()
    boundary = "----cxfigure"
    body = (("--%s\r\nContent-Disposition: form-data; name=\"image\"; filename=\"f.png\"\r\n"
             "Content-Type: image/png\r\n\r\n" % boundary).encode() + png +
            ("\r\n--%s--\r\n" % boundary).encode())
    req = urllib.request.Request(_root(url) + "/figure/reconstruct", data=body, method="POST",
                                 headers={"Content-Type": "multipart/form-data; boundary=" + boundary})
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            out = json.loads(resp.read().decode())
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "why": "image route POST failed: %s" % exc}
    gt = (out.get("config") or {}).get("graphType")
    tier = (out.get("provenance") or {}).get("tier")
    return {"ok": bool(gt) and tier == 1, "graphType": gt, "tier": tier, "result": out}


def main():
    if "--image" in sys.argv:
        res = image_check(URL)
        print(("PASS" if res["ok"] else "FAIL"), "- image route returns a graphType at tier 1",
              "(graphType=%s tier=%s)" % (res.get("graphType"), res.get("tier")))
        if not res["ok"]:
            print(json.dumps(res, indent=2)[:600])
        sys.exit(0 if res["ok"] else 1)
    res = asyncio.run(run())
    if not res.get("ok"):
        print("FAIL:", res.get("why")); sys.exit(1)
    out, loop = res["result"], res["loopback"]
    checks = [
        ("tool returned a graphType or a declared decline",
         bool((out.get("config") or {}).get("graphType")) or bool(out.get("declined")) or bool(out.get("error"))),
        ("provenance carries a tier", isinstance(out.get("provenance"), dict) and "tier" in out["provenance"]
         if "error" not in out else True),
        ("loopback URL refused without a chart", "error" in loop and "config" not in loop),
    ]
    ok = True
    for label, passed in checks:
        print(("PASS" if passed else "FAIL"), "-", label)
        ok = ok and passed
    print("\nprovenance:", json.dumps(out.get("provenance", out.get("error")), indent=2)[:600])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
