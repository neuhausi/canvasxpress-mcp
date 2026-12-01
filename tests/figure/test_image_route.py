"""POST /figure/reconstruct + reconstruct_figure_from_image + the App Attest gate (iOS plan P0).

Offline: cx_figure.extract is stubbed so no LLM call is made, and the real App Attest *assertion*
path is exercised with a locally generated EC key (a device is not needed to sign — only to attest).
The attestation cert-chain path is verified end-to-end from a device in the iOS plan's P2."""

import base64
import hashlib
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import server  # noqa: E402
from cx_figure import attest as cxattest  # noqa: E402

FIX = os.path.join(os.path.dirname(__file__), "..", "fixtures", "figure")


def _b(path):
    with open(os.path.join(FIX, path), "rb") as f:
        return f.read()


@pytest.fixture
def client(tmp_path, monkeypatch):
    from starlette.testclient import TestClient
    # Isolate the attest store per test and default the gate OFF (most cases don't exercise crypto).
    monkeypatch.setattr(server, "_FIGURE_ATTEST_STORE", None)
    monkeypatch.setattr(server, "FIGURE_ATTEST", "off")
    monkeypatch.setattr(server, "FIGURE_DISABLED", False)
    monkeypatch.setattr(server, "generation_block_reason", lambda: None)
    monkeypatch.setattr(server, "FIGURE_LIMIT_PER_MIN", 0)
    monkeypatch.setattr(server, "FIGURE_ANON_PER_DAY", 0)
    server._FIGURE_CALLS.clear()
    server._FIGURE_DAY_CALLS.clear()
    # Point the lazy store at a temp DB if the gate gets turned on mid-test.
    monkeypatch.setenv("CX_STATE_DIR", str(tmp_path))
    return TestClient(server.mcp.http_app())


def _stub_extract_bar(monkeypatch):
    """Make the vision path deterministic: return a small Bar normalized spec, no LLM."""
    from cx_figure import image as cximage
    norm = {"graphType": "Bar", "title": "Sales", "xLabel": "Qtr", "yLabel": "USD",
            "categories": ["Q1", "Q2"], "series": [{"name": "A", "values": [1, 2]}]}
    monkeypatch.setattr(cximage, "build_norm", cximage.build_norm)  # keep real builder
    import cx_figure.image as m
    monkeypatch.setattr(m, "reconstruct_from_image",
                        _wrap_with_stub_extractor(m.reconstruct_from_image, norm))


def _wrap_with_stub_extractor(real_fn, norm, declined=False):
    def wrapped(image_bytes, media_type="image/jpeg", caption=None, want_dashboard=False, extractor=None):
        def ext(img, cap, mt):
            return {"normalized": norm, "declined": declined, "usage": None}
        return real_fn(image_bytes, media_type=media_type, caption=caption,
                       want_dashboard=want_dashboard, extractor=ext)
    return wrapped


# --------------------------------------------------------------------------------------------- 200


def test_tier1_png_returns_tier1(client):
    r = client.post("/figure/reconstruct", content=_b("tier1/plain.png"),
                    headers={"content-type": "image/png"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["provenance"]["tier"] == 1
    assert body["config"].get("graphType")
    assert "dashboard_spec" not in body


def test_tier1_png_multipart_with_dashboard(client):
    r = client.post("/figure/reconstruct",
                    files={"image": ("f.png", _b("tier1/plain.png"), "image/png")},
                    data={"want_dashboard": "true"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["provenance"]["tier"] == 1
    assert body["dashboard_spec"]["schemaVersion"] == "1.4"


def test_vision_bar_200(client, monkeypatch):
    _stub_extract_bar(monkeypatch)
    r = client.post("/figure/reconstruct",
                    files={"image": ("f.jpg", _b("samples/bar.png"), "image/jpeg")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["provenance"]["tier"] == 2
    assert body["config"]["graphType"] == "Bar"


def test_volcano_declined_is_200(client, monkeypatch):
    import cx_figure.image as m
    norm = {"graphType": "Volcano", "title": "DE"}
    monkeypatch.setattr(m, "reconstruct_from_image",
                        _wrap_with_stub_extractor(m.reconstruct_from_image, norm, declined=True))
    r = client.post("/figure/reconstruct", content=_b("samples/bar.png"),
                    headers={"content-type": "image/jpeg"})
    assert r.status_code == 200, r.text
    assert r.json()["declined"] == "Volcano"


# --------------------------------------------------------------------------------------- input errors


def test_over_cap_413(client):
    big = b"\xff\xd8\xff" + b"0" * (server.FIGURE_IMAGE_MAX + 1)
    r = client.post("/figure/reconstruct", content=big, headers={"content-type": "image/jpeg"})
    assert r.status_code == 413


def test_heic_refused_400(client):
    heic = b"\x00\x00\x00\x18ftypheic" + b"0" * 64
    r = client.post("/figure/reconstruct", content=heic, headers={"content-type": "image/heic"})
    assert r.status_code == 400
    assert "HEIC" in r.json()["error"]


def test_empty_body_400(client):
    r = client.post("/figure/reconstruct", content=b"", headers={"content-type": "image/jpeg"})
    assert r.status_code == 400


# ----------------------------------------------------------------------------------------- caps


def test_daily_cap_21st_refused(client, monkeypatch):
    # Gate on, assertion stubbed to a fixed key id so the per-key daily cap is what fires.
    monkeypatch.setattr(server, "FIGURE_ATTEST", "on")
    monkeypatch.setattr(server, "FIGURE_ANON_PER_DAY", 20)
    monkeypatch.setattr(server, "_verify_figure_assertion", lambda *a, **k: None)
    hdr = {"x-cx-key-id": "KEY1", "x-cx-assertion": "AA==", "x-cx-challenge": "c",
           "content-type": "image/png"}
    oks = [client.post("/figure/reconstruct", content=_b("tier1/plain.png"), headers=hdr)
           for _ in range(20)]
    assert all(r.status_code == 200 for r in oks)
    r21 = client.post("/figure/reconstruct", content=_b("tier1/plain.png"), headers=hdr)
    assert r21.status_code == 429
    assert "daily" in r21.json()["error"]


def test_per_minute_cap(client, monkeypatch):
    monkeypatch.setattr(server, "FIGURE_LIMIT_PER_MIN", 3)
    results = [client.post("/figure/reconstruct", content=_b("tier1/plain.png"),
                           headers={"content-type": "image/png"}) for _ in range(4)]
    assert [r.status_code for r in results[:3]] == [200, 200, 200]
    assert results[3].status_code == 429


# ----------------------------------------------------------------------------------- App Attest gate


def test_missing_assertion_401(client, monkeypatch):
    monkeypatch.setattr(server, "FIGURE_ATTEST", "on")
    r = client.post("/figure/reconstruct", content=_b("tier1/plain.png"),
                    headers={"content-type": "image/png"})
    assert r.status_code == 401
    assert "assertion" in r.json()["error"].lower()


def test_invalid_assertion_401(client, monkeypatch):
    monkeypatch.setattr(server, "FIGURE_ATTEST", "on")
    hdr = {"x-cx-key-id": "nope", "x-cx-assertion": "Zm9v", "x-cx-challenge": "c",
           "content-type": "image/png"}
    # Real verifier: unknown key id (never attested) -> AttestError -> 401. Needs a live challenge.
    cxattest.issue_challenge  # noqa: B018 - challenge "c" is not live, so consume fails -> 401 anyway
    r = client.post("/figure/reconstruct", content=_b("tier1/plain.png"), headers=hdr)
    assert r.status_code == 401


def test_attest_off_with_public_refuses_to_start(monkeypatch):
    monkeypatch.setattr(server, "FIGURE_ATTEST", "off")
    monkeypatch.setattr(server, "PUBLIC_PROFILE", True)
    with pytest.raises(RuntimeError):
        server._check_figure_attest_startup()


def test_client_ip_ignores_spoofed_first_hop():
    # A caller-supplied first hop must not become the IP key; the real client is the LAST hop.
    scope = {"type": "http", "headers": [(b"x-forwarded-for", b"1.2.3.4, 9.9.9.9")],
             "client": ("127.0.0.1", 1234)}
    assert server._client_ip(scope) == "9.9.9.9"


# -------------------------------------------------------------- real assertion counter (no device)


def _signed_assertion(private_key, counter, client_data, team_id, bundle_id):
    """Build a CBOR assertion {signature, authenticatorData} the way a device would, so the counter
    and signature logic can be tested without an attestation."""
    import cbor2
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    rp_id_hash = hashlib.sha256(("%s.%s" % (team_id, bundle_id)).encode()).digest()
    auth_data = rp_id_hash + b"\x00" + counter.to_bytes(4, "big")
    nonce = hashlib.sha256(auth_data + hashlib.sha256(client_data).digest()).digest()
    sig = private_key.sign(nonce, ec.ECDSA(hashes.SHA256()))
    return cbor2.dumps({"signature": sig, "authenticatorData": auth_data})


def test_assertion_counter_monotonic(tmp_path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    store = cxattest.AttestStore(tmp_path / "a.db")
    key = ec.generate_private_key(ec.SECP256R1())
    pem = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()
    store.add_key("KEYX", pem)
    team, bundle = "TEAM123456", "org.canvasxpress.capture"
    body = b"the request body"

    ch1 = cxattest.issue_challenge()
    a1 = _signed_assertion(key, 1, body, team, bundle)
    assert cxattest.verify_assertion("KEYX", a1, body, ch1, team_id=team, bundle_id=bundle, store=store) == 1

    # Replaying the same counter (even with a fresh challenge) is refused.
    ch2 = cxattest.issue_challenge()
    a_replay = _signed_assertion(key, 1, body, team, bundle)
    with pytest.raises(cxattest.AttestError):
        cxattest.verify_assertion("KEYX", a_replay, body, ch2, team_id=team, bundle_id=bundle, store=store)

    # A higher counter is accepted.
    ch3 = cxattest.issue_challenge()
    a2 = _signed_assertion(key, 2, body, team, bundle)
    assert cxattest.verify_assertion("KEYX", a2, body, ch3, team_id=team, bundle_id=bundle, store=store) == 2


def test_assertion_rejects_stale_challenge(tmp_path):
    from cryptography.hazmat.primitives.asymmetric import ec
    store = cxattest.AttestStore(tmp_path / "b.db")
    key = ec.generate_private_key(ec.SECP256R1())
    a = _signed_assertion(key, 1, b"x", "T", "org.canvasxpress.capture")
    with pytest.raises(cxattest.AttestError):
        cxattest.verify_assertion("K", a, b"x", "never-issued", team_id="T",
                                  bundle_id="org.canvasxpress.capture", store=store)
