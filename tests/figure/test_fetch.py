"""_fetch_binary_url: SSRF guard (initial host + every redirect hop), content-type allowlist, size cap."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import urllib.request  # noqa: E402
import server  # noqa: E402


class _Recorder:
    """Stands in for urllib's opener: records whether a fetch was attempted."""

    def __init__(self):
        self.opened = []

    def open(self, request, timeout=None):  # pragma: no cover - should never run in SSRF tests
        self.opened.append(getattr(request, "full_url", request))
        raise AssertionError("network fetch attempted for a host that should have been refused")


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/x",
    "http://10.0.0.1/x",
    "http://169.254.169.254/latest/meta-data/",
    "http://foo.internal/x",
    "ftp://example.com/x",
    "file:///etc/passwd",
])
def test_refuses_private_and_bad_scheme_without_fetching(url, monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(urllib.request, "build_opener", lambda *a, **k: rec)
    with pytest.raises(ValueError):
        server._fetch_binary_url(url, ("image/png",))
    assert rec.opened == []  # refused before any socket opened


def test_redirect_to_private_is_refused_at_the_hop():
    handler = server._GuardedRedirect.make()
    with pytest.raises(ValueError):
        handler.redirect_request(_FakeReq(), None, 302, "Found", {}, "http://169.254.169.254/")


def test_redirect_to_public_is_allowed():
    handler = server._GuardedRedirect.make()
    # A public target returns a Request (delegated to the base handler), not an exception.
    out = handler.redirect_request(_FakeReq(), None, 302, "Found", {}, "https://example.com/next")
    assert out is not None


class _FakeReq:
    full_url = "https://example.com/start"
    origin_req_host = "example.com"
    unverifiable = True
    headers = {}
    unredirected_hdrs = {}
    def get_full_url(self):
        return self.full_url
    def has_header(self, name):
        return False
    def get_header(self, name, default=None):
        return default
    def get_method(self):
        return "GET"


class _FakeResp:
    def __init__(self, content_type, body, url="https://example.com/final"):
        self.headers = {"content-type": content_type}
        self._body = body
        self._url = url
    def read(self, n=-1):
        return self._body[:n] if n and n >= 0 else self._body
    def geturl(self):
        return self._url
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False


def _fake_opener(resp):
    class _O:
        def open(self, request, timeout=None):
            return resp
    return _O()


def test_rejects_disallowed_content_type(monkeypatch):
    monkeypatch.setattr(server, "_public_host", lambda h: True)
    monkeypatch.setattr(urllib.request, "build_opener",
                        lambda *a, **k: _fake_opener(_FakeResp("image/gif", b"GIF89a")))
    with pytest.raises(ValueError):
        server._fetch_binary_url("https://example.com/x.gif", ("image/png", "image/jpeg"))


def test_accepts_allowed_content_type(monkeypatch):
    monkeypatch.setattr(server, "_public_host", lambda h: True)
    monkeypatch.setattr(urllib.request, "build_opener",
                        lambda *a, **k: _fake_opener(_FakeResp("image/png; charset=binary", b"\x89PNG\r\n")))
    final_url, ctype, raw = server._fetch_binary_url("https://example.com/x.png", ("image/png",))
    assert ctype == "image/png" and raw.startswith(b"\x89PNG")


def test_enforces_byte_cap(monkeypatch):
    monkeypatch.setattr(server, "_public_host", lambda h: True)
    big = b"P" * 100
    monkeypatch.setattr(urllib.request, "build_opener",
                        lambda *a, **k: _fake_opener(_FakeResp("application/pdf", big)))
    with pytest.raises(ValueError):
        server._fetch_binary_url("https://example.com/big.pdf", ("application/pdf",), max_bytes=10)
