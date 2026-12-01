"""_client_ip takes the LAST X-Forwarded-For hop (the one Apache appends) — the real client — not the
first (caller-controlled, spoofable). Guards the per-IP limiter and the call log."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import server  # noqa: E402


def _scope(headers):
    return {"type": "http", "headers": [(k.encode(), v.encode()) for k, v in headers], "client": ("10.0.0.9", 1234)}


def test_takes_last_forwarded_hop():
    # Caller forged "1.2.3.4"; Apache appended the real client "5.6.7.8" last.
    assert server._client_ip(_scope([("x-forwarded-for", "1.2.3.4, 5.6.7.8")])) == "5.6.7.8"


def test_single_hop():
    assert server._client_ip(_scope([("x-forwarded-for", "5.6.7.8")])) == "5.6.7.8"


def test_spoofed_first_hop_does_not_win():
    forged = server._client_ip(_scope([("x-forwarded-for", "9.9.9.9, 203.0.113.7")]))
    assert forged == "203.0.113.7" and forged != "9.9.9.9"


def test_falls_back_to_x_real_ip_then_peer():
    assert server._client_ip(_scope([("x-real-ip", "7.7.7.7")])) == "7.7.7.7"
    assert server._client_ip(_scope([])) == "10.0.0.9"
