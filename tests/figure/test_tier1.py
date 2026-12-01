"""Tier-1 PNG decoder: exact {data,config} from a reproducible figure, encrypted-flag for a
password-protected one, None for a non-CanvasXpress PNG."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from cx_figure import tier1   # noqa: E402

FIX = os.path.join(os.path.dirname(__file__), "..", "fixtures", "figure", "tier1")


def _read(name):
    with open(os.path.join(FIX, name), "rb") as f:
        return f.read()


def test_plain_decodes_to_data_config():
    out = tier1.decode(_read("plain.png"))
    assert out is not None and "encrypted" not in out
    assert isinstance(out["data"], dict)
    assert out["config"].get("graphType")  # a real graphType round-trips


def test_password_protected_reports_encrypted():
    out = tier1.decode(_read("encrypted.png"))
    assert out == {"encrypted": True}


def test_non_canvasxpress_png_returns_none():
    assert tier1.decode(_read("noncx.png")) is None


def test_garbage_bytes_returns_none():
    assert tier1.decode(b"not a png at all") is None
