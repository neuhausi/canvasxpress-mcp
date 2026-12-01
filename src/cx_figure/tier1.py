"""Tier-1 decode: recover the exact {data, config} a CanvasXpress figure embeds in its PNG.

cx.print() writes the full constructor payload into an uncompressed tEXt chunk keyed
"ReproducibleResearch", as encodeURIComponent(JSON) (see getReproducibleResearchData in the engine).
This reads it back with no engine, no network. Password-protected figures carry ciphertext in place
of the data object; those are reported as encrypted and never decrypted — the caller falls through to
the vision path.
"""

import json
import struct
import urllib.parse

_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_KEYWORD = b"ReproducibleResearch"


def _iter_text_chunks(png):
    if png[:8] != _PNG_SIG:
        return
    i = 8
    n = len(png)
    while i + 8 <= n:
        length = struct.unpack(">I", png[i:i + 4])[0]
        ctype = png[i + 4:i + 8]
        data = png[i + 8:i + 8 + length]
        if ctype == b"tEXt":
            yield data
        if ctype == b"IEND":
            return
        i += 12 + length  # 4 len + 4 type + data + 4 crc


def decode(png_bytes):
    """Return the embedded {data, config} dict, {"encrypted": True} for a password-protected figure,
    or None when the PNG carries no CanvasXpress reproducible payload (not a CanvasXpress figure)."""
    for chunk in _iter_text_chunks(png_bytes):
        keyword, _, text = chunk.partition(b"\x00")
        if keyword != _KEYWORD:
            continue
        raw = text.decode("latin1")
        try:
            payload = json.loads(urllib.parse.unquote(raw))
        except (ValueError, UnicodeDecodeError):
            try:
                payload = json.loads(raw)  # engine's reader falls back to the raw text
            except ValueError:
                return None
        if not isinstance(payload, dict):
            return None
        # Encrypted figures replace the data object with a ciphertext string.
        if isinstance(payload.get("data"), str):
            return {"encrypted": True}
        return {"data": payload.get("data"), "config": payload.get("config") or {}}
    return None
