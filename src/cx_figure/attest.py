"""Apple App Attest server-side verification + a tiny SQLite key store.

The anonymous ``POST /figure/reconstruct`` route has no account to key its cost caps on, so each call
is gated by Apple App Attest instead of a self-asserted install id (which a caller can mint at will).
Two steps, per Apple's "Validating Apps That Connect to Your Server":

  attest  — once per install: the device's Secure Enclave key is attested. ``verify_attestation``
            checks the attestation object (cert chain to the Apple App Attest root, the nonce in the
            leaf cert's ``1.2.840.113635.100.8.2`` extension, ``rpIdHash``, counter 0, aaguid, and
            that the credential id equals SHA-256 of the public key and the client-sent ``key_id``)
            and stores ``key_id -> (public_key_pem, counter=0)``.
  assert  — every call: the device signs ``SHA-256(authenticatorData || SHA-256(clientData))`` with
            that key. ``verify_assertion`` checks the signature against the stored public key and a
            STRICTLY INCREASING counter (replay/clone defence).

``cbor2`` and ``cryptography`` are imported lazily (inside the functions) so importing this module —
and the server that uses it — never requires the ``figure`` extra just to run the route's non-crypto
gate logic (caps, 413, HEIC) in tests. The end-to-end device path (a real attestation/assertion) is
only exercisable from a physical device and is verified in the iOS plan's P2, not here.
"""

import hashlib
import os
import sqlite3
import threading
import time

# Apple App Attest aaguid values (authData.attestedCredentialData.aaguid): 16 bytes, ASCII,
# zero-padded. Production is "appattest", development is "appattestdevelop".
_AAGUID = {
    "production": b"appattest\x00\x00\x00\x00\x00\x00\x00",
    "development": b"appattestdevelop",
}
# The leaf certificate extension that carries the attestation nonce.
_NONCE_OID = "1.2.840.113635.100.8.2"
_ROOT_PEM_PATH = os.environ.get(
    "CX_APPATTEST_ROOT_PEM",
    os.path.join(os.path.dirname(__file__), "apple_appattest_root.pem"),
)


class AttestError(ValueError):
    """Raised when an attestation or assertion fails verification (never leaks internals to the client)."""


# ---------------------------------------------------------------------------------------------
# Challenge issuance — a server nonce the device must fold into each attestation/assertion so a
# captured object cannot be replayed. In-memory with a TTL; a single public instance is one process.
# ---------------------------------------------------------------------------------------------
_CHALLENGES: dict = {}        # challenge(hex) -> expiry_ts
_CHALLENGE_TTL = 300
_LOCK = threading.Lock()


def issue_challenge(ttl=_CHALLENGE_TTL) -> str:
    """Return a fresh random challenge (hex) and remember it until ``ttl`` seconds from now."""
    import secrets
    now = time.time()
    token = secrets.token_hex(16)
    with _LOCK:
        for key in [k for k, exp in _CHALLENGES.items() if exp < now]:
            del _CHALLENGES[key]
        _CHALLENGES[token] = now + ttl
    return token


def consume_challenge(token) -> bool:
    """True exactly once for a live challenge, then forget it (single-use)."""
    if not token:
        return False
    now = time.time()
    with _LOCK:
        exp = _CHALLENGES.pop(token, None)
    return exp is not None and exp >= now


# ---------------------------------------------------------------------------------------------
# Key store: key_id -> (public_key_pem, counter). SQLite, one row per attested install.
# ---------------------------------------------------------------------------------------------
class AttestStore:
    """Persisted map of attested key id -> (public key PEM, last assertion counter)."""

    def __init__(self, path):
        self._path = str(path)
        con = self._con()
        con.execute(
            "CREATE TABLE IF NOT EXISTS attest_keys ("
            "key_id TEXT PRIMARY KEY, public_key_pem TEXT NOT NULL, "
            "counter INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, last_used_at REAL)"
        )
        con.commit()
        con.close()

    def _con(self):
        return sqlite3.connect(self._path, check_same_thread=False)

    def add_key(self, key_id, public_key_pem) -> None:
        con = self._con()
        con.execute(
            "INSERT OR REPLACE INTO attest_keys (key_id, public_key_pem, counter, created_at) "
            "VALUES (?, ?, 0, ?)",
            (key_id, public_key_pem, time.time()),
        )
        con.commit()
        con.close()

    def get_key(self, key_id):
        """Return (public_key_pem, counter) or None."""
        con = self._con()
        row = con.execute(
            "SELECT public_key_pem, counter FROM attest_keys WHERE key_id = ?", (key_id,)
        ).fetchone()
        con.close()
        return (row[0], row[1]) if row else None

    def set_counter(self, key_id, counter) -> None:
        con = self._con()
        con.execute(
            "UPDATE attest_keys SET counter = ?, last_used_at = ? WHERE key_id = ?",
            (counter, time.time(), key_id),
        )
        con.commit()
        con.close()


# ---------------------------------------------------------------------------------------------
# authData parsing (shared by attestation and assertion).
# authData = rpIdHash(32) || flags(1) || signCount(4) || [attestedCredentialData] || ...
# attestedCredentialData = aaguid(16) || credIdLen(2, big-endian) || credId || COSE public key
# ---------------------------------------------------------------------------------------------
def _parse_auth_data(auth_data):
    if len(auth_data) < 37:
        raise AttestError("authenticator data too short")
    rp_id_hash = auth_data[:32]
    sign_count = int.from_bytes(auth_data[33:37], "big")
    rest = auth_data[37:]
    aaguid = cred_id = None
    if len(rest) >= 18:
        aaguid = rest[:16]
        cred_id_len = int.from_bytes(rest[16:18], "big")
        cred_id = rest[18:18 + cred_id_len]
    return {"rp_id_hash": rp_id_hash, "sign_count": sign_count, "aaguid": aaguid, "cred_id": cred_id}


def _app_id(team_id, bundle_id) -> str:
    return "%s.%s" % (team_id, bundle_id)


def _load_root():
    from cryptography import x509
    with open(_ROOT_PEM_PATH, "rb") as f:
        return x509.load_pem_x509_certificate(f.read())


def verify_attestation(key_id, attestation_bytes, challenge, *, team_id, bundle_id,
                       environment="production", store=None, now=None):
    """Verify an App Attest attestation object and store the install's public key.

    Args:
        key_id: the base64 credential id the device reported (``DCAppAttestService`` key id).
        attestation_bytes: the raw CBOR attestation object from ``attestKey``.
        challenge: the server challenge this attestation was bound to (must be live).
        team_id/bundle_id: this app's Apple Team ID and bundle id (``org.canvasxpress.capture``).
        environment: "production" or "development" (selects the expected aaguid).
        store: an ``AttestStore`` to persist the verified key into.

    Returns:
        the PEM public key (str). Raises ``AttestError`` on any failure.
    """
    import base64

    import cbor2
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    if not consume_challenge(challenge):
        raise AttestError("unknown or expired challenge")
    try:
        obj = cbor2.loads(attestation_bytes)
    except Exception as exc:  # noqa: BLE001
        raise AttestError("attestation is not valid CBOR: %s" % exc)
    if obj.get("fmt") != "apple-appattest":
        raise AttestError("unexpected attestation format")
    att_stmt = obj.get("attStmt") or {}
    x5c = att_stmt.get("x5c") or []
    auth_data = obj.get("authData")
    if not x5c or not auth_data:
        raise AttestError("attestation missing x5c or authData")

    # 1. Build the cert chain (leaf first) and verify it to the Apple App Attest root.
    certs = [x509.load_der_x509_certificate(c) for c in x5c]
    leaf = certs[0]
    root = _load_root()
    chain = certs + [root]
    for child, parent in zip(chain, chain[1:]):
        try:
            parent.public_key().verify(
                child.signature, child.tbs_certificate_bytes,
                ec.ECDSA(child.signature_hash_algorithm),
            )
        except Exception as exc:  # noqa: BLE001
            raise AttestError("certificate chain does not verify to the Apple App Attest root: %s" % exc)

    # 2. nonce = SHA-256(authData || SHA-256(challenge)); must equal the leaf's nonce extension.
    client_data_hash = hashlib.sha256(challenge.encode("ascii")).digest()
    nonce = hashlib.sha256(auth_data + client_data_hash).digest()
    try:
        ext = leaf.extensions.get_extension_for_oid(x509.ObjectIdentifier(_NONCE_OID))
        ext_bytes = ext.value.value if hasattr(ext.value, "value") else bytes(ext.value.public_bytes())
    except Exception as exc:  # noqa: BLE001
        raise AttestError("leaf certificate has no App Attest nonce extension: %s" % exc)
    if nonce not in ext_bytes:  # the nonce is DER-wrapped inside the extension octet string
        raise AttestError("attestation nonce does not match the challenge")

    # 3. The credential id is SHA-256 of the leaf's uncompressed public key, and equals key_id.
    pub = leaf.public_key()
    uncompressed = pub.public_bytes(serialization.Encoding.X962,
                                    serialization.PublicFormat.UncompressedPoint)
    cred_id_expected = hashlib.sha256(uncompressed).digest()
    try:
        key_id_bytes = base64.b64decode(key_id)
    except Exception as exc:  # noqa: BLE001
        raise AttestError("key_id is not valid base64: %s" % exc)
    if cred_id_expected != key_id_bytes:
        raise AttestError("key_id does not match the attested public key")

    # 4. authData checks: rpIdHash == SHA-256(appId), counter 0, aaguid matches the environment.
    parsed = _parse_auth_data(auth_data)
    if parsed["rp_id_hash"] != hashlib.sha256(_app_id(team_id, bundle_id).encode("ascii")).digest():
        raise AttestError("rpIdHash does not match this app")
    if parsed["sign_count"] != 0:
        raise AttestError("attestation counter is not 0")
    expected_aaguid = _AAGUID.get(environment)
    if expected_aaguid is not None and parsed["aaguid"] != expected_aaguid:
        raise AttestError("aaguid does not match the %s environment" % environment)
    if parsed["cred_id"] != key_id_bytes:
        raise AttestError("attested credential id does not match key_id")

    public_key_pem = pub.public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    ).decode("ascii")
    if store is not None:
        store.add_key(key_id, public_key_pem)
    return public_key_pem


def verify_assertion(key_id, assertion_bytes, client_data, challenge, *, team_id, bundle_id,
                     store):
    """Verify a per-call App Attest assertion and advance the stored counter.

    Args:
        key_id: the attested credential id (must already be in ``store``).
        assertion_bytes: the raw CBOR assertion from ``generateAssertion``.
        client_data: the exact bytes the device signed over (here the request body).
        challenge: the server challenge echoed in the request (must be live).
        team_id/bundle_id: this app's identifiers (for the rpIdHash check).
        store: the ``AttestStore`` holding the key and its last counter.

    Returns:
        the new counter (int). Raises ``AttestError`` on any failure (missing key, bad signature,
        non-increasing counter = replay/clone).
    """
    import cbor2
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    if not consume_challenge(challenge):
        raise AttestError("unknown or expired challenge")
    record = store.get_key(key_id)
    if record is None:
        raise AttestError("unknown key_id (attest first)")
    public_key_pem, last_counter = record
    try:
        obj = cbor2.loads(assertion_bytes)
    except Exception as exc:  # noqa: BLE001
        raise AttestError("assertion is not valid CBOR: %s" % exc)
    signature = obj.get("signature")
    auth_data = obj.get("authenticatorData")
    if not signature or not auth_data:
        raise AttestError("assertion missing signature or authenticatorData")

    # nonce = SHA-256(authData || SHA-256(clientData)); the signature is over that nonce.
    client_data_hash = hashlib.sha256(client_data).digest()
    nonce = hashlib.sha256(auth_data + client_data_hash).digest()
    pub = serialization.load_pem_public_key(public_key_pem.encode("ascii"))
    try:
        pub.verify(signature, nonce, ec.ECDSA(hashes.SHA256()))
    except Exception as exc:  # noqa: BLE001
        raise AttestError("assertion signature does not verify: %s" % exc)

    parsed = _parse_auth_data(auth_data)
    if parsed["rp_id_hash"] != hashlib.sha256(_app_id(team_id, bundle_id).encode("ascii")).digest():
        raise AttestError("assertion rpIdHash does not match this app")
    new_counter = parsed["sign_count"]
    if new_counter <= last_counter:
        raise AttestError("assertion counter did not increase (replay or cloned key)")
    store.set_counter(key_id, new_counter)
    return new_counter
