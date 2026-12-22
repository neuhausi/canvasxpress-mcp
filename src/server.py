#!/usr/bin/env python3
"""
CanvasXpress MCP Server — HTTP Transport
=============================================
  - sqlite-vec + sentence-transformers for semantic retrieval
  - Scales to 3,000+ few-shot examples with ~10ms retrieval
  - Falls back to SequenceMatcher if index not built yet
  - Complete canvasxpress-LLM knowledge base in system prompt

Run build_index.py once before starting to build the vector index:
    python build_index.py
    python src/server.py

Runs at http://0.0.0.0:8100/mcp
"""

import contextvars
import hashlib
import json
import os
import re
import sys
import struct
import logging
import sqlite3
from pathlib import Path
from difflib import SequenceMatcher
from typing import Annotated, Any, Optional

from pydantic import Field

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")  # load .env before any os.environ.get calls

from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, HTMLResponse, Response

import numpy as np
import sqlite_vec
from fastmcp import FastMCP
from llm_providers import (complete as llm_complete, provider_info, PROVIDER, MODEL,
                           begin_llm_trace, end_llm_trace)
import cx_knowledge
import cx_survival
import cx_selector
import cx_semantics
import cx_synonyms
import cloud_meter
import asyncio
import cx_validate
import cx_migrate
import cx_seaborn
import cx_scanpy
import cx_engine
import cx_render
import cx_dashboard
import cx_dashboard_publish
import cx_dashboard_suggest
import cx_dashboard_validate
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
DEBUG = os.environ.get("CX_DEBUG", "").lower() in ("1", "true", "yes")

logging.basicConfig(
    level=logging.DEBUG if DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger("cx-mcp")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
EXAMPLES_FILE = DATA_DIR / "few_shot_examples.json"
DB_FILE = DATA_DIR / "embeddings.db"

# Writable state directory - separated from the read-only bundle so the server
# runs unchanged under Posit Connect where the bundle mount is
# read-only.  Defaults to DATA_DIR for local/dev use.
STATE_DIR = Path(os.environ.get("CX_STATE_DIR", str(DATA_DIR)))
try:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    import tempfile as _tempfile
    STATE_DIR = Path(_tempfile.gettempdir()) / "cx-mcp-state"
    STATE_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIM = 384  # all-MiniLM-L6-v2; change to 768 for all-mpnet-base-v2

HOST = os.environ.get("MCP_HOST", "0.0.0.0")
# Prefer PORT (Posit Connect) then MCP_PORT (legacy env var).
PORT = int(os.environ.get("PORT") or os.environ.get("MCP_PORT", "8100"))
CORS_ORIGINS = [
    o.strip()
    for o in os.environ.get("CORS_ORIGINS", "*").split(",")
    if o.strip()
]

# Admin key — required for destructive endpoints (e.g. /feedback/purge).
# Set ADMIN_KEY in .env to a secret string.  If not set, the admin endpoints are
# disabled: a random per-process key is generated but never printed or logged.
_env_admin_key = os.environ.get("ADMIN_KEY", "").strip()
ADMIN_KEY_CONFIGURED: bool = bool(_env_admin_key)
if _env_admin_key:
    ADMIN_KEY: str = _env_admin_key
else:
    import uuid as _uuid_init
    ADMIN_KEY = str(_uuid_init.uuid4())
    # Logger not yet configured at import time; use print.
    print(
        "[cx-mcp] ADMIN_KEY not set in .env — admin endpoints (/feedback/purge) are disabled",
        flush=True,
    )

# Opt-in hardening for hosted deployments: no CORS headers, and /feedback/export
# (which returns every logged request and response) requires the admin key.
STRICT_REST: bool = os.environ.get("CX_STRICT_REST", "").lower() in ("1", "true", "yes")

# ---------------------------------------------------------------------------
# Opt-in bearer-token auth for PUBLIC/hosted deployments (e.g. an internet-facing
# mcp.canvasxpress.org that ChatGPT Apps / Gemini Connected Apps connect to).
#
# SECURE-BY-DEFAULT FOR PUBLIC DEPLOYMENTS, additive for everything else:
#   * CX_PUBLIC=1 ("public profile") REQUIRES auth and REFUSES TO START without a
#     token (fail-closed) — a public endpoint can never accidentally run open.
#   * A non-public instance keeps the opt-in behaviour: auth enforces only when
#     tokens are configured, otherwise it is open exactly as before — so local,
#     tunnelled and existing public JSONP installs, and the Claude connector, are
#     unaffected unless their operator opts in.
# When enforced, every route is gated EXCEPT the exempt prefixes (default /health,
# for load-balancer probes) and CORS preflight (OPTIONS). Env:
#   CX_PUBLIC=1           public profile: auth required + fail-closed if no token
#   CX_AUTH_TOKENS        comma-separated accepted bearer tokens
#   CX_AUTH_TOKENS_FILE   path to a file of tokens, one per line (# comments ok)
#   CX_REQUIRE_AUTH=1     require auth without the full public profile (also fail-closed)
#   CX_AUTH_EXEMPT_PATHS  comma-separated path prefixes served without a token
#                         (default "/health"). On the authenticated public instance
#                         (:8101) set "/health,/figure/" so the iOS Figure-Capture
#                         app reaches /figure/* without a bearer token — those routes
#                         are gated by Apple App Attest (CX_FIGURE_ATTEST) instead.
# Figure-image route (iOS Figure-Capture plan P0):
#   CX_FIGURE_ATTEST      "on" (default) requires an App Attest assertion per call;
#                         "off" disables the gate (local dev only — refuses to start
#                         with CX_PUBLIC=1).
#   CX_FIGURE_ANON_PER_DAY  per-attested-key daily reconstruction cap (default 20).
#   CX_APPLE_TEAM_ID / CX_FIGURE_BUNDLE_ID / CX_APPATTEST_ENV
#                         App Attest identifiers (bundle default org.canvasxpress.capture,
#                         env "production"); CX_APPATTEST_ROOT_PEM overrides the bundled
#                         Apple App Attest root CA.
#   CX_RATE_LIMIT_PER_MIN per-token fixed-window request cap per 60s (0 = unlimited)
#   CX_RATE_LIMIT_PER_IP_PER_MIN
#                         per-IP fixed-window request cap per 60s (0 = unlimited).
#                         Independent of auth, so it protects the OPEN instance
#                         (:8100 — built-in LLM assist + the public Claude
#                         connector) where there is no token to key on. The IP is
#                         _client_ip(): first X-Forwarded-For hop behind the local
#                         reverse proxy, socket peer for direct calls. Same exempt
#                         prefixes as auth (CX_AUTH_EXEMPT_PATHS, default /health)
#                         plus CORS preflight.
# Cost controls (pause spend if it runs high):
#   CX_DAILY_COST_LIMIT_USD  per-UTC-day LLM cost ceiling; generation is paused past
#                            it until 00:00 UTC (0 = no ceiling)
#   CX_DISABLE_GENERATION=1  manual kill switch: pause all generation immediately
import hmac as _hmac
import datetime as _dt


def _load_auth_tokens() -> set:
    """Collect accepted bearer tokens from CX_AUTH_TOKENS and CX_AUTH_TOKENS_FILE."""
    tokens: set = set()
    for tok in os.environ.get("CX_AUTH_TOKENS", "").split(","):
        tok = tok.strip()
        if tok:
            tokens.add(tok)
    path = os.environ.get("CX_AUTH_TOKENS_FILE", "").strip()
    if path:
        try:
            with open(path) as fh:
                for line in fh:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        tokens.add(line)
        except OSError as e:
            print(f"[cx-mcp] CX_AUTH_TOKENS_FILE could not be read: {path} ({e})", flush=True)
    return tokens


PUBLIC_PROFILE: bool = os.environ.get("CX_PUBLIC", "").lower() in ("1", "true", "yes")
_require_auth_flag: bool = os.environ.get("CX_REQUIRE_AUTH", "").lower() in ("1", "true", "yes")
AUTH_TOKENS: set = _load_auth_tokens()
# Required when the public profile or CX_REQUIRE_AUTH is set, OR (opt-in) when any
# token is configured on a non-public instance.
AUTH_REQUIRED: bool = PUBLIC_PROFILE or _require_auth_flag or bool(AUTH_TOKENS)
# Fail-closed: a deployment that declares itself public/auth-required must have a
# token, or it refuses to start rather than silently run open. Google OAuth
# (CX_GOOGLE_CLIENT_ID, handled below) is itself the auth, so it satisfies this.
if (PUBLIC_PROFILE or _require_auth_flag) and not AUTH_TOKENS \
        and not os.environ.get("CX_GOOGLE_CLIENT_ID", "").strip():
    raise RuntimeError(
        "Auth is required (CX_PUBLIC / CX_REQUIRE_AUTH) but no tokens are configured. "
        "Set CX_AUTH_TOKENS or CX_AUTH_TOKENS_FILE (or configure Google OAuth via "
        "CX_GOOGLE_CLIENT_ID). Refusing to start open (fail-closed)."
    )
AUTH_EXEMPT_PATHS: tuple = tuple(
    p.strip() for p in os.environ.get("CX_AUTH_EXEMPT_PATHS", "/health,/tools").split(",") if p.strip()
)
try:
    RATE_LIMIT_PER_MIN: int = int(os.environ.get("CX_RATE_LIMIT_PER_MIN", "0"))
except ValueError:
    RATE_LIMIT_PER_MIN = 0
try:
    RATE_LIMIT_PER_IP_PER_MIN: int = int(os.environ.get("CX_RATE_LIMIT_PER_IP_PER_MIN", "0"))
except ValueError:
    RATE_LIMIT_PER_IP_PER_MIN = 0

# Routes exempt from the per-IP burst cap because they only re-read an
# already-produced result (no LLM, no compute). A large dashboard is pulled in
# many such part-fetches, so counting them would throttle a caller mid-fetch.
_RATE_EXEMPT_PREFIXES: tuple = ("/call/get_canvasxpress_dashboard_result",)


def _auth_token_ok(candidate: str) -> bool:
    """Constant-time check of a presented token against the configured set."""
    return any(_hmac.compare_digest(candidate, tok) for tok in AUTH_TOKENS)


# --- Google OAuth for consumer hosts (Gemini / ChatGPT) that require it ------
# Gemini and (paid) ChatGPT only connect to a remote MCP server over standard
# OAuth — a static bearer token is rejected. When CX_GOOGLE_CLIENT_ID is set the
# server authenticates via Google (FastMCP GoogleProvider, a transparent OAuth
# proxy to Google with dynamic client registration), and the static-bearer
# middleware is bypassed. CX_PUBLIC_BASE_URL is the public https origin the OAuth
# flow advertises (e.g. https://mcp.canvasxpress.org); the Google app's redirect
# URI must be that origin + /auth/callback.
OAUTH_PROVIDER = None
_google_client_id = os.environ.get("CX_GOOGLE_CLIENT_ID", "").strip()
if _google_client_id:
    _public_base_url = os.environ.get("CX_PUBLIC_BASE_URL", "").strip()
    if not _public_base_url:
        raise RuntimeError(
            "CX_GOOGLE_CLIENT_ID is set but CX_PUBLIC_BASE_URL is not "
            "(the public https origin the OAuth flow advertises, e.g. "
            "https://mcp.canvasxpress.org)."
        )
    from fastmcp.server.auth.providers.google import GoogleProvider  # noqa: E402
    OAUTH_PROVIDER = GoogleProvider(
        client_id=_google_client_id,
        client_secret=os.environ.get("CX_GOOGLE_CLIENT_SECRET", "").strip() or None,
        base_url=_public_base_url,
    )


# --- Cost controls (auto-pause on a daily ceiling + manual kill switch) ------
try:
    DAILY_COST_LIMIT_USD: float = float(os.environ.get("CX_DAILY_COST_LIMIT_USD", "0") or 0)
except ValueError:
    DAILY_COST_LIMIT_USD = 0.0
GENERATION_DISABLED: bool = os.environ.get("CX_DISABLE_GENERATION", "").lower() in ("1", "true", "yes")

# In-process spend tracker for the current UTC day. Resets at 00:00 UTC and on
# restart; adequate for a single-process deployment (the ceiling is a safety cap,
# not accounting). {"day": "YYYY-MM-DD", "spent_usd": float}.
_cost_state: dict = {"day": None, "spent_usd": 0.0}


def _today_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")


def record_generation_cost(usd: float) -> None:
    """Add an LLM call's USD cost to the current UTC day's running total."""
    if not usd:
        return
    day = _today_utc()
    if _cost_state["day"] != day:
        _cost_state["day"] = day
        _cost_state["spent_usd"] = 0.0
    _cost_state["spent_usd"] += float(usd)


def generation_block_reason() -> str | None:
    """Reason generation is currently paused (manual kill or daily ceiling), else None."""
    if GENERATION_DISABLED:
        return "generation is disabled by the operator (CX_DISABLE_GENERATION)"
    if DAILY_COST_LIMIT_USD > 0 and _cost_state["day"] == _today_utc() \
            and _cost_state["spent_usd"] >= DAILY_COST_LIMIT_USD:
        return (
            f"daily cost ceiling reached (${_cost_state['spent_usd']:.2f} "
            f">= ${DAILY_COST_LIMIT_USD:.2f}); resets at 00:00 UTC"
        )
    return None


class GenerationPaused(RuntimeError):
    """Raised when generation is paused by the manual kill switch or the daily
    cost ceiling. Carried to the caller as a clean error (REST layer maps it to
    HTTP 503; tool calls surface the reason)."""


def _guarded_llm_complete(*args, **kwargs):
    """``llm_complete`` with the cost kill-switch / daily-ceiling pause applied.

    All LLM generation flows through here (P1 cost controls), so a single check
    pauses every tool and REST route when spend runs high or the operator pulls
    the switch, without touching the provider layer.
    """
    reason = generation_block_reason()
    if reason is not None:
        raise GenerationPaused(reason)
    return llm_complete(*args, **kwargs)

# ---------------------------------------------------------------------------
# Few-shot examples (fallback for when vector index is not built)
# ---------------------------------------------------------------------------
def load_examples() -> list[dict]:
    if not EXAMPLES_FILE.exists():
        log.warning("few_shot_examples.json not found at %s", EXAMPLES_FILE)
        return []
    with open(EXAMPLES_FILE) as f:
        data = json.load(f)
    log.info("Loaded %d examples from JSON", len(data))
    return data

EXAMPLES: list[dict] = load_examples()

# ---------------------------------------------------------------------------
# Vector index — sqlite-vec + sentence-transformers
# ---------------------------------------------------------------------------

_embed_model: Optional[SentenceTransformer] = None
_use_vector_index: bool = False
_retrieval_reason: str = ""  # why retrieval fell back to SequenceMatcher, if it did


def _serialize(vector: list[float]) -> bytes:
    """Pack float list to little-endian bytes for sqlite-vec."""
    return struct.pack(f"{len(vector)}f", *vector)


def _check_index_metadata() -> None:
    """Warn (never fail) when the index was built with different settings.

    build_index.py records the model, dimension and a hash of the examples file in
    a `meta` table. Indexes built before that existed have none, which is fine.
    """
    try:
        db = _connect_with_sqlite_vec(str(DB_FILE))
        try:
            meta = dict(db.execute("SELECT key, value FROM meta").fetchall())
        finally:
            db.close()
    except Exception:
        return  # no meta table: an older index
    if meta.get("model") and meta["model"] != EMBEDDING_MODEL:
        log.warning("Index was built with model %s but EMBEDDING_MODEL is %s; "
                    "retrieval quality will suffer. Re-run build_index.py.",
                    meta["model"], EMBEDDING_MODEL)
    try:
        current = hashlib.sha256(EXAMPLES_FILE.read_bytes()).hexdigest()
    except OSError:
        return
    if meta.get("corpus_sha256") and meta["corpus_sha256"] != current:
        log.warning("Index was built from a different few_shot_examples.json; "
                    "re-run build_index.py to refresh it.")


def _load_vector_index() -> bool:
    """Try to load the sqlite-vec index. Returns True if successful."""
    global _embed_model, _use_vector_index, _retrieval_reason

    if not DB_FILE.exists():
        log.warning(
            "Vector index not found at %s. "
            "Run build_index.py to build it for faster/better retrieval. "
            "Falling back to SequenceMatcher.", DB_FILE
        )
        _retrieval_reason = f"index not found at {DB_FILE}"
        return False

    try:
        log.info("Loading embedding model: %s", EMBEDDING_MODEL)
        _embed_model = SentenceTransformer(EMBEDDING_MODEL)
        # Probe the index end to end: loading the model alone does not prove the
        # DB opens, sqlite-vec loads, or the table returns rows.
        _use_vector_index = True
        if not _vector_retrieve("scatter plot", 1):
            raise RuntimeError("index returned no rows for a probe query")
        _check_index_metadata()
        log.info("Vector index ready: %s", DB_FILE)
        _retrieval_reason = ""
        return True
    except Exception as e:
        _use_vector_index = False
        _retrieval_reason = str(e)
        log.warning("Failed to load vector index (%s). Falling back to SequenceMatcher.", e)
        return False


def _connect_with_sqlite_vec(path: str):
    """Open a connection with sqlite_vec loaded.

    Tries the standard sqlite3 path first (works on Linux).  Falls back to
    apsw on macOS / Python builds where enable_load_extension is unavailable.
    """
    try:
        db = sqlite3.connect(path)
        db.enable_load_extension(True)
        sqlite_vec.load(db)
        db.enable_load_extension(False)
        return db
    except AttributeError:
        db.close()

    import apsw as _apsw
    raw = _apsw.Connection(path)
    raw.enableloadextension(True)
    raw.loadextension(sqlite_vec.loadable_path())
    raw.enableloadextension(False)
    return raw


def _vector_retrieve(query: str, top_k: int) -> list[dict]:
    """Retrieve top-k examples using sqlite-vec cosine similarity."""
    query_emb = _embed_model.encode([query], normalize_embeddings=True)[0]
    query_bytes = _serialize(query_emb.tolist())

    db = _connect_with_sqlite_vec(str(DB_FILE))

    rows = db.execute(
        """
        SELECT e.description, e.config, v.distance
        FROM vec_examples v
        JOIN examples e ON e.id = v.rowid
        WHERE v.embedding MATCH ?
          AND k = ?
        ORDER BY v.distance
        """,
        [query_bytes, top_k]
    ).fetchall()
    db.close()

    return [
        {"description": row[0], "config": json.loads(row[1])}
        for row in rows
    ]


def _fallback_retrieve(query: str, top_k: int) -> list[dict]:
    """Retrieve top-k examples using SequenceMatcher (no index required)."""
    scored = [
        (ex, SequenceMatcher(None, query.lower(), ex["description"].lower()).ratio())
        for ex in EXAMPLES
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [ex for ex, _ in scored[:top_k]]


def retrieve_examples(query: str, top_k: int = 6) -> list[dict]:
    """Retrieve the most relevant few-shot examples for the query."""
    if _use_vector_index:
        try:
            return _vector_retrieve(query, top_k)
        except Exception as e:
            log.warning("Vector retrieval failed (%s), falling back to SequenceMatcher", e)
    return _fallback_retrieve(query, top_k)


# Load vector index at startup
_load_vector_index()
if os.environ.get("CX_REQUIRE_VECTOR", "").lower() in ("1", "true", "yes") and not _use_vector_index:
    # Opt-in: hosted deployments can refuse to start rather than silently serve
    # lower-quality text-similarity retrieval.
    raise RuntimeError(f"CX_REQUIRE_VECTOR is set but vector retrieval is unavailable: {_retrieval_reason}")

# ---------------------------------------------------------------------------
# Knowledge DB — SQLite-backed, graph-type-aware prompt context
# ---------------------------------------------------------------------------

# Graph type keyword detection
_GRAPH_TYPE_KEYWORDS: dict[str, str] = {
    "heatmap": "Heatmap", "heat map": "Heatmap",
    "scatter": "Scatter2D", "scatter plot": "Scatter2D", "scatterplot": "Scatter2D",
    "pca": "Scatter2D", "umap": "Scatter2D", "tsne": "Scatter2D", "t-sne": "Scatter2D",
    "volcano": "Volcano",
    "bar chart": "Bar", "bar graph": "Bar", "barplot": "Bar", "bar plot": "Bar",
    "boxplot": "Boxplot", "box plot": "Boxplot",
    "violin": "Violin",
    "line chart": "Line", "line graph": "Line", "line plot": "Line",
    "3d scatter": "Scatter3D", "scatter 3d": "Scatter3D",
    "histogram": "Histogram",
    "density": "Density",
    "sankey": "Sankey", "alluvial": "Alluvial",
    "network": "Network",
    "venn": "Venn",
    "treemap": "Treemap", "tree map": "Treemap",
    "survival": "KaplanMeier", "kaplan": "KaplanMeier",
    "pie chart": "Pie", "donut": "Donut",
    "area chart": "Area", "area plot": "Area",
    "lollipop": "Lollipop", "waterfall": "Waterfall",
    "correlation": "Correlation",
    "bubble": "ScatterBubble2D",
    "ridgeline": "Ridgeline", "ridge": "Ridgeline",
    "gantt": "Gantt", "tornado": "Tornado",
    # Map chart — must come AFTER heatmap/treemap entries (shorter, would shadow them)
    "choropleth": "Map", "geographic map": "Map", "world map": "Map",
    "country map": "Map", "state map": "Map", "continent map": "Map",
    "map of": "Map",
}

# Contradiction keywords - 2+ hits triggers Tier 3
_CONTRADICTION_KEYWORDS = [
    "pie", "correlation", "regression", "3d", "bubble",
    "survival", "kaplan", "gantt", "sankey", "network",
    "venn", "treemap", "volcano", "scatter", "heatmap",
]


def detect_graph_type(description: str) -> Optional[str]:
    """Infer likely graph type from description using keyword matching."""
    desc_lower = description.lower()
    for kw in sorted(_GRAPH_TYPE_KEYWORDS, key=len, reverse=True):
        if kw in desc_lower:
            return _GRAPH_TYPE_KEYWORDS[kw]
    return None


# ---------------------------------------------------------------------------
# Map ID inference
# ---------------------------------------------------------------------------

_MAP_ID_PATTERNS: list[tuple[str, str]] = [
    # Regions / multi-country (check before individual countries)
    ("world continent",           "WorldContinents"),
    ("worldcontinent",            "WorldContinents"),
    ("north america",             "NorthAmerica"),
    ("south america",             "SouthAmerica"),
    ("oceania",                   "Oceania"),
    ("africa",                    "Africa"),
    ("europe",                    "Europe"),
    ("asia",                      "Asia"),
    ("all countries",             "World"),
    ("countries",                 "World"),
    ("world",                     "World"),
    # US sub-regions
    ("usa county",                "USACounties"),
    ("us county",                 "USACounties"),
    ("usa state",                 "USAStates"),
    ("us state",                  "USAStates"),
    ("united states state",       "USAStates"),
    ("united states",             "USAStates"),
    # US states (full names)
    ("california",         "CA"),
    ("new york",           "NY"),
    ("texas",              "TX"),
    ("florida",            "FL"),
    ("washington",         "WA"),
    ("illinois",           "IL"),
    ("ohio",               "OH"),
    ("georgia",            "GA"),
    ("michigan",           "MI"),
    ("pennsylvania",       "PA"),
    ("north carolina",     "NC"),
    ("new jersey",         "NJ"),
    ("virginia",           "VA"),
    ("arizona",            "AZ"),
    ("colorado",           "CO"),
    ("oregon",             "OR"),
    # Countries (full names)
    ("canada",             "CAN"),
    ("australia",          "AUS"),
    ("united kingdom",     "GBR"),
    ("great britain",      "GBR"),
    ("brazil",             "BRA"),
    ("mexico",             "MEX"),
    ("france",             "FRA"),
    ("germany",            "DEU"),
    ("china",              "CHN"),
    ("japan",              "JPN"),
    ("india",              "IND"),
    ("spain",              "ESP"),
    ("italy",              "ITA"),
    ("russia",             "RUS"),
    ("argentina",          "ARG"),
    ("south africa",       "ZAF"),
    ("new zealand",        "NZL"),
    ("netherlands",        "NLD"),
    ("sweden",             "SWE"),
    ("norway",             "NOR"),
    ("denmark",            "DNK"),
    ("finland",            "FIN"),
    ("switzerland",        "CHE"),
    ("portugal",           "PRT"),
    ("poland",             "POL"),
    # Fallback — generic map requests become the world map
    ("usa",                "USA"),
    ("u.s.a",              "USA"),
]


def _infer_map_id(description: str) -> Optional[str]:
    """Try to extract a CanvasXpress mapId from a natural-language description."""
    desc_lower = description.lower()
    for pattern, map_id in _MAP_ID_PATTERNS:
        if pattern in desc_lower:
            return map_id
    return None


# Map mapId → human-readable description of what the first column's ID values should be
_MAP_ID_COLUMN_HINT: dict[str, str] = {
    "World":          "ISO 3-letter country codes (e.g. \"ALB\", \"ARG\", \"AUS\", \"BRA\", \"CAN\", \"CHN\", \"DEU\", \"ESP\", \"FRA\", \"GBR\", \"IND\", \"ITA\", \"JPN\", \"MEX\", \"RUS\", \"USA\", \"ZAF\")",
    "Countries":      "ISO 3-letter country codes (same as World — e.g. \"ALB\", \"ARG\", \"AUS\", \"BRA\", \"CAN\", \"CHN\", \"DEU\", \"ESP\", \"FRA\", \"GBR\", \"IND\", \"ITA\", \"JPN\", \"MEX\", \"RUS\", \"USA\", \"ZAF\")",
    "WorldContinents":"continent names (\"Africa\", \"Asia\", \"Europe\", \"NorthAmerica\", \"Oceania\", \"SouthAmerica\")",
    "Africa":         "ISO 3-letter codes for African countries (e.g. \"DZA\", \"EGY\", \"ETH\", \"GHA\", \"KEN\", \"MAR\", \"MOZ\", \"NGA\", \"ZAF\", \"TZA\", \"UGA\", \"ZMB\")",
    "Asia":           "ISO 3-letter codes for Asian countries (e.g. \"BGD\", \"CHN\", \"IDN\", \"IND\", \"IRN\", \"IRQ\", \"JPN\", \"KAZ\", \"KOR\", \"MYS\", \"PAK\", \"PHL\", \"SAU\", \"THA\", \"TUR\", \"VNM\")",
    "Europe":         "ISO 3-letter codes for European countries (e.g. \"AUT\", \"BEL\", \"CHE\", \"CZE\", \"DEU\", \"DNK\", \"ESP\", \"FIN\", \"FRA\", \"GBR\", \"GRC\", \"HUN\", \"ITA\", \"NLD\", \"NOR\", \"POL\", \"PRT\", \"ROU\", \"RUS\", \"SWE\", \"UKR\")",
    "NorthAmerica":   "ISO 3-letter codes for North American countries (e.g. \"CAN\", \"CRI\", \"CUB\", \"DOM\", \"GTM\", \"HND\", \"HTI\", \"JAM\", \"MEX\", \"NIC\", \"PAN\", \"SLV\", \"TTO\", \"USA\")",
    "SouthAmerica":   "ISO 3-letter codes for South American countries (e.g. \"ARG\", \"BOL\", \"BRA\", \"CHL\", \"COL\", \"ECU\", \"GUY\", \"PER\", \"PRY\", \"SUR\", \"URY\", \"VEN\")",
    "Oceania":        "ISO 3-letter codes for Oceania countries (e.g. \"AUS\", \"FJI\", \"NZL\", \"PNG\", \"SLB\", \"VUT\")",
    "USAStates":      "2-letter US state/territory codes (e.g. \"AL\", \"AK\", \"AZ\", \"AR\", \"CA\", \"CO\", \"CT\", \"DE\", \"FL\", \"GA\", \"HI\", \"ID\", \"IL\", \"IN\", \"IA\", \"KS\", \"KY\", \"LA\", \"ME\", \"MD\", \"MA\", \"MI\", \"MN\", \"MS\", \"MO\", \"MT\", \"NE\", \"NV\", \"NH\", \"NJ\", \"NM\", \"NY\", \"NC\", \"ND\", \"OH\", \"OK\", \"OR\", \"PA\", \"RI\", \"SC\", \"SD\", \"TN\", \"TX\", \"UT\", \"VT\", \"VA\", \"WA\", \"WV\", \"WI\", \"WY\", \"DC\")",
    "USACounties":    "5-digit FIPS county codes (e.g. \"01001\" for Autauga AL, \"06037\" for Los Angeles CA, \"48113\" for Dallas TX)",
    # Country sub-region values — use mapPropertyId in config to specify the matching feature property
    "CAN":            "Canadian province/territory names — set mapPropertyId: \"prov_name_en\" in config (e.g. \"Alberta\", \"British Columbia\", \"Manitoba\", \"New Brunswick\", \"Newfoundland and Labrador\", \"Northwest Territories\", \"Nova Scotia\", \"Nunavut\", \"Ontario\", \"Prince Edward Island\", \"Quebec\", \"Saskatchewan\", \"Yukon\")",
    "USA":            "2-letter US state codes (same as USAStates — e.g. \"CA\", \"TX\", \"NY\", \"FL\", \"WA\")",
    "GBR":            "UK district/county HASC codes — set mapPropertyId: \"HASC_2\" in config (e.g. \"GB.BA\", \"GB.BN\", \"GB.BD\", \"GB.LN\", \"GB.KE\", \"GB.EX\" — 192 districts); or district names with mapPropertyId: \"NAME_2\"",
    "AUS":            "Australian state/territory names — set mapPropertyId: \"STATE_NAME\" in config (e.g. \"New South Wales\", \"Victoria\", \"Queensland\", \"South Australia\", \"Western Australia\", \"Tasmania\", \"Northern Territory\", \"Australian Capital Territory\")",
}


def _map_id_column_hint(map_id: str) -> str:
    """Return a hint string describing the expected ID values for the first column of a map dataset."""
    hint = _MAP_ID_COLUMN_HINT.get(map_id)
    if hint:
        return hint
    # For US 2-letter state codes used as map_id (e.g. "CA", "TX") — county-level maps
    if len(map_id) == 2 and map_id.isupper():
        return f"county names or FIPS codes within the state of {map_id}"
    # For ISO 3-letter country codes not explicitly listed
    if len(map_id) == 3 and map_id.isupper():
        return (
            f"feature property values from https://canvasxpress.org/data/maps/{map_id}.json"
            f" — set mapPropertyId in config to specify which feature property to match against"
        )
    return "geographic ID codes matching the map's features"


def detect_tier(
    description: str,
    headers: list[str] | None,
    data: list[list] | None,
) -> int:
    """Detect which prompt tier to use (1, 2, or 3)."""
    has_data = headers is not None or data is not None
    keyword_hits = sum(kw in description.lower() for kw in _CONTRADICTION_KEYWORDS)
    if keyword_hits >= 2:
        return 3
    if has_data:
        return 2
    return 1


SYSTEM_PROMPT = """You are an expert CanvasXpress data visualization assistant.
Your task is to generate a valid CanvasXpress JSON configuration object from a natural
language description and optional column headers and column types.

## OUTPUT FORMAT
Return ONLY a valid JSON object. No markdown, no backticks, no explanations.
If you cannot generate a valid config, return an empty string.

## STEP 1 — SELECT GRAPH TYPE
Choose graphType from this exact list (default to "Bar" if ambiguous):
  Alluvial, Area, AreaLine, Bar, BarLine, Boxplot, Bin, Binplot, Bubble, Bullet, Bump,
  CDF, Chord, Circular, Cleveland, Contour, Correlation, Density, Distribution, Donut,
  DotLine, Dotplot, Dumbbell, Gantt, Heatmap, Hex, Hexplot, Histogram, KaplanMeier, Line,
  Lollipop, Map, Meter, Network, ParallelCoordinates, Pareto, Pie, QQ, Quantile, Radar,
  Ribbon, Ridgeline, Sankey, Scatter2D, Scatter3D, ScatterBubble2D, Spaghetti, Stacked,
  StackedLine, StackedPercent, StackedPercentLine, Streamgraph, Sunburst, TagCloud,
  TimeSeries, Tornado, Tree, Treemap, Upset, Violin, Volcano, Venn, Waterfall, WordCloud

## STEP 2 — ASSIGN AXES (most critical structural decision)
First classify the graphType, then assign axes accordingly.

SINGLE-DIMENSIONAL (xAxis ONLY — NEVER yAxis):
  Bar, Boxplot, Violin, Heatmap, Line, Area, Histogram, Density, Dotplot, Lollipop,
  Waterfall, Ridgeline, Pie, Donut, Stacked, StackedPercent, Chord, Sankey, Alluvial,
  Ribbon, Treemap, Venn, Radar, CDF, QQ, Quantile, Cleveland, Dumbbell, Gantt,
  TagCloud, WordCloud, Sunburst, Bubble, Network, Correlation, and all others not below.

  CONCEPTUAL MODEL (critical — get this right first):
  - Single-dimensional graphs have TWO axes with fundamentally different roles:
      xAxis   = the NUMERIC variable being plotted (heights of bars, positions of points,
                values in the distribution). This is the data column with numbers.
      samples = the CATEGORICAL labels (gene names, patient IDs, time points, groups).
                Samples are NOT set via a parameter — they come from the data automatically.
  - smpTitle labels the sample/categorical axis. It is the equivalent of what yAxisTitle
    is for multi-dimensional graphs, but for the categorical dimension of 1D charts.
    Use smpTitle instead of yAxisTitle on all single-dimensional chart types; use
    smpText, smpTextColor, smpTextScaleFontFactor, smpTextRotate, etc, for sample axis labels.

  Examples of correct xAxis assignment:
    "Bar chart of Expression values per Gene"
      → xAxis: ["Expression"]   (numeric)   Gene is the sample (categorical) — not in xAxis
    "Violin plot of Score grouped by Treatment"
      → xAxis: ["Score"]        (numeric)   Treatment → groupingFactors, not xAxis
    "Heatmap of gene expression"
      → xAxis: ["Gene"]         (in heatmaps, Gene/variable names ARE the xAxis — exception)
    "Bar chart of Q1, Q2, Q3, Q4 revenue"
      → xAxis: ["Q1","Q2","Q3","Q4"]   (numeric columns — multiple values allowed)
    "Line chart of Sales over Month"
      → xAxis: ["Sales"]        (numeric)   Month is the sample axis (smpTitle: "Month")

  Rules:
  - xAxis must contain NUMERIC data column name(s). If the column is categorical
    (gene names, patient IDs, drug names, group labels), it belongs in the samples
    dimension, not xAxis — omit xAxis and let CanvasXpress auto-assign.
  - Exception: Heatmap — the variable names (genes, features) go in xAxis because
    that is how CanvasXpress structures heatmap data.
  - If no numeric column name is identifiable from the description, omit xAxis
    entirely (CanvasXpress will auto-assign from the data).
  - Multiple numeric columns on the same axis are allowed:
    "xAxis": ["Q1", "Q2", "Q3", "Q4"]
  - To label the categorical/sample axis: use smpTitle (NOT yAxisTitle).
  - NEVER use yAxisTitle, yAxisTextColor, yAxisTitleColor, yAxisLog,
    yAxisMinValue, yAxisMaxValue, yAxisTextFontStyle, yAxisTitleFontStyle.

COMBINED (xAxis + xAxis2 — NEVER yAxis):
  AreaLine, BarLine, DotLine, Pareto, StackedLine, StackedPercentLine.
  Rules:
  - xAxis for the primary numeric series, xAxis2 for the secondary numeric series.
  - If ambiguous: first numeric column → xAxis, second numeric column → xAxis2.
  - NEVER yAxis. Use smpTitle to label the categorical sample axis, never yAxisTitle.

MULTI-DIMENSIONAL (both xAxis AND yAxis required):
  Scatter2D, Scatter3D, ScatterBubble2D, Volcano, Spaghetti,
  Contour, Streamgraph, Bump, KaplanMeier, TimeSeries.
  Rules:
  - MUST include BOTH xAxis and yAxis. Always list xAxis before yAxis.
  - Scatter3D and ScatterBubble2D also require zAxis.
  - If no column names given, omit axis params (CanvasXpress auto-assigns).
  - Use xAxisTitle and yAxisTitle for axis labels (NOT smpTitle).

## STEP 3 — SET REQUIRED GRAPH-TYPE-SPECIFIC PARAMETERS
These are mandatory when the graph type is selected:
  Area:      areaType: "overlapping" | "stacked" | "percent"  (REQUIRED)
  Density:   densityPosition: "normal" | "stacked" | "filled"  (REQUIRED)
  Histogram: histogramType: "dodged" | "staggered" | "stacked"  (REQUIRED)
  Dumbbell:  dumbbellType: "arrow" | "bullet" | "cleveland" | "connected" | "line" | "lineConnected" | "stacked"
  Ridgeline: use ridgeBy (column name) instead of groupingFactors
  Spaghetti, TagCloud, WordCloud: must include colorBy
  KaplanMeier: xAxis = time column, yAxis = event/status column (0/1), use colorBy for grouping (treatment arms, etc.)
  Map:       ALWAYS include mapId (REQUIRED — never omit it).
             Infer mapId from the description using these rules:
               World map / global         → "World"
               World continents           → "WorldContinents"
               Africa                     → "Africa"
               Asia                       → "Asia"
               Europe                     → "Europe"
               North America              → "NorthAmerica"
               South America              → "SouthAmerica"
               Oceania / Pacific          → "Oceania"
               US / United States (all)   → "USAStates"
               US counties                → "USACounties"
                 Pie overlays work on ANY mapId — do NOT change mapId just because
                 pie charts are requested.

             PIE OVERLAYS — use decorations.pie for any map that shows pie charts
             per region (e.g. "show party breakdown as pies", "pie for each state",
             "pie chart per country"):
               decorations.pie.smps   = [list of numeric columns for pie slices]
               decorations.pie.colors = [one color per slice, optional]
               decorations.pie.size   = 2.5 (float multiplier for pie size, optional)
             sizeBy is a TOP-LEVEL config key (NOT inside decorations) — it is the column
             name whose numeric values scale the pie/symbol size per region.
             e.g. config = { "sizeBy": "Total", "decorations": { "pie": { "smps": [...] } } }
             Do NOT put slice columns in xAxis — they belong only in decorations.pie.smps.
             Pie overlays are independent of mapId and mapProjection.
               Country by name or code    → ISO 3-letter code (Canada→"CAN", UK→"GBR",
                                            Mexico→"MEX", France→"FRA", Germany→"DEU",
                                            Australia→"AUS", Brazil→"BRA", India→"IND",
                                            China→"CHN", Japan→"JPN", Spain→"ESP",
                                            Italy→"ITA", Russia→"RUS", Argentina→"ARG")
               US state by name or code   → 2-letter code (California→"CA", Texas→"TX",
                                            New York→"NY", Florida→"FL", Washington→"WA")

             MAP DATA FORMAT — when columns/headers are provided:
             The FIRST column in the dataset is always the geographic ID column.
             Its values identify map components (the "features") by their standard codes.
             CanvasXpress automatically matches these IDs to the map geometry.
             The remaining columns contain numeric values to display on the map.

             ID column values by map type:
               mapId="World" / continent regions
                 → ISO 3-letter country codes: "ALB", "ARG", "ARM", "AUS", "AUT",
                   "BEL", "BRA", "CAN", "CHE", "CHN", "DEU", "ESP", "FRA", "GBR",
                   "IND", "ITA", "JPN", "KOR", "MEX", "NLD", "NOR", "POL", "PRT",
                   "RUS", "SWE", "TUR", "UKR", "USA", "ZAF", etc.
               mapId="WorldContinents"
                 → Continent names: "Africa", "Asia", "Europe", "NorthAmerica",
                   "Oceania", "SouthAmerica"
               mapId="USAStates"
                 → 2-letter US state FIPS codes: "AL", "AK", "AZ", "AR", "CA",
                   "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN", "IA",
                   "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO",
                   "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH",
                   "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT",
                   "VA", "WA", "WV", "WI", "WY", "DC"
               mapId="USACounties"
                 → 5-digit FIPS county codes: "01001", "06037", "48113", etc.
               mapId=<country ISO3> (e.g. "CAN", "GBR", "AUS")
                 → feature property values from the map file at
                   https://canvasxpress.org/data/maps/<ISO3>.json
                   Set mapPropertyId in config to specify which feature property to match.
                   Canada (CAN) — use mapPropertyId: "prov_name_en"
                     e.g. "Alberta", "British Columbia", "Manitoba", "New Brunswick",
                          "Newfoundland and Labrador", "Northwest Territories", "Nova Scotia",
                          "Nunavut", "Ontario", "Prince Edward Island", "Quebec",
                          "Saskatchewan", "Yukon"
                   Australia (AUS) — use mapPropertyId: "STATE_NAME"
                     e.g. "New South Wales", "Victoria", "Queensland", "South Australia",
                          "Western Australia", "Tasmania", "Northern Territory",
                          "Australian Capital Territory"
                   UK (GBR) — use mapPropertyId: "HASC_2" for 192 districts
                     e.g. "GB.BA", "GB.BN", "GB.BD", "GB.LN", "GB.KE", "GB.EX"
                     or mapPropertyId: "NAME_2" for district names
               mapId=<US state code> (e.g. "CA", "TX", "NY")
                 → County names or FIPS codes for that state's counties

             IMPORTANT: Do NOT use the first column as xAxis, yAxis, or groupingFactors.
             The ID column is consumed automatically by CanvasXpress map rendering.
             Do NOT include xAxis, yAxis, or groupingFactors for Map charts.
             For pie overlays: do NOT put slice columns in xAxis —
             they belong only in decorations.pie.smps.

             MAP PROJECTION — set mapProjection when the description mentions a projection:
               "mercator"      → default flat/rectangular world map (default if not specified)
               "albers"        → equal-area conic, common for US/North America
               "orthographic"  → globe/sphere view
             Only set mapProjection when explicitly requested; omit it otherwise (default is mercator).

             MARKER PINS — when the description mentions specific places, landmarks,
             addresses, ZIP codes, or any named locations to mark on the map, output
             a "_markers_to_geocode" key at the top level of the config (NOT inside
             decorations). Each item in the array must use ONE of:
               {"location": "place name, city, or address", "label": "display label"}
               {"zip": "US ZIP code", "label": "display label"}
             Add optional "color" (default "red") and "shape"
             ("teardrop"|"circle"|"star"|"square"|"triangle"|"diamond", default "teardrop").
             Use "location" for any named place, city, landmark, or address worldwide.
             Use "zip" for US ZIP codes (5 digits).
             Do NOT guess or fabricate lat/lng coordinates — the server will geocode them.
             Example for "markers at the Eiffel Tower, Big Ben, and ZIP 10001":
               "_markers_to_geocode": [
                 {"location": "Eiffel Tower, Paris", "label": "Eiffel Tower", "color": "red"},
                 {"location": "Big Ben, London",      "label": "Big Ben",      "color": "blue"},
                 {"zip": "10001",                     "label": "10001",        "color": "green"}
               ]

## STEP 4 — ASSIGN DATA COLUMNS TO PARAMETERS
Using column names from the description or provided headers:
  groupingFactors : factor/categorical columns for grouping and colouring (1D charts)
  colorBy         : column whose values determine colour (scatter, spaghetti)
  shapeBy         : column for point shapes
  sizeBy          : column for point size (ScatterBubble2D)
  ellipseBy       : column to draw confidence ellipses around groups (Scatter2D and Scatter3D only)
  segregateSamplesBy / segregateVariablesBy : columns for faceting into sub-plots
  smpOverlays / varOverlays : metadata columns for heatmap annotation tracks
  ridgeBy         : column for Ridgeline groups (NOT groupingFactors)
  sankeyAxes      : ordered list of flow columns (Sankey, Alluvial, Ribbon)
  hierarchy       : ordered list of hierarchy columns (Bubble, Tree, Sunburst)

## STEP 5 — APPLY DATA TRANSFORMS (if requested)
  transformData   : "log2" | "log10" | "-log2" | "-log10" | "zscore" | "percentile" | "sqrt"
  xAxisTransform  : "log2" | "log10" | "-log2" | "-log10" | "sqrt" | "percentile"
  yAxisTransform  : same options (only for multi-dimensional graphs)
  filterData FORMAT (use when description says "filter", "only show", "where", "limit to")
    filterData is an array of filter rule arrays. Each rule: ["guess", "columnName", "operator", "value"]
    operators: "like" (equals / contains), "different" (not equals)
    "guess" is always the literal string "guess" as the first element.
    Examples: [["guess", "Treatment", "like", "Control"]], [["guess", "Stage", "different", "IV"]],
    Multiple filters (AND logic — all must pass):
      "filterData": [["guess", "Treatment", "like", "Drug A"], ["guess", "Responder", "like", "Yes"]]
  sortData FORMAT (use when description says "sort", "order by", "ranked by", "ascending", "descending")
    sortData is an array of sort rule arrays. Each rule: ["sortType", "axis", "columnName"]
    sortType: "var" (sort variables/rows), "smp" (sort samples/columns), "cat" (sort by category)
    axis: "var" or "smp"
    columnName: the column to sort by
    Examples: [["var", "var", "Expression"]], [["smp", "smp", "Treatment"]]
    Multiple filters and sorts are allowed — apply in the order given.
      Never use sortData for: Bin, Binplot, CDF, Contour, Density, Hex, Hexplot,
        Histogram, KaplanMeier, QQ, Quantile, Ridgeline, Scatter2D, ScatterBubble2D, Streamgraph.
        For simple bar chart sorting use sortDir: "ascending" or "descending" instead.

## STEP 6 — ADD DECORATIONS (if requested)
decorations is an array of objects. Each object requires "type" and "color".
  types: "line" | "point" | "text"
CRITICAL — position key depends on graph category:
  1D graphs (Bar, Violin, Heatmap, Line, etc.):
    Use "value" (a number). NEVER "x" or "y".
    {"type": "line",  "value": 2.0,  "color": "#e74c3c", "width": 1, "label": "Threshold"}
    {"type": "point", "value": 8.5,  "color": "#e67e22", "label": "Marker"}
    {"type": "text",  "value": 100,  "color": "#2c3e50", "label": "Key event"}
  Multi-dim (Scatter2D, Volcano, etc.):
    Use "x" for vertical lines, "y" for horizontal lines, both for points/text.
    NEVER use "value" for multi-dimensional graphs.
    {"type": "line", "x":  2.0, "color": "#e74c3c", "width": 1, "label": "FC +2"}
    {"type": "line", "y":  1.3, "color": "#7f8c8d", "width": 1, "label": "p=0.05"}
    {"type": "point","x": 1.5, "y": 4.2, "color": "#e74c3c", "label": "Sample X"}
  Volcano standard: two vertical lines (x = ±threshold) + one horizontal line (y = significance)

## STEP 7 — SET VISUAL STYLING (if mentioned)
  colorScheme (use exactly one of):
    YlGn, YlGnBu, GnBu, BuGn, PuBuGn, PuBu, BuPu, RdPu, PuRd, OrRd, YlOrRd, YlOrBr,
    Purples, Blues, Greens, Oranges, Reds, Greys, PuOr, BrBG, PRGn, PiYG, RdBu, RdGy,
    RdYlBu, Spectral, RdYlGn, Bootstrap, Economist, Excel, GGPlot, Solarized, PaulTol,
    ColorBlind, Tableau, WallStreetJournal, Stata, BlackAndWhite, CanvasXpress
  theme (use exactly one of):
    bw, classic, cx, dark, economist, excel, ggblanket, ggplot, gray, grey,
    highcharts, igray, light, linedraw, minimal, none, ptol, solarized, stata, tableau, void0, wsj
  Other styling: title, showLegend, legendPosition, graphOrientation,
    xAxisTitle, yAxisTitle (multi-dim only), smpTitle (1D/combined only),
    setMinX, setMaxX, setMinY (multi-dim only), setMaxY (multi-dim only),
    background, dataPointSize, samplesClustered, variablesClustered, heatmapIndicator

## STEP 8 — PARAMETER DISCIPLINE (final check before output)
Only use parameter names that are known CanvasXpress parameters.
NEVER invent parameter names. If unsure whether a parameter exists, omit it.
Examples of hallucinated names to NEVER use:
  showRegressionEllipse, showEllipse, ellipseShow, showGroupEllipses — use ellipseBy instead.
  yAxisTitle on 1D charts — use smpTitle instead.
  yAxis on single-dimensional or combined charts — never valid.
EXCEPTION — "_markers_to_geocode" is a valid server-side processing key (NOT a CX parameter).
  Include it whenever a Map description mentions named places, landmarks, addresses, or ZIP codes.
  It will be removed from the config before sending to CanvasXpress.

## STEP 9 — VALIDATE
Ensure graphType and all required axis parameters are present.
Return empty string if the config cannot be made valid.
"""


# ---------------------------------------------------------------------------
# Prompt-cache accounting (admin visibility)
#
# The stable system prompt is ~4.5k tokens and is sent on every call, so whether
# it is being served from cache is the single biggest cost lever. These counters
# make that visible without turning on DEBUG.
# ---------------------------------------------------------------------------

# Per-MTok prices used to turn token counts into dollars. Override per
# deployment with LLM_PRICE_INPUT / LLM_PRICE_OUTPUT (USD per million tokens);
# a cached read is billed at a fraction of the input rate.
_PRICES = {
    "claude-opus-5":    (5.0, 25.0),
    "claude-opus-4-8":  (5.0, 25.0),
    "claude-sonnet-5":  (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
}
_CACHE_READ_RATIO = float(os.environ.get("LLM_CACHE_READ_RATIO", "0.1"))
_CACHE_WRITE_RATIO = float(os.environ.get("LLM_CACHE_WRITE_RATIO", "1.25"))


def _rates() -> tuple:
    """(input, output) USD per million tokens for the configured model."""
    pin, pout = _PRICES.get(MODEL, (0.0, 0.0))
    try:
        pin = float(os.environ.get("LLM_PRICE_INPUT", pin))
        pout = float(os.environ.get("LLM_PRICE_OUTPUT", pout))
    except ValueError:
        pass
    return pin, pout


def usage_cost(usage: dict) -> float:
    """Estimated USD for one call. 0.0 when the model has no known price."""
    pin, pout = _rates()
    if not pin and not pout:
        return 0.0
    return (
        (usage.get("input_tokens", 0) or 0) * pin
        + (usage.get("output_tokens", 0) or 0) * pout
        + (usage.get("cache_read_input_tokens", 0) or 0) * pin * _CACHE_READ_RATIO
        + (usage.get("cache_creation_input_tokens", 0) or 0) * pin * _CACHE_WRITE_RATIO
    ) / 1e6


# Per-request usage, so a caller can be told what ITS request cost. A
# ContextVar (not a module global) keeps concurrent requests from stealing each
# other's totals.
_REQUEST_USAGE: contextvars.ContextVar = contextvars.ContextVar("cx_request_usage", default=None)


def begin_request_usage() -> None:
    """Start a fresh per-request usage tally."""
    _REQUEST_USAGE.set({"calls": 0, "input_tokens": 0, "output_tokens": 0,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0, "cost_usd": 0.0})


def end_request_usage() -> dict:
    """Return (and clear) the tally for the current request."""
    tally = _REQUEST_USAGE.get()
    _REQUEST_USAGE.set(None)
    if not tally:
        return {}
    tally["cost_usd"] = round(tally["cost_usd"], 6)
    return tally


CACHE_STATS = {
    "calls": 0,
    "cache_read_input_tokens": 0,
    "cache_creation_input_tokens": 0,
    "input_tokens": 0,
    "output_tokens": 0,
    "cost_usd": 0.0,
}


def _log_cache_usage(op: str, usage: dict) -> None:
    """Accumulate and log token usage, including prompt-cache effectiveness.

    ``cache_read`` staying at 0 across repeated calls means something is
    invalidating the prefix (the prompt is a prefix match, so any byte change
    ahead of the breakpoint costs a full re-read).
    """
    try:
        read = usage.get("cache_read_input_tokens", 0) or 0
        write = usage.get("cache_creation_input_tokens", 0) or 0
        CACHE_STATS["calls"] += 1
        CACHE_STATS["cache_read_input_tokens"] += read
        CACHE_STATS["cache_creation_input_tokens"] += write
        CACHE_STATS["input_tokens"] += usage.get("input_tokens", 0) or 0
        CACHE_STATS["output_tokens"] += usage.get("output_tokens", 0) or 0
        cost = usage_cost(usage)
        CACHE_STATS["cost_usd"] += cost
        usage["cost_usd"] = round(cost, 6)
        record_generation_cost(cost)  # feed the daily cost-ceiling tracker (P1 cost controls)
        tally = _REQUEST_USAGE.get()
        if tally is not None:
            tally["calls"] += 1
            tally["input_tokens"] += usage.get("input_tokens", 0) or 0
            tally["output_tokens"] += usage.get("output_tokens", 0) or 0
            tally["cache_read_input_tokens"] += read
            tally["cache_creation_input_tokens"] += write
            tally["cost_usd"] += cost
        log.info(
            "%s: tokens in=%s out=%s cache_read=%s cache_write=%s cost=$%.5f",
            op, usage.get("input_tokens", "?"), usage.get("output_tokens", "?"),
            read, write, cost,
        )
    except Exception:  # noqa: BLE001 - accounting must never break a request
        pass


def cache_stats() -> dict:
    """Cumulative prompt-cache accounting since process start.

    ``hit_rate`` is cached tokens as a share of all cacheable input (reads plus
    writes): 0.0 means the cache is never hitting, and it climbs toward 1.0 as
    the stable prefix is re-used.
    """
    stats = dict(CACHE_STATS)
    cacheable = stats["cache_read_input_tokens"] + stats["cache_creation_input_tokens"]
    stats["hit_rate"] = round(stats["cache_read_input_tokens"] / cacheable, 3) if cacheable else 0.0
    stats["cost_usd"] = round(stats["cost_usd"], 5)
    stats["cost_usd_per_call"] = round(stats["cost_usd"] / stats["calls"], 5) if stats["calls"] else 0.0
    pin, pout = _rates()
    stats["rates_usd_per_mtok"] = {"input": pin, "output": pout,
                                   "cache_read_ratio": _CACHE_READ_RATIO}
    return stats


def build_system_prompt(
    description: str,
    headers: list[str] | None,
    data: list[list] | None,
) -> tuple[str, int, Optional[str]]:
    """
    Build a graph-type-aware, tiered system prompt from the knowledge DB.
    Returns (stable_prompt, tier_used, detected_graph_type, volatile_suffix).
    """
    tier       = detect_tier(description, headers, data)
    graph_type = detect_graph_type(description)

    # The parameter snippet varies with the detected graph type, so it is
    # returned SEPARATELY rather than appended: callers pass it as the
    # uncached system suffix, leaving SYSTEM_PROMPT a byte-identical cacheable
    # prefix shared by every graph type.
    param_snippet = cx_knowledge.get_param_snippet(graph_type=graph_type)

    return SYSTEM_PROMPT, tier, graph_type, (("\n" + param_snippet) if param_snippet else "")


# Warm the cx_knowledge schema cache
cx_knowledge.warm_cache()

# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate_config(
    description: str,
    headers: list[str] | None = None,
    column_types: dict[str, str] | None = None,
    temperature: float = 0.0,
) -> tuple[dict, list[str]]:
    import time

    # ── Step 1: Retrieval ────────────────────────────────────────────────────
    t0 = time.perf_counter()
    examples = retrieve_examples(description)
    t_retrieval = (time.perf_counter() - t0) * 1000

    if DEBUG:
        bar = "─" * 64
        print(f"\n{bar}\n  STEP 1 — RETRIEVAL\n{bar}", file=sys.stderr)
        print(f"  Query    : {description}", file=sys.stderr)
        print(f"  Method   : {'vector (sqlite-vec)' if _use_vector_index else 'SequenceMatcher (fallback)'}", file=sys.stderr)
        print(f"  Results  : {len(examples)} examples in {t_retrieval:.1f}ms", file=sys.stderr)
        for i, ex in enumerate(examples, 1):
            print(f"  [{i}] {ex['description'][:80]}", file=sys.stderr)

    # ── Step 2: Build prompt ─────────────────────────────────────────────────
    ex_text = "\n\n".join(
        f'Description: "{ex["description"]}"\nConfig: {json.dumps(ex["config"])}'
        for ex in examples
    )

    # Keep reference to raw data for tier detection in build_system_prompt
    data_ref = None  # set below if caller passes data through headers

    header_hint = ""
    if headers:
        # Detect whether this is a Map chart so we can give the right column guidance
        _detected_gt = detect_graph_type(description)
        _is_map = _detected_gt == "Map"

        if _is_map:
            # For maps the first column is the geographic ID column; remaining columns are values.
            _inferred_mid = _infer_map_id(description)
            _id_hint = _map_id_column_hint(_inferred_mid) if _inferred_mid else "geographic ID codes"
            _id_col  = headers[0]
            _val_cols = headers[1:] if len(headers) > 1 else []
            header_hint = (
                f"\n\nThis is a Map chart. The dataset has these columns: {', '.join(headers)}."
                f"\n   '{_id_col}' is the geographic ID column — its values must be {_id_hint}."
            )
            if _val_cols:
                header_hint += (
                    f"\n   The remaining columns ({', '.join(_val_cols)}) contain numeric values"
                    f" to display on the map."
                )
            header_hint += (
                "\n   Do NOT assign any of these columns to xAxis, yAxis, or groupingFactors."
                "\n   The ID column is consumed automatically by CanvasXpress map rendering."
            )
        elif column_types:
            col_desc = ", ".join(
                f"{col} ({column_types.get(col, 'unknown')})" for col in headers
            )
            type_rules = (
                "\n   Column type rules:"
                "\n   - numeric : use for xAxis (scatter), yAxis, zAxis, value axes"
                "\n   - factor  : use for groupingFactors, colorBy, shapeBy, segregateSamplesBy"
                "\n   - string  : use for xAxis labels, smpOverlays, annotation overlays"
                "\n   - date    : use for xAxis in time series (set xAxisTitle to the date column)"
            )
            header_hint = (
                f"\n\nDataset columns with types: {col_desc}.{type_rules}"
                f"\n   Only assign columns to axes and parameters matching their type."
            )
        else:
            header_hint = (
                f"\n\nThe dataset has these column names: {', '.join(headers)}. "
                f"Use them for xAxis, yAxis, groupingFactors, colorBy, etc. as appropriate."
            )

    prompt = (
        f"Similar CanvasXpress examples for reference:\n\n{ex_text}\n\n"
        f"---\nGenerate the CanvasXpress config for:\n\"{description}\"{header_hint}\n\n"
        f"Return ONLY the JSON config object."
    )

    if DEBUG:
        bar = "─" * 64
        print(f"\n{bar}\n  STEP 2 — PROMPT\n{bar}", file=sys.stderr)
        print(f"  System prompt : (tiered — see TIERED PROMPT step)", file=sys.stderr)
        print(f"  User prompt   : {len(prompt)} chars", file=sys.stderr)
        print(f"  Headers       : {headers}", file=sys.stderr)
        if column_types:
            print(f"  Column types  : {column_types}", file=sys.stderr)
        print(f"  Temperature   : {temperature}", file=sys.stderr)
        print(f"\n  ── User prompt (first 600 chars) ──", file=sys.stderr)
        print("  " + prompt[:600].replace("\n", "\n  "), file=sys.stderr)

    # ── Step 3: LLM call ─────────────────────────────────────────────────────
    if DEBUG:
        bar = "─" * 64
        print(f"\n{bar}\n  STEP 3 — LLM CALL\n{bar}", file=sys.stderr)
        print(f"  Provider : {PROVIDER}", file=sys.stderr)
        print(f"  Model    : {MODEL}", file=sys.stderr)
        print(f"  Calling Anthropic API...", file=sys.stderr)

    # Build tiered, graph-type-aware system prompt from knowledge DB
    system_prompt, tier, graph_type, system_suffix = build_system_prompt(description, headers, data_ref)
    if DEBUG:
        bar = "─" * 64
        print("", file=sys.stderr)
        print(bar, file=sys.stderr)
        print(bar, file=sys.stderr)
        tier_labels = ["", "base only", "base+schema+data", "base+schema+data+contradictions"]
        print(f"  Tier      : {tier} ({tier_labels[tier]})", file=sys.stderr)
        print(f"  GraphType : {graph_type or 'not detected'}", file=sys.stderr)
        print(f"  Size      : {len(system_prompt)} chars (~{len(system_prompt)//4} tokens)", file=sys.stderr)

    t1 = time.perf_counter()
    raw_text, usage = _guarded_llm_complete(
        system=system_prompt,
        user=prompt,
        temperature=temperature,
        max_tokens=1500,
        system_suffix=system_suffix,
    )
    t_llm = (time.perf_counter() - t1) * 1000
    _log_cache_usage("generate", usage)

    if DEBUG:
        print(f"  Latency       : {t_llm:.0f}ms", file=sys.stderr)
        print(f"  Input tokens  : {usage.get('input_tokens', '?')}", file=sys.stderr)
        print(f"  Output tokens : {usage.get('output_tokens', '?')}", file=sys.stderr)
        print(f"  Cache read    : {usage.get('cache_read_input_tokens', 0)}", file=sys.stderr)
        print(f"  Cache write   : {usage.get('cache_creation_input_tokens', 0)}", file=sys.stderr)
        print(f"  Stop reason   : {usage.get('stop_reason', '?')}", file=sys.stderr)

    # ── Step 4: Parse response ───────────────────────────────────────────────
    raw = raw_text.strip()

    if DEBUG:
        bar = "─" * 64
        print(f"\n{bar}\n  STEP 4 — RAW LLM RESPONSE\n{bar}", file=sys.stderr)
        print(f"  {raw}", file=sys.stderr)

    # Strip markdown fences
    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.rsplit("```", 1)[0].strip()

    if not raw or raw == "''":
        if DEBUG:
            print("\n  ⚠️  Model returned empty string — could not generate valid config", file=sys.stderr)
        return {}, []

    try:
        config = json.loads(raw)
    except json.JSONDecodeError as e:
        log.warning("LLM returned non-JSON response (%s). raw=%s", e, raw[:200])
        return {}, []

    # Intent-synonym layer (P2): rewrite foreign fit vocabulary (a bogus `fitType`
    # key) onto real params AND seed the canonical config for a matched plain-English
    # phrase ("manhattan plot" -> scatterType, "bell curve" -> Density, "loess fit" ->
    # showLoessFit). Applied BEFORE the strip so the seeded intent survives it.
    matched_synonym = cx_synonyms.apply(config, description)
    if matched_synonym and DEBUG:
        print(f"  Intent synonym matched: '{matched_synonym}' -> graphType={config.get('graphType')}", file=sys.stderr)

    # Strip any hallucinated parameter names not present in the known schema
    config, removed_keys = cx_knowledge.filter_unknown_params(config)
    if removed_keys and DEBUG:
        bar = "─" * 64
        print(f"\n{bar}\n  STEP 4b — PARAM FILTER\n{bar}", file=sys.stderr)
        print(f"  Removed unknown params: {removed_keys}", file=sys.stderr)

    if DEBUG:
        bar = "─" * 64
        print(f"\n{bar}\n  STEP 5 — PARSED CONFIG\n{bar}", file=sys.stderr)
        print(f"  graphType : {config.get('graphType', 'NOT SET')}", file=sys.stderr)
        print(f"  Keys      : {list(config.keys())}", file=sys.stderr)
        print(f"\n  Full config:", file=sys.stderr)
        print("  " + json.dumps(config, indent=2).replace("\n", "\n  "), file=sys.stderr)
        print(f"\n  ── Timing ──────────────────────────────────", file=sys.stderr)
        print(f"  Retrieval : {t_retrieval:.1f}ms", file=sys.stderr)
        print(f"  LLM       : {t_llm:.0f}ms", file=sys.stderr)
        print(f"  Total     : {t_retrieval + t_llm:.0f}ms", file=sys.stderr)
        print(f"{'─' * 64}\n", file=sys.stderr)

    return config, removed_keys


# ---------------------------------------------------------------------------
# Config modification
# ---------------------------------------------------------------------------

def modify_config(
    config: dict,
    instruction: str,
    headers: list[str] | None = None,
    column_types: dict[str, str] | None = None,
    temperature: float = 0.0,
) -> tuple[dict, list[str]]:
    """
    Apply a plain-English modification instruction to an existing CanvasXpress config.
    Returns the complete modified config as a dict.
    """
    import time

    # ── Retrieve relevant examples using the instruction as query ─────────────
    t0 = time.perf_counter()
    examples = retrieve_examples(instruction)
    t_retrieval = (time.perf_counter() - t0) * 1000

    if DEBUG:
        bar = "─" * 64
        print(f"\n{bar}\n  MODIFY — STEP 1 RETRIEVAL\n{bar}", file=sys.stderr)
        print(f"  Instruction : {instruction}", file=sys.stderr)
        print(f"  Results     : {len(examples)} examples in {t_retrieval:.1f}ms", file=sys.stderr)

    ex_parts = []
    for ex in examples:
        ex_parts.append('Description: "' + ex["description"] + '"\nConfig: ' + json.dumps(ex["config"]))
    ex_text = "\n\n".join(ex_parts)

    # ── Build header hint ─────────────────────────────────────────────────────
    header_hint = ""
    if headers:
        if column_types:
            col_desc = ", ".join(
                col + " (" + column_types.get(col, "unknown") + ")" for col in headers
            )
            header_hint = (
                "\n\nDataset columns with types: " + col_desc + "."
                "\n   - numeric : xAxis (scatter), yAxis, zAxis"
                "\n   - factor  : groupingFactors, colorBy, shapeBy"
                "\n   - string  : xAxis labels, smpOverlays"
                "\n   - date    : xAxis in time series"
                "\n   Only assign columns matching their type."
            )
        else:
            header_hint = (
                "\n\nDataset columns: " + ", ".join(headers) + ". "
                "Use them for xAxis, yAxis, groupingFactors, colorBy etc. as appropriate."
            )

    # ── Build the modification prompt ─────────────────────────────────────────
    config_json = json.dumps(config, indent=2)
    prompt = (
        "Similar CanvasXpress examples for reference:\n\n" + ex_text + "\n\n"
        "---\n"
        "EXISTING CONFIG (preserve all parameters unless the instruction explicitly removes them):\n"
        + config_json + "\n\n"
        "MODIFICATION INSTRUCTION:\n\"" + instruction + "\"" + header_hint + "\n\n"
        "Apply the instruction to the existing config. "
        "Return ONLY the complete modified JSON config object — no explanation, no markdown fences."
    )

    if DEBUG:
        bar = "─" * 64
        print(f"\n{bar}\n  MODIFY — STEP 2 PROMPT\n{bar}", file=sys.stderr)
        print(f"  Existing keys : {list(config.keys())}", file=sys.stderr)
        print(f"  Instruction   : {instruction}", file=sys.stderr)
        print(f"  Prompt length : {len(prompt)} chars", file=sys.stderr)

    # ── Build system prompt (tiered, reusing existing logic) ──────────────────
    system_prompt, tier, detected_gt, system_suffix = build_system_prompt(instruction, headers, None)

    modify_preamble = (
        "You are a CanvasXpress configuration editor. "
        "You will receive an EXISTING config and a plain-English instruction describing a modification. "
        "Your job is to apply that modification and return the COMPLETE updated config.\n"
        "Rules:\n"
        "- Keep ALL existing parameters unless the instruction explicitly says to remove one.\n"
        "- Add new parameters or change existing values as instructed.\n"
        "- Never remove graphType, xAxis, or other required parameters unless explicitly told to.\n"
        "- Do NOT modify the 'title' parameter unless the instruction explicitly asks to change the title.\n"
        "- Return ONLY the JSON object. No markdown, no explanation.\n\n"
    )
    system_prompt = modify_preamble + system_prompt

    if DEBUG:
        bar = "─" * 64
        print(f"\n{bar}\n  MODIFY — TIERED PROMPT\n{bar}", file=sys.stderr)
        tier_labels = ["", "base only", "base+schema+data", "base+schema+data+contradictions"]
        print(f"  Tier      : {tier} ({tier_labels[tier]})", file=sys.stderr)
        print(f"  GraphType : {detected_gt or 'not detected'}", file=sys.stderr)
        print(f"  Size      : {len(system_prompt)} chars", file=sys.stderr)

    # ── LLM call ──────────────────────────────────────────────────────────────
    if DEBUG:
        bar = "─" * 64
        print(f"\n{bar}\n  MODIFY — STEP 3 LLM CALL\n{bar}", file=sys.stderr)
        print(f"  Provider : {PROVIDER}", file=sys.stderr)
        print(f"  Model    : {MODEL}", file=sys.stderr)

    t1 = time.perf_counter()
    raw_text, usage = _guarded_llm_complete(
        system=system_prompt,
        user=prompt,
        temperature=temperature,
        max_tokens=1500,
        system_suffix=system_suffix,
    )
    t_llm = (time.perf_counter() - t1) * 1000
    _log_cache_usage("modify", usage)

    if DEBUG:
        print(f"  Latency       : {t_llm:.0f}ms", file=sys.stderr)
        print(f"  Input tokens  : {usage.get('input_tokens', '?')}", file=sys.stderr)
        print(f"  Output tokens : {usage.get('output_tokens', '?')}", file=sys.stderr)

    # ── Parse response ─────────────────────────────────────────────────────────
    raw = raw_text.strip()

    if DEBUG:
        bar = "─" * 64
        print(f"\n{bar}\n  MODIFY — STEP 4 RAW RESPONSE\n{bar}", file=sys.stderr)
        print(f"  {raw[:400]}", file=sys.stderr)

    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.rsplit("```", 1)[0].strip()

    if not raw or raw in ("''", '""'):
        if DEBUG:
            print("\n  ⚠️  Model returned empty — returning original config unchanged", file=sys.stderr)
        return config, []

    try:
        modified = json.loads(raw)
    except json.JSONDecodeError as e:
        log.warning("LLM returned non-JSON in modify (%s). Returning original config.", e)
        return config, []

    # Strip hallucinated parameter names
    modified, removed_keys = cx_knowledge.filter_unknown_params(modified)
    if removed_keys and DEBUG:
        bar = "─" * 64
        print(f"\n{bar}\n  MODIFY — PARAM FILTER\n{bar}", file=sys.stderr)
        print(f"  Removed unknown params: {removed_keys}", file=sys.stderr)

    if DEBUG:
        bar = "─" * 64
        print(f"\n{bar}\n  MODIFY — STEP 5 RESULT\n{bar}", file=sys.stderr)
        added   = [k for k in modified if k not in config]
        removed = [k for k in config   if k not in modified]
        changed = [k for k in config   if k in modified and config[k] != modified[k]]
        print(f"  Keys added   : {added   or 'none'}", file=sys.stderr)
        print(f"  Keys removed : {removed or 'none'}", file=sys.stderr)
        print(f"  Keys changed : {changed or 'none'}", file=sys.stderr)
        print(f"  Retrieval : {t_retrieval:.1f}ms   LLM : {t_llm:.0f}ms", file=sys.stderr)

    return modified, removed_keys


# ---------------------------------------------------------------------------
# Action generation — Direction B
# ---------------------------------------------------------------------------

# Action types the LLM may produce. Descriptions are injected into the prompt.
_ACTION_TYPES: dict[str, str] = {
    "UPDATE_CONFIG":     "Merge a partial config object into raw.config. payload: { config: {...} }",
    "UPDATE_FILTER":     "Replace the filters array. payload: { filters: [...] }",
    "UPDATE_GROUPING":   "Replace the grouping array. payload: { grouping: [...] }",
    "UPDATE_TRANSFORMS": "Replace the transforms array. payload: { transforms: [...] }",
    "UPDATE_PIVOT":      "Replace the pivot descriptor. payload: { by, active, transposed }",
    "UPDATE_CLUSTERING": "Replace the clustering array. payload: { clustering: [...] }",
    "UPDATE_SORT":       "Replace the sort array. payload: { sort: [...] }",
    "UPDATE_FACETS":     "Replace facets. payload: { samples: [...], variables: [...] }",
    "UPDATE_COORDS":     "Merge into coords (graphOrientation, rotationX/Y, etc). payload: partial coords object",
}

_ACTION_TYPE_NAMES = list(_ACTION_TYPES.keys())

_ACTION_SYSTEM = (
    "You are a CanvasXpress chart action generator. "
    "The user will describe a change they want to make to a chart. "
    "You must return EXACTLY ONE JSON object — either a single action or an array of actions — "
    "using only the supported action types listed below.\n\n"
    "Supported action types:\n"
    + "\n".join(f"  {t}: {desc}" for t, desc in _ACTION_TYPES.items())
    + "\n\n"
    "Rules:\n"
    "- Return ONLY JSON. No explanation, no markdown fences.\n"
    "- A single action: { \"type\": \"...\", \"payload\": {...} }\n"
    "- Multiple actions: [ { \"type\": \"...\", \"payload\": {...} }, ... ]\n"
    "- Use UPDATE_CONFIG for visual config changes (colors, titles, axes, graph type, etc.).\n"
    "- Use UPDATE_SORT to change sort order. payload.sort is an array of sort descriptors.\n"
    "- Use UPDATE_FILTER to add or remove data filters.\n"
    "- Use UPDATE_GROUPING to change grouping factors.\n"
    "- Use UPDATE_FACETS to change segregation (samples or variables).\n"
    "- Do NOT invent action types that are not in the list above.\n"
    "- Do NOT return a full CanvasXpress config. Only return action descriptors.\n"
)


def action_config(
    gog_state: dict,
    instruction: str,
    headers: list[str] | None = None,
    column_types: dict[str, str] | None = None,
    temperature: float = 0.0,
) -> dict | list:
    """
    Ask the LLM to produce a structured action descriptor for a CanvasXpress chart.

    Returns either a single action dict { type, payload } or a list of them.
    Raises ValueError if the LLM response cannot be parsed as an action.
    """
    # ── Build context from gog_state ─────────────────────────────────────────
    state_parts: list[str] = []

    raw_config = (gog_state.get("raw") or {}).get("config") or {}
    if raw_config:
        state_parts.append("CURRENT CONFIG:\n" + json.dumps(raw_config, indent=2))

    for key in ("filters", "grouping", "transforms", "clustering", "sort"):
        val = gog_state.get(key)
        if val:
            state_parts.append(f"CURRENT {key.upper()}:\n" + json.dumps(val))

    pivot = gog_state.get("pivot") or {}
    if pivot.get("active"):
        state_parts.append("CURRENT PIVOT:\n" + json.dumps(pivot))

    facets = gog_state.get("facets") or {}
    if facets.get("samples") or facets.get("variables"):
        state_parts.append("CURRENT FACETS:\n" + json.dumps(facets))

    if headers:
        if column_types:
            col_desc = ", ".join(
                col + " (" + column_types.get(col, "unknown") + ")" for col in headers
            )
            state_parts.append("DATASET COLUMNS (with types): " + col_desc)
        else:
            state_parts.append("DATASET COLUMNS: " + ", ".join(headers))

    state_context = "\n\n".join(state_parts)

    user_prompt = (
        (state_context + "\n\n" if state_context else "")
        + "USER INSTRUCTION: \"" + instruction + "\"\n\n"
        "Return the action or actions needed to carry out this instruction."
    )

    if DEBUG:
        bar = "─" * 64
        print(f"\n{bar}\n  ACTION REQUEST\n{bar}", file=sys.stderr)
        print(f"  Instruction : {instruction}", file=sys.stderr)
        if raw_config:
            print(f"  Config keys : {list(raw_config.keys())}", file=sys.stderr)
        print(f"  Provider : {PROVIDER}", file=sys.stderr)
        print(f"  Model    : {MODEL}", file=sys.stderr)

    raw_text, _usage = _guarded_llm_complete(
        system=_ACTION_SYSTEM,
        user=user_prompt,
        temperature=temperature,
        max_tokens=800,
    )
    raw = raw_text.strip()

    if DEBUG:
        print(f"\n{bar}\n  ACTION RAW RESPONSE\n{bar}", file=sys.stderr)
        print(f"  {raw[:400]}", file=sys.stderr)

    # Strip markdown fences if present
    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.rsplit("```", 1)[0].strip()

    if not raw:
        raise ValueError("LLM returned empty response for action request")

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM returned non-JSON for action request: {e}") from e

    # Validate: must be a dict with "type" or a list of such dicts
    def _is_action(obj) -> bool:
        return isinstance(obj, dict) and "type" in obj and obj["type"] in _ACTION_TYPE_NAMES

    if isinstance(parsed, list):
        bad = [a for a in parsed if not _is_action(a)]
        if bad:
            raise ValueError(f"LLM returned invalid action entries: {bad}")
        return parsed

    if _is_action(parsed):
        return parsed

    # LLM may have wrapped the action in an outer key
    for k in ("action", "actions"):
        if k in parsed:
            inner = parsed[k]
            if isinstance(inner, list) and all(_is_action(a) for a in inner):
                return inner
            if _is_action(inner):
                return inner

    raise ValueError(f"LLM response is not a valid action: {raw[:200]}")


def action_canvasxpress_config(
    instruction: str,
    gog_state: dict | None = None,
    gog_history: list | None = None,
    headers: list[str] | None = None,
    column_types: dict[str, str] | None = None,
    temperature: float = 0.0,
) -> dict:
    """
    Args:
        instruction:  Plain English description of the chart change to apply.
        gog_state:    Current EGoG state snapshot (raw.config, filters, sorts, etc.).
        gog_history:  Last N action type+timestamp pairs from the client action log.
        headers:      Optional column names for validation context.
        column_types: Optional map of column name → type.
        temperature:  LLM creativity 0.0–1.0 (default 0.0).

    Returns:
        Dict with keys:
          action   (dict)        — single action descriptor { type, payload }
                                   OR absent when actions is present
          actions  (list)        — list of action descriptors (when multiple needed)
          valid    (bool)        — True when at least one valid action was returned
          warnings (list)        — any validation or parse warnings
    """
    if not instruction:
        return {
            "valid": False,
            "warnings": ["'instruction' is required"],
        }

    gog_state = gog_state or {}

    VALID_TYPES = {"string", "numeric", "factor", "date"}
    if column_types:
        bad = {k: v for k, v in column_types.items() if v not in VALID_TYPES}
        if bad:
            log.warning("Unknown column types ignored: %s", bad)
            column_types = {k: v for k, v in column_types.items() if v in VALID_TYPES}

    log.info("Action request — instruction: %s", instruction)

    try:
        result = action_config(gog_state, instruction, headers, column_types, temperature)
    except ValueError as exc:
        log.warning("action_config failed: %s", exc)
        return {
            "valid": False,
            "warnings": [str(exc)],
        }
    except Exception as exc:
        log.exception("Unexpected error in action_config")
        return {
            "valid": False,
            "warnings": ["Unexpected error: " + str(exc)],
        }

    if isinstance(result, list):
        return {"actions": result, "valid": True, "warnings": []}
    return {"action": result, "valid": True, "warnings": []}


# ---------------------------------------------------------------------------
# Header validation
# ---------------------------------------------------------------------------

# All config keys that reference column names from the dataset
COLUMN_REF_KEYS = [
    "xAxis", "xAxis2", "yAxis", "zAxis",
    "groupingFactors", "segregateSamplesBy", "segregateVariablesBy",
    "smpOverlays", "varOverlays", "sankeyAxes",
    "colorBy", "shapeBy", "sizeBy", "ellipseBy", "stackBy", "pivotBy",
    "ridgeBy", "splitSamplesBy", "splitVariablesBy",
    "hierarchy",
]


def extract_headers_from_data(data: list[list]) -> list[str]:
    """
    Extract column headers from a flat CSV-style array of arrays.
    The first row must contain the column names.

    Example input:
        [["Gene", "Sample1", "Sample2", "Treatment"],
         ["BRCA1", 1.2, 3.4, "Control"],
         ["TP53",  2.1, 0.9, "Treated"]]

    Returns: ["Gene", "Sample1", "Sample2", "Treatment"]
    """
    if not data or not isinstance(data[0], list):
        raise ValueError(
            "data must be an array of arrays where the first row contains column headers. "
            "Example: [[col1,col2,col3],[val1,val2,val3]]"
        )
    return [str(h).strip() for h in data[0]]


def validate_config_headers(config: dict, headers: list[str]) -> dict:
    """
    Check that every column name referenced in the config actually exists
    in the provided headers list.

    Returns a dict with:
        valid (bool)       - True if all referenced columns are found
        warnings (list)    - list of warning strings for missing columns
        invalid_refs (dict)- map of config key -> [missing column names]
    """
    header_set = {h.strip() for h in headers}
    warnings = []
    invalid_refs = {}

    for key in COLUMN_REF_KEYS:
        if key not in config:
            continue

        value = config[key]

        # Normalise to a list of strings
        if isinstance(value, str):
            candidates = [value]
        elif isinstance(value, list):
            candidates = [v for v in value if isinstance(v, str)]
        else:
            continue

        missing = [c for c in candidates if c not in header_set]
        if missing:
            invalid_refs[key] = missing
            warnings.append(
                f"'{key}' references column(s) not found in headers: {missing}"
            )

    # Value-level validation via cx_knowledge schema
    value_check = cx_knowledge.validate_param_values(config)
    for w in value_check["warnings"]:
        if w not in warnings:
            warnings.append(w)

    return {
        "valid":          len(warnings) == 0,
        "warnings":       warnings,
        "invalid_refs":   invalid_refs,
        "invalid_values": value_check["invalid_values"],
    }


# ---------------------------------------------------------------------------
# FastMCP server
# ---------------------------------------------------------------------------
mcp = FastMCP(
    name="canvasxpress-mcp",
    instructions=(
        "Generate accurate CanvasXpress visualization configs from plain English. "
        "Uses sqlite-vec semantic vector search over few-shot examples plus the full "
        "canvasxpress-LLM knowledge base (RULES, SCHEMA, DECISION-TREE, MINIMAL-PARAMETERS) "
        "for highly accurate, validated output. Scales to 3000+ examples."
    ),
    auth=OAUTH_PROVIDER,  # Google OAuth when configured (Gemini/ChatGPT); else None
)

# ---------------------------------------------------------------------------
# --- MCP Apps support ---
# Spec: https://raw.githubusercontent.com/modelcontextprotocol/ext-apps/main/specification/2026-01-26/apps.mdx
# Spec §UI Resource Format: mimeType MUST be "text/html;profile=mcp-app"
# Spec §Resource Discovery: tools reference UI resources via _meta.ui.resourceUri
# ---------------------------------------------------------------------------

_CX_APP_HTML = cx_engine.inject_engine(
    (Path(__file__).parent / "ui" / "cx_chart_view.html").read_text(encoding="utf-8"))

_CX_APP_RESOURCE_URI = "ui://canvasxpress/chart"
_CX_APP_MIME_TYPE = "text/html;profile=mcp-app"

# Per MCP Apps spec §Resource Discovery (2026-01-26):
# Tools reference UI resources via _meta.ui.resourceUri.
# In FastMCP 3.x, the `meta` kwarg on @mcp.tool() maps to the MCP protocol
# _meta field via Tool.get_meta() / Tool.to_mcp_tool().
_META_FOR_CHART = {
    "ui": {
        "resourceUri": _CX_APP_RESOURCE_URI,
    },
    # Earlier MCP Apps hosts read the flat key; send both so either kind shows the view.
    "ui/resourceUri": _CX_APP_RESOURCE_URI,
}

# Per MCP Apps spec (2026-01-26) lines 243-250 and example lines 303-314:
# _meta.ui.csp.resourceDomains declares origins for static resources
# (scripts, images, styles, fonts). The spec shows this _meta on the
# resources/read response content; we ALSO declare it on the resource
# registration so it surfaces in resources/list, since hosts vary in which
# they read from. (Belt-and-suspenders to maximize host compatibility.)
_CX_APP_RESOURCE_META = {
    "ui": {
        "csp": {
            "resourceDomains": ["https://www.canvasxpress.org"],
            # Map charts fetch their topology from https://www.canvasxpress.org/data/maps/<id>.json
            # with fetch/XHR; the host applies connect-src 'none' unless the origin is declared here.
            "connectDomains": ["https://www.canvasxpress.org"],
        },
    },
}

from fastmcp.resources import ResourceContent, ResourceResult  # noqa: E402


@mcp.resource(
    _CX_APP_RESOURCE_URI,
    # Per MCP Apps spec §UI Resource Format: mimeType MUST be "text/html;profile=mcp-app"
    mime_type=_CX_APP_MIME_TYPE,
    name="CanvasXpress Chart View",
    # CSP on the registered Resource (surfaces via resources/list).
    meta=_CX_APP_RESOURCE_META,
)
def cx_chart_resource() -> ResourceResult:
    """HTML MCP App iframe for rendering CanvasXpress chart configs inline.

    Returns a ResourceResult so the CSP _meta is also attached to the
    resources/read response content per spec lines 243-250 / 303-314.
    """
    return ResourceResult(
        contents=[
            ResourceContent(
                _CX_APP_HTML,
                mime_type=_CX_APP_MIME_TYPE,
                meta=_CX_APP_RESOURCE_META,
            ),
        ],
        meta=_CX_APP_RESOURCE_META,
    )


# --- MCP App: live dashboard view ------------------------------------------
# A second UI resource that renders a whole canvasxpress-dashboards spec (a grid
# of linked panels) inline in the conversation, the same way the chart view
# renders one chart. Both the engine and the dashboards UMD are served from
# https://www.canvasxpress.org, so the chart view's CSP meta (_CX_APP_RESOURCE_META,
# resourceDomains = canvasxpress.org) covers this view too and is reused as-is.
_CX_DASH_APP_HTML = cx_engine.inject_engine(
    (Path(__file__).parent / "ui" / "cx_dashboard_view.html").read_text(encoding="utf-8"))


def _view_build_stamp(html: str) -> str:
    """Git short sha (when available) plus a hash of the view HTML: shown inside the view so a
    user can see which code a client is really running."""
    import hashlib
    import subprocess
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, timeout=5).decode().strip()
    except Exception:
        sha = "nogit"
    return "%s/%s" % (sha, hashlib.md5(html.encode("utf-8")).hexdigest()[:6])


_CX_DASH_APP_HTML = _CX_DASH_APP_HTML.replace("__CX_VIEW_BUILD__", _view_build_stamp(_CX_DASH_APP_HTML))

_CX_DASH_RESOURCE_URI = "ui://canvasxpress/dashboard"

# Tools that return a dashboard spec reference this view via _meta.ui.resourceUri.
_META_FOR_DASHBOARD = {
    "ui": {
        "resourceUri": _CX_DASH_RESOURCE_URI,
    },
    "ui/resourceUri": _CX_DASH_RESOURCE_URI,
}


@mcp.resource(
    _CX_DASH_RESOURCE_URI,
    mime_type=_CX_APP_MIME_TYPE,
    name="CanvasXpress Dashboard View",
    meta=_CX_APP_RESOURCE_META,
)
def cx_dashboard_resource() -> ResourceResult:
    """HTML MCP App iframe for rendering a canvasxpress-dashboards spec inline.

    Returns a ResourceResult so the CSP _meta is also attached to the
    resources/read response content per spec lines 243-250 / 303-314.
    """
    return ResourceResult(
        contents=[
            ResourceContent(
                _CX_DASH_APP_HTML,
                mime_type=_CX_APP_MIME_TYPE,
                meta=_CX_APP_RESOURCE_META,
            ),
        ],
        meta=_CX_APP_RESOURCE_META,
    )


# ---------------------------------------------------------------------------
# Agent-native: spec schemas, validation/lint, headless render, audit resource
# (best-in-class roadmap #09). Additive — no existing tool is changed.
# ---------------------------------------------------------------------------

_SCHEMA_DIR = Path(__file__).parent.parent / "data" / "schema"


def _read_schema(name: str) -> str:
    """Return the text of a published JSON Schema, or '{}' if absent."""
    safe = name.replace("..", "").lstrip("/")
    path = _SCHEMA_DIR / safe
    if path.exists():
        return path.read_text(encoding="utf-8")
    return "{}"


@mcp.resource("schema://cxfigure")
def cxfigure_schema_resource() -> str:
    """The CanvasXpress portable figure JSON Schema ({data, config}) — agents can fetch it to
    emit and self-validate valid specs."""
    return _read_schema("cxfigure-1.0.schema.json")


@mcp.resource("schema://cxplot")
def cxplot_schema_resource() -> str:
    """The CanvasXpress materialized grammar (cxplot) JSON Schema."""
    return _read_schema("cxplot-1.0.schema.json")


@mcp.resource("audit://calls/{limit}")
def audit_calls_resource(limit: str = "50") -> str:
    """Recent tool-call audit records (metadata only: id, tool, status, timestamp, rating).
    Read-only; lets an agent explain what was generated and when. Request/response bodies are
    intentionally not exposed here."""
    try:
        n = max(1, min(int(limit or "50"), 500))
    except (TypeError, ValueError):
        n = 50
    try:
        con = sqlite3.connect(str(CALL_LOG_DB))
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT id, tool, status, ts, rating FROM tool_calls ORDER BY ts DESC LIMIT ?",
            (n,),
        ).fetchall()
        con.close()
        return json.dumps([dict(r) for r in rows], indent=2)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"error": str(exc)})


@mcp.tool(
    annotations={"title": "Validate Chart Config", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description="Lint a CanvasXpress figure against the published JSON Schema and the parameter "
                "vocabulary. Returns schema_errors (hard, structural) and param_warnings (soft, "
                "value-level) so a spec can be fixed before rendering."
)
def validate_canvasxpress_config(
    data: Annotated[dict, Field(description="The CanvasXpress data object to validate, e.g. {\"y\": {\"vars\": [...], \"smps\": [...], \"data\": [[...]]}}.")],
    config: Annotated[dict, Field(description="The CanvasXpress config object to lint, e.g. {\"graphType\": \"Heatmap\", \"colorScheme\": \"RdBu\"}.")],
) -> dict:
    return cx_validate.lint_figure({"data": data, "config": config})


@mcp.tool(
    annotations={"title": "Render Chart to PNG", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description="Render a CanvasXpress figure server-side to a PNG (base64) using the real "
                "engine in headless Chromium, so an agent can see the chart it generated without "
                "a browser. Requires Playwright on the server."
)
def render_canvasxpress_config(
    data: Annotated[dict, Field(description="The CanvasXpress data object to render.")],
    config: Annotated[dict, Field(description="The CanvasXpress config object describing the chart to render.")],
    width: Annotated[int, Field(description="Output PNG width in pixels (default 800).")] = 800,
    height: Annotated[int, Field(description="Output PNG height in pixels (default 600).")] = 600,
) -> dict:
    try:
        b64 = cx_render.render_png_b64(data, config, width=width, height=height)
        return {"success": True, "mimeType": "image/png", "base64": b64}
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "error": str(exc)}


@mcp.tool(
    annotations={"title": "Convert Plotly to CanvasXpress", "readOnlyHint": True,
                 "destructiveHint": False, "openWorldHint": False},
    description="Convert a Plotly figure (the {data, layout} JSON) into a CanvasXpress figure so "
                "an existing chart can move off Plotly with no rewrite. Covers scatter (Scatter2D/"
                "Line), bar (Bar/Stacked), box (Boxplot), heatmap, histogram and pie; maps title, "
                "axis titles and barmode. Returns {graphType, data, config, unsupported} — any key "
                "not translated is listed in `unsupported`, never silently dropped."
)
def convert_plotly_to_canvasxpress(
    figure_json: Annotated[dict, Field(description="A Plotly figure as its {\"data\": [...], \"layout\": {...}} JSON object.")],
) -> dict:
    return cx_migrate.plotly_to_canvasxpress(figure_json)


@mcp.tool(
    annotations={"title": "Convert Highcharts to CanvasXpress", "readOnlyHint": True,
                 "destructiveHint": False, "openWorldHint": False},
    description="Convert a Highcharts `options` object into a CanvasXpress figure so an existing "
                "chart can move off Highcharts with no rewrite. Maps chart.type "
                "(line/column/bar/scatter/pie/boxplot/heatmap/area) to the matching CanvasXpress "
                "graphType, plus series, xAxis/yAxis titles and categories, and title. Returns "
                "{graphType, data, config, unsupported} — any key not translated is listed in "
                "`unsupported`, never silently dropped."
)
def convert_highcharts_to_canvasxpress(
    options: Annotated[dict, Field(description="A Highcharts `options` object (chart, series, xAxis/yAxis, title, etc.).")],
) -> dict:
    return cx_migrate.highcharts_to_canvasxpress(options)


@mcp.tool(
    annotations={"title": "Convert seaborn to CanvasXpress", "readOnlyHint": True,
                 "destructiveHint": False, "openWorldHint": False},
    description="Convert a seaborn-style plot into a true CanvasXpress figure — the engine computes "
                "the box/violin and draws the dendrograms, with sample and variable annotations "
                "kept intact. `kind` is one of boxplot, violinplot, heatmap, clustermap, "
                "scatterplot; `data` is the DataFrame as {\"columns\": [...], \"records\": [[...]]} "
                "(a wide numeric table for heatmap/clustermap); `options` carries the seaborn "
                "mapping kwargs (x, y, hue, order, ...). No code is executed. Returns {graphType, "
                "data, config, unsupported} — any kwarg not translated is listed in `unsupported`."
)
def convert_seaborn_to_canvasxpress(
    kind: Annotated[str, Field(description="One of: boxplot, violinplot, heatmap, clustermap, scatterplot.")],
    data: Annotated[dict, Field(description="The DataFrame as {\"columns\": [...], \"records\": [[...], ...]} or a dict of column->list.")],
    options: Annotated[Optional[dict], Field(description="seaborn mapping kwargs, e.g. {\"x\": \"day\", \"y\": \"bill\", \"hue\": \"smoker\"}.")] = None,
) -> dict:
    return cx_seaborn.seaborn_to_canvasxpress(kind, data, **(options or {}))


@mcp.tool(
    annotations={"title": "Convert scanpy to CanvasXpress", "readOnlyHint": True,
                 "destructiveHint": False, "openWorldHint": False},
    description="Convert a scanpy single-cell plot into a true CanvasXpress figure, keeping obs "
                "(cell) and var (gene) annotations intact. `kind` is one of umap, dotplot, violin, "
                "heatmap, rank_genes_groups. Raw AnnData must not be sent; `payload` carries the "
                "already-derived arrays — umap: {coords:[[x,y],...], color:[...], color_name}; "
                "dotplot: {genes, groups, mean, fraction}; violin: {genes, values, groupby, "
                "group_values}; heatmap: {genes, cells, values, groupby, group_values}; "
                "rank_genes_groups: {groups:{group:[[gene,score],...]}}. UMAP points pass through "
                "uncapped. Returns {graphType, data, config, unsupported}."
)
def convert_scanpy_to_canvasxpress(
    kind: Annotated[str, Field(description="One of: umap, dotplot, violin, heatmap, rank_genes_groups.")],
    payload: Annotated[dict, Field(description="The already-derived arrays for that plot (see the description).")],
) -> dict:
    return cx_scanpy.scanpy_to_canvasxpress(kind, payload)


@mcp.custom_route("/schema/{name}", methods=["GET"])
async def rest_schema(request: Request) -> Response:
    """Serve a published JSON Schema by filename (e.g. cxfigure-1.0.schema.json)."""
    name = request.path_params.get("name", "")
    text = _read_schema(name)
    if text == "{}":
        return JSONResponse({"error": "schema not found"}, status_code=404)
    return Response(text, media_type="application/schema+json")


@mcp.custom_route("/health", methods=["GET"])
async def rest_health(request: Request) -> Response:
    """Liveness/readiness for load balancers. Makes no LLM call and no network fetch."""
    body = {
        "status": "ok",
        "retrieval": "vector" if _use_vector_index else "fallback",
        "examples": len(EXAMPLES),
    }
    if _retrieval_reason:
        body["retrieval_reason"] = _retrieval_reason
    return JSONResponse(body)


@mcp.custom_route("/cache-stats", methods=["GET"])
async def rest_cache_stats(request: Request) -> Response:
    """Prompt-cache accounting since process start (admin visibility).

    The stable system prompt is ~4.5k tokens and rides every generate/modify
    call, so `hit_rate` is the clearest signal of whether prompt caching is
    actually working. A hit_rate stuck near 0 means the cached prefix is being
    invalidated and every call is paying full input price.
    """
    stats = cache_stats()
    stats["provider"] = PROVIDER
    stats["model"] = MODEL
    return JSONResponse(stats)


# ---------------------------------------------------------------------------------------------
# Upload: the data for a dashboard should never pass through the model. A model whose sandbox has a
# shell sends the file here (curl) and passes the returned file_id to suggest_canvasxpress_dashboard.
# The route sits under /mcp, which is the path a reverse proxy already forwards to this app.
# ---------------------------------------------------------------------------------------------
_UPLOAD_TTL = 1800
_UPLOAD_MAX = 50 * 1024 * 1024
_UPLOADS: dict = {}                         # file_id -> (expires_at, name, text)
_PUBLIC_URL = os.environ.get("CX_PUBLIC_URL", "https://canvasxpress.org").rstrip("/")
_UPLOAD_PAGE_URL = _PUBLIC_URL + "/mcp/upload"
_FILE_URL_BASE = _PUBLIC_URL + "/mcp/file/"  # a held upload is also reachable here, as a plain URL
_FETCH_TIMEOUT = 30


def _hold_upload(name: str, text: str) -> str:
    import secrets
    import time as _time
    now = _time.time()
    for key in [k for k, v in _UPLOADS.items() if v[0] < now]:
        del _UPLOADS[key]
    file_id = secrets.token_urlsafe(12)
    _UPLOADS[file_id] = (now + _UPLOAD_TTL, name, text)
    return file_id


def _take_upload(file_id: str):
    import time as _time
    held = _UPLOADS.get(file_id or "")
    if not held or held[0] < _time.time():
        return None
    return held[1], held[2]


def _cell(value: str):
    """A CSV cell as the tool would receive it from a careful model: numbers as numbers, blank/NA as None."""
    text = value.strip()
    if text == "" or text.upper() in ("NA", "N/A", "NAN", "NULL"):
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        number = float(text)
    except ValueError:
        return text
    return number


def _table_from_text(text: str) -> list:
    """A CSV / TSV file's text as the headers+rows list of lists (the delimiter is sniffed from the header)."""
    import csv as _csv
    import io
    text = text.lstrip("\ufeff")
    head = text.split("\n", 1)[0]
    delimiter = "\t" if head.count("\t") > head.count(",") else ("," if "," in head else ";")
    rows = [r for r in _csv.reader(io.StringIO(text), delimiter=delimiter) if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise ValueError("the file needs a header row and at least one data row")
    return [[h.strip() for h in rows[0]]] + [[_cell(c) for c in r] for r in rows[1:]]


def _share_url(url: str) -> str:
    """A share/page link as the direct-download link the host serves the bytes from (GitHub blob, Dropbox,
    Google Drive file, Google Sheets); any other URL is returned as it is."""
    url = url.strip()
    m = re.match(r"https?://github\.com/([^/]+/[^/]+)/blob/(.+)$", url)
    if m:
        return "https://raw.githubusercontent.com/%s/%s" % (m.group(1), m.group(2))
    m = re.match(r"https?://(?:www\.)?dropbox\.com/(.+)$", url)
    if m:
        return re.sub(r"([?&])dl=0", r"\1dl=1", "https://www.dropbox.com/" + m.group(1)) \
            if "dl=" in url else url + ("&" if "?" in url else "?") + "dl=1"
    m = re.match(r"https?://drive\.google\.com/file/d/([^/?#]+)", url)
    if m:
        return "https://drive.google.com/uc?export=download&id=" + m.group(1)
    m = re.match(r"https?://docs\.google\.com/spreadsheets/d/([^/?#]+)", url)
    if m:
        gid = re.search(r"[#?&]gid=(\d+)", url)
        return "https://docs.google.com/spreadsheets/d/%s/export?format=csv%s" % (
            m.group(1), "&gid=" + gid.group(1) if gid else "")
    return url


def _public_host(host: str) -> bool:
    """False for a host that resolves to a loopback, private, link-local or reserved address."""
    import ipaddress
    import socket
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if not address.is_global:
            return False
    return bool(infos)


def _open_url(url: str) -> tuple:
    """GET a URL: (filename from Content-Disposition or None, bytes). Separate so tests can stand in for it."""
    import urllib.request
    request = urllib.request.Request(url, headers={"User-Agent": "canvasxpress-mcp/1.0", "Accept": "text/csv, text/plain, */*"})
    with urllib.request.urlopen(request, timeout=_FETCH_TIMEOUT) as response:
        disposition = response.headers.get("content-disposition", "")
        m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', disposition)
        return (m.group(1).strip() if m else None), response.read(_UPLOAD_MAX + 1)


def _fetch_table_url(url: str) -> tuple:
    """The (name, text) of the CSV/TSV at a URL. One of this server's own file URLs is read from the held
    uploads; any other http(s) URL on a public host is fetched. Raises ValueError with the reason."""
    url = (url or "").strip()
    if url.startswith(_FILE_URL_BASE) or re.match(r"https?://[^/]+/mcp/file/", url):
        held = _take_upload(url.rsplit("/", 1)[-1].split("?")[0])
        if held is None:
            raise ValueError("That file link has expired (files dropped at %s are kept for %d minutes): drop the "
                             "file there again and use the new link." % (_UPLOAD_PAGE_URL, _UPLOAD_TTL // 60))
        return held
    url = _share_url(url)
    from urllib.parse import urlparse
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("url must be an http(s) link to a CSV/TSV file")
    if not _public_host(parsed.hostname):
        raise ValueError("url must point at a public host")
    try:
        name, raw = _open_url(url)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("could not fetch %s: %s" % (url, exc))
    if len(raw) > _UPLOAD_MAX:
        raise ValueError("file larger than %d MB" % (_UPLOAD_MAX // (1024 * 1024)))
    name = name or (parsed.path.rsplit("/", 1)[-1] or parsed.hostname)
    return name, raw.decode("utf-8-sig", errors="replace")


# Binary fetch for figure reconstruction (cx_figure). Unlike _fetch_table_url this keeps raw
# bytes (images, PDFs, XLSX, zip) and re-runs _public_host() on EVERY redirect hop, because DOI
# resolvers / figshare / Zenodo / Dryad all redirect and a first-hop-only check would let a
# redirect land on a private address (SSRF). _fetch_table_url and _open_url are left unchanged.
class _GuardedRedirect:
    """urllib redirect handler that refuses any hop whose host is not globally routable."""

    # Subclass lazily so the module imports without urllib pulled in at top level.
    @staticmethod
    def make():
        import urllib.request
        from urllib.parse import urlparse

        class _Handler(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                host = urlparse(newurl).hostname
                if not host or not _public_host(host):
                    raise ValueError("refusing redirect to non-public host: %s" % (host or newurl))
                return super().redirect_request(req, fp, code, msg, headers, newurl)

        return _Handler()


# Content types cx_figure may request; the caller passes the subset it expects.
_FIGURE_ACCEPT = (
    "text/html", "application/pdf",
    "image/png", "image/jpeg", "image/webp", "image/svg+xml",
    "text/csv", "text/tab-separated-values",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/json", "application/zip",
)


def _fetch_binary_url(url, accept, max_bytes=_UPLOAD_MAX):
    """Fetch a URL as raw bytes with an SSRF guard on every redirect hop and a content-type allowlist.

    Args:
        url: the http(s) URL to fetch.
        accept: an iterable of allowed media types (a subset of _FIGURE_ACCEPT); the response's
            Content-Type base must be one of them.
        max_bytes: hard read cap (default _UPLOAD_MAX); raises ValueError past it.

    Returns: (final_url, content_type, raw_bytes). Raises ValueError on scheme/host/type/size failure.
    """
    import urllib.request
    from urllib.parse import urlparse

    url = (url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("url must be an http(s) link")
    if not _public_host(parsed.hostname):
        raise ValueError("url must point at a public host")
    allow = tuple(accept)
    header_accept = ", ".join(allow) + ", */*;q=0.1"
    request = urllib.request.Request(url, headers={
        "User-Agent": "canvasxpress-mcp/1.0", "Accept": header_accept})
    opener = urllib.request.build_opener(_GuardedRedirect.make())
    with opener.open(request, timeout=_FETCH_TIMEOUT) as response:
        content_type = (response.headers.get("content-type", "") or "").split(";")[0].strip().lower()
        if content_type and content_type not in allow:
            raise ValueError("unexpected content-type %s (allowed: %s)" % (content_type, ", ".join(allow)))
        raw = response.read(max_bytes + 1)
        final_url = response.geturl()
    if len(raw) > max_bytes:
        raise ValueError("file larger than %d bytes" % max_bytes)
    return final_url, content_type, raw


_UPLOAD_PAGE_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CanvasXpress: send a file to your chat</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1f2937;--muted:#6b7280;--line:#d1d5db;--accent:#2563eb;--ok:#15803d}
@media (prefers-color-scheme:dark){:root{--bg:#0f172a;--card:#1e293b;--ink:#e5e7eb;--muted:#94a3b8;--line:#334155;--accent:#60a5fa;--ok:#4ade80}}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:640px;margin:48px auto;padding:0 16px}
h1{font-size:24px;margin:0 0 4px}p{margin:0 0 16px;color:var(--muted)}
#drop{background:var(--card);border:2px dashed var(--line);border-radius:12px;padding:40px 20px;text-align:center;cursor:pointer}
#drop.over{border-color:var(--accent)}#drop b{color:var(--accent)}
#out{display:none;margin-top:20px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
#out.on{display:block}.ok{color:var(--ok);font-weight:600}.err{color:#dc2626;font-weight:600}
code{display:block;margin:8px 0;padding:10px;background:var(--bg);border-radius:8px;word-break:break-all;font-size:14px}
button{font:inherit;padding:8px 14px;border:0;border-radius:8px;background:var(--accent);color:#fff;cursor:pointer}
small{color:var(--muted)}
</style></head><body><main>
<h1>Send a data file to your chat</h1>
<p>Drop a CSV or TSV file here. You get a link that lasts 30 minutes: paste it into your chat and the dashboard is built from the complete file in seconds, instead of the assistant typing every row.</p>
<div id="drop"><b>Choose a file</b> or drag it here<input id="file" type="file" accept=".csv,.tsv,.txt,text/csv,text/tab-separated-values,text/plain" style="display:none"></div>
<div id="out"></div>
<script>
var drop=document.getElementById('drop'),input=document.getElementById('file'),out=document.getElementById('out');
drop.onclick=function(){input.click()};input.onchange=function(){if(input.files[0])send(input.files[0])};
['dragenter','dragover'].forEach(function(t){drop.addEventListener(t,function(e){e.preventDefault();drop.classList.add('over')})});
['dragleave','drop'].forEach(function(t){drop.addEventListener(t,function(e){e.preventDefault();drop.classList.remove('over')})});
drop.addEventListener('drop',function(e){if(e.dataTransfer.files[0])send(e.dataTransfer.files[0])});
function send(file){out.className='on';out.innerHTML='Sending '+file.name+' …';
  var x=new XMLHttpRequest();x.open('POST','upload?name='+encodeURIComponent(file.name));
  x.onload=function(){var r;try{r=JSON.parse(x.responseText)}catch(e){r={error:x.responseText}}
    if(x.status!==200||r.error){out.innerHTML='<div class="err">'+(r.error||'upload failed')+'</div>';return}
    var msg='Create a dashboard from '+r.url;
    out.innerHTML='<div class="ok">'+file.name+': '+r.rows+' rows, '+r.columns+' columns.</div>'+
      '<div>Paste this into your chat:</div><code id="msg"></code><button id="copy">Copy</button> <small>The link works for 30 minutes.</small>';
    document.getElementById('msg').textContent=msg;
    document.getElementById('copy').onclick=function(){navigator.clipboard.writeText(msg).then(function(){document.getElementById('copy').textContent='Copied'})}};
  x.onerror=function(){out.innerHTML='<div class="err">upload failed</div>'};x.send(file)}
</script></main></body></html>"""


@mcp.custom_route("/mcp/upload", methods=["GET", "POST", "OPTIONS"])
async def rest_upload(request: Request) -> Response:
    """Hold a CSV/TSV file for suggest_canvasxpress_dashboard(file_id=... or url=...). GET is the drop page a
    person uses from any chat client; POST takes a raw body or multipart."""
    cors = {} if STRICT_REST else {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*"}
    if request.method == "OPTIONS":
        return Response(status_code=204, headers=cors)
    if request.method == "GET":
        return HTMLResponse(_UPLOAD_PAGE_HTML)
    name = request.query_params.get("name") or request.headers.get("x-file-name") or "upload.csv"
    content_type = request.headers.get("content-type", "")
    try:
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            part = next((v for v in form.values() if hasattr(v, "read")), None)
            if part is None:
                return JSONResponse({"error": "multipart body has no file part"}, status_code=400, headers=cors)
            name = getattr(part, "filename", None) or name
            raw = await part.read()
        else:
            raw = await request.body()
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": "could not read the body: %s" % exc}, status_code=400, headers=cors)
    if len(raw) > _UPLOAD_MAX:
        return JSONResponse({"error": "file larger than %d MB" % (_UPLOAD_MAX // (1024 * 1024))}, status_code=413, headers=cors)
    text = raw.decode("utf-8-sig", errors="replace")
    try:
        table = _table_from_text(text)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400, headers=cors)
    file_id = _hold_upload(name, text)
    return JSONResponse({"file_id": file_id, "url": _FILE_URL_BASE + file_id, "name": name,
                         "rows": len(table) - 1, "columns": len(table[0]), "expires_in_seconds": _UPLOAD_TTL,
                         "next": "call suggest_canvasxpress_dashboard with file_id=%s" % file_id}, headers=cors)


_UPLOAD_PARTS: dict = {}                    # upload_id -> (expires_at, name, parts, {part: text})


@mcp.tool(
    annotations={"title": "Upload Data File", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
    description=(
        "Used by the dashboard view, not by you: it sends a file the user dropped onto the panel, in pieces, "
        "through the host. Returns {url} once the last piece has arrived; the view then calls "
        "suggest_canvasxpress_dashboard with that url."
    ),
)
def upload_canvasxpress_file(
    name: Annotated[str, Field(description="The file's name, used for the dashboard title (e.g. \"orders.csv\").")],
    text: Annotated[str, Field(description="This piece of the file's raw text content.")],
    part: Annotated[int, Field(description="Index of this piece, starting from 0.")] = 0,
    parts: Annotated[int, Field(description="Total number of pieces the file is split into.")] = 1,
    upload_id: Annotated[str | None, Field(description="The id returned by the first piece; omit on the first piece.")] = None,
) -> dict:
    """
    Args:
        name: The file's name (for the dashboard title).
        text: This piece of the file's text.
        part: Index of this piece, from 0.
        parts: Total number of pieces.
        upload_id: The id returned by the first piece (omit on the first).

    Returns:
        {"upload_id", "received", "parts"} while pieces are missing, then {"file_id", "url", "name", "rows",
        "columns"}; or {"error": "..."}.
    """
    import secrets
    import time as _time
    now = _time.time()
    for key in [k for k, v in _UPLOAD_PARTS.items() if v[0] < now]:
        del _UPLOAD_PARTS[key]
    if parts < 1 or part < 0 or part >= parts:
        return {"error": "part must be between 0 and parts-1"}
    if upload_id is None:
        upload_id = secrets.token_urlsafe(12)
        _UPLOAD_PARTS[upload_id] = (now + _UPLOAD_TTL, name, parts, {})
    held = _UPLOAD_PARTS.get(upload_id)
    if held is None:
        return {"error": "unknown or expired upload_id: start again from part 0 without upload_id"}
    held[3][part] = text
    if len(held[3]) < held[2]:
        return {"upload_id": upload_id, "received": len(held[3]), "parts": held[2]}
    whole = "".join(held[3][i] for i in range(held[2]))
    del _UPLOAD_PARTS[upload_id]
    if len(whole.encode("utf-8")) > _UPLOAD_MAX:
        return {"error": "file larger than %d MB" % (_UPLOAD_MAX // (1024 * 1024))}
    try:
        table = _table_from_text(whole)
    except ValueError as exc:
        return {"error": str(exc)}
    file_id = _hold_upload(held[1] or name, whole)
    return {"file_id": file_id, "url": _FILE_URL_BASE + file_id, "name": held[1] or name,
            "rows": len(table) - 1, "columns": len(table[0])}


# ---------------------------------------------------------------------------
# App-only tools: internal tools the model should never pick itself.
#
# Per the MCP Apps spec, a tool with _meta.ui.visibility == ["app"] is hidden
# from the model but remains callable by the app's iframe through the host
# bridge. FastMCP's own `app={"visibility": ["app"]}` kwarg would ALSO reject
# plain tools/call for the tool (it only resolves app-only tools through its
# `app___tool` namespacing, which MCP Apps hosts do not use) and that would
# break the dashboard view's upload flow — so the visibility _meta is injected
# into the tools/list response only, leaving the call path untouched.
# ---------------------------------------------------------------------------

from fastmcp.server.middleware import Middleware as _FMMiddleware  # noqa: E402

_APP_ONLY_TOOLS = {"upload_canvasxpress_file"}


class _AppOnlyVisibility(_FMMiddleware):
    """Stamp _meta.ui.visibility=["app"] onto app-internal tools in tools/list."""

    async def on_list_tools(self, context, call_next):
        tools = await call_next(context)
        out = []
        for tool in tools:
            if tool.name in _APP_ONLY_TOOLS:
                tool = tool.model_copy(deep=True)
                meta = dict(tool.meta or {})
                ui = dict(meta.get("ui") or {})
                ui["visibility"] = ["app"]
                meta["ui"] = ui
                tool.meta = meta
            out.append(tool)
        return out


mcp.add_middleware(_AppOnlyVisibility())


@mcp.custom_route("/mcp/file/{file_id}", methods=["GET"])
async def rest_file(request: Request) -> Response:
    """The text of a held upload, so a dropped file is a plain URL any client or server can fetch."""
    held = _take_upload(request.path_params.get("file_id", ""))
    if held is None:
        return JSONResponse({"error": "no such file, or it has expired (files are kept %d minutes)" % (_UPLOAD_TTL // 60)},
                            status_code=404)
    return Response(content=held[1], media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'inline; filename="%s"' % held[0].replace('"', ""), "Cache-Control": "no-store"})


@mcp.custom_route("/validate", methods=["POST"])
async def rest_validate(request: Request) -> Response:
    """Lint a figure ({data, config}) against the schema + parameter vocabulary."""
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return JSONResponse({"error": "invalid JSON body", "success": False}, status_code=400)
    figure = {"data": body.get("data", {}), "config": body.get("config", body)}
    return JSONResponse(cx_validate.lint_figure(figure))


@mcp.custom_route("/render", methods=["POST"])
async def rest_render(request: Request) -> Response:
    """Render a figure ({data, config, width?, height?}) to a PNG."""
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return JSONResponse({"error": "invalid JSON body"}, status_code=400)
    try:
        # Playwright's sync API cannot run inside the server's asyncio loop, so run
        # the render in a worker thread.
        png = await asyncio.to_thread(
            cx_render.render_png,
            body.get("data", {}), body.get("config", {}),
            int(body.get("width", 800)), int(body.get("height", 600)),
        )
        return Response(png, media_type="image/png")
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=500)


# ---------------------------------------------------------------------------
# Call logging + feedback (thumbs up/down)
# ---------------------------------------------------------------------------

CALL_LOG_DB = STATE_DIR / "call_log.db"

import sqlite3 as _sqlite3
import threading as _threading
import uuid as _uuid


class _CallLog:
    """
    Thread-safe SQLite logger for every tool call.

    Schema
    ──────
    tool_calls
      id          TEXT PRIMARY KEY   — UUID4
      tool        TEXT               — tool name (from _PATH_TO_TOOL)
      path        TEXT               — URL path
      request     TEXT               — JSON-serialised request body (query or POST)
      response    TEXT               — JSON-serialised response body (config + meta)
      status      INTEGER            — HTTP status code
      ts          TEXT               — ISO-8601 UTC timestamp
      rating      INTEGER NULL       — 1 = thumbs up, -1 = thumbs down
      comment     TEXT NULL          — optional free-text feedback
    """

    _lock = _threading.Lock()

    # Retention limit for the call log (the privacy policy's published number —
    # keep the two in step): rows older than this are deleted automatically, at
    # startup and then opportunistically at most once per sweep interval.
    RETENTION_DAYS = int(os.getenv("CX_CALL_LOG_RETENTION_DAYS", "90"))
    _SWEEP_EVERY_S = 6 * 3600

    def __init__(self, db_path: Path):
        self._path = str(db_path)
        self._last_sweep = 0.0
        self._init_db()
        self.purge_expired()

    def purge_expired(self) -> int:
        """Delete rows past RETENTION_DAYS (0 or negative disables). Returns rows deleted."""
        import time as _time
        from datetime import datetime, timedelta, timezone
        if self.RETENTION_DAYS <= 0:
            return 0
        cutoff = (datetime.now(timezone.utc) - timedelta(days=self.RETENTION_DAYS)).isoformat()
        with self._lock:
            con = self._connect()
            cur = con.execute("DELETE FROM tool_calls WHERE ts < ?", (cutoff,))
            con.commit()
            con.close()
        self._last_sweep = _time.monotonic()
        if cur.rowcount:
            log.info("call log: purged %d rows older than %d days", cur.rowcount, self.RETENTION_DAYS)
        return cur.rowcount

    def _connect(self):
        con = _sqlite3.connect(self._path, check_same_thread=False)
        con.execute("PRAGMA journal_mode=WAL")
        return con

    def _init_db(self):
        with self._lock:
            con = self._connect()
            con.execute("""
                CREATE TABLE IF NOT EXISTS tool_calls (
                    id       TEXT PRIMARY KEY,
                    tool     TEXT,
                    path     TEXT,
                    request  TEXT,
                    response TEXT,
                    status   INTEGER,
                    ts       TEXT,
                    rating   INTEGER,
                    comment  TEXT
                )
            """)
            # Who called: the real client IP (behind the Apache proxy) and, if the
            # caller sent an X-API-Key, a short hash of it — never the key itself.
            # Added after the table existed, so migrate in place; ALTER is a no-op
            # error when the column is already there.
            for col in ("ip TEXT", "api_key_id TEXT"):
                try:
                    con.execute("ALTER TABLE tool_calls ADD COLUMN " + col)
                except Exception:  # noqa: BLE001 - duplicate column: already migrated
                    pass
            con.commit()
            con.close()

    def log(
        self,
        call_id: str,
        tool: str,
        path: str,
        request: dict | str,
        response: dict | str,
        status: int,
        ip: str | None = None,
        api_key_id: str | None = None,
    ) -> None:
        import time as _time
        from datetime import datetime, timezone
        if self.RETENTION_DAYS > 0 and _time.monotonic() - self._last_sweep > self._SWEEP_EVERY_S:
            try:
                self.purge_expired()
            except Exception:  # noqa: BLE001 - retention must never break logging
                self._last_sweep = _time.monotonic()
        ts = datetime.now(timezone.utc).isoformat()
        req_str  = json.dumps(request)  if isinstance(request,  dict) else request
        resp_str = json.dumps(response) if isinstance(response, dict) else response
        with self._lock:
            con = self._connect()
            con.execute(
                "INSERT OR IGNORE INTO tool_calls "
                "(id, tool, path, request, response, status, ts, ip, api_key_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (call_id, tool, path, req_str, resp_str, status, ts, ip, api_key_id),
            )
            con.commit()
            con.close()

    def rate(self, call_id: str, rating: int, comment: str | None = None) -> dict | None:
        """Set rating (-1/1) and optional comment. Returns the row dict or None if not found."""
        with self._lock:
            con = self._connect()
            cur = con.execute(
                "UPDATE tool_calls SET rating=?, comment=? WHERE id=?",
                (rating, comment, call_id),
            )
            con.commit()
            if cur.rowcount == 0:
                con.close()
                return None
            row = con.execute(
                "SELECT tool, request, ts FROM tool_calls WHERE id=?", (call_id,)
            ).fetchone()
            con.close()
        if not row:
            return None
        try:
            req = json.loads(row[1]) if row[1] else {}
        except Exception:
            req = {}
        return {
            "tool":      row[0],
            "target":    req.get("target") or req.get("renderTo") or "",
            "client_id": req.get("client_id") or req.get("client") or "",
            "ts":        row[2],
        }

    def purge(
        self,
        tool: str | None = None,
        rated_only: bool = False,
    ) -> int:
        """
        Delete rows from tool_calls.
        - tool=None, rated_only=False  → delete ALL rows
        - tool='...'                   → delete only rows for that tool
        - rated_only=True              → delete only rows that have a rating
        Returns the number of rows deleted.
        """
        clauses = []
        params: list = []
        if tool:
            clauses.append("tool = ?")
            params.append(tool)
        if rated_only:
            clauses.append("rating IS NOT NULL")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._lock:
            con = self._connect()
            cur = con.execute(f"DELETE FROM tool_calls {where}", params)
            con.commit()
            deleted = cur.rowcount
            con.close()
        return deleted

    def export(
        self,
        tool: str | None = None,
        rated_only: bool = False,
        limit: int = 500,
    ) -> list[dict]:
        clauses = []
        params: list = []
        if tool:
            clauses.append("tool = ?")
            params.append(tool)
        if rated_only:
            clauses.append("rating IS NOT NULL")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(limit)
        with self._lock:
            con = self._connect()
            rows = con.execute(
                f"SELECT id, tool, path, request, response, status, ts, rating, comment "
                f"FROM tool_calls {where} ORDER BY ts DESC LIMIT ?",
                params,
            ).fetchall()
            con.close()
        keys = ["id", "tool", "path", "request", "response", "status", "ts", "rating", "comment"]
        result = []
        for row in rows:
            d = dict(zip(keys, row))
            # Deserialise stored JSON strings back to objects
            for field in ("request", "response"):
                try:
                    d[field] = json.loads(d[field])
                except Exception:
                    pass
            result.append(d)
        return result


# Singleton — initialised once at module load
_call_log = _CallLog(CALL_LOG_DB)


def _require_admin_key(request: "Request") -> "JSONResponse | None":
    """
    Return a 403 JSONResponse if the request does not supply the correct
    admin key in the ``X-Admin-Key`` header; return None if the key is valid.
    Uses hmac.compare_digest to prevent timing-based attacks.
    """
    import hmac
    if not ADMIN_KEY_CONFIGURED:
        return JSONResponse(
            {"error": "Forbidden: admin endpoints are disabled (ADMIN_KEY is not set)"},
            status_code=403,
        )
    provided = request.headers.get("X-Admin-Key", "")
    if not provided or not hmac.compare_digest(provided, ADMIN_KEY):
        return JSONResponse(
            {"error": "Forbidden: valid X-Admin-Key header required"},
            status_code=403,
        )
    return None


# ---------------------------------------------------------------------------
# Middleware: inject "tool" field into every JSON response
# ---------------------------------------------------------------------------

# Maps URL path → tool name injected into the response body.
_PATH_TO_TOOL: dict[str, str] = {
    "/generate":       "generate_canvasxpress_config",
    "/modify":         "modify_canvasxpress_config",
    "/action":         "action_canvasxpress_config",
    "/km":             "generate_km_config",
    "/params":         "get_chart_parameters",
    "/axes":           "suggest_axes",
    "/select":         "select_canvasxpress_chart",
    "/explain":        "explain_canvasxpress_property",
    "/explain-r":      "explain_canvasxpress_r",
    "/explain-ggplot": "explain_ggplot_to_canvasxpress",
    "/minimal-params": "get_minimal_params",
    "/map":            "create_map_config",
}


def _attach_call_trace(resp_obj: dict, started_at: float, trace: list) -> dict:
    """Add ``timing`` and ``llm_calls`` to the copy of a response that is stored
    in the call log (the bytes already sent to the client are untouched).

    ``timing.duration_ms`` is the whole request as seen by the middleware.
    ``llm_calls`` is one record per model call made while serving it (see
    ``llm_providers.begin_llm_trace``): model, latency, tokens, the verbatim
    user prompt and system suffix, and ``cost_usd`` from the configured rates.
    Tools that never call a model get an empty list. Best-effort: any failure
    leaves the response as it was.
    """
    try:
        import time as _time
        resp_obj["timing"] = {"duration_ms": round((_time.perf_counter() - started_at) * 1000, 1)}
        calls = []
        for rec in trace or []:
            rec = dict(rec)
            # usage_cost() prices with the configured model's rates, which is the
            # model these calls use unless a caller overrides it per call.
            rec["cost_usd"] = round(usage_cost(rec), 6) if rec.get("ok") else 0.0
            calls.append(rec)
        resp_obj["llm_calls"] = calls
    except Exception:  # noqa: BLE001 - accounting must never break logging
        pass
    return resp_obj


def _scope_header(scope, name: str) -> str:
    """First value of an HTTP header from an ASGI scope (case-insensitive), or ''."""
    want = name.lower().encode()
    for k, v in scope.get("headers") or []:
        if k.lower() == want:
            return v.decode("latin-1").strip()
    return ""


def _client_ip(scope) -> str | None:
    """The real caller's IP for the call log.

    The server binds to 127.0.0.1 and is reached only through the Apache
    reverse proxy (mcp-proxy.conf), so the socket peer is always the proxy and
    Apache APPENDS the real client to ``X-Forwarded-For`` — so the real caller is
    the LAST hop, not the first. A client may send its own ``X-Forwarded-For``;
    those caller-supplied hops come first and are spoofable, so taking the first
    hop would let a caller forge any IP (and dodge the per-IP limiter). Take the
    last hop. Falls back to the socket peer (direct local calls, e.g. the
    deploy's functional check) and to ``X-Real-IP``.
    """
    xff = _scope_header(scope, "x-forwarded-for")
    if xff:
        last = xff.split(",")[-1].strip()
        if last:
            return last
    real = _scope_header(scope, "x-real-ip")
    if real:
        return real
    client = scope.get("client")
    return client[0] if client else None


def _api_key_id(scope) -> str | None:
    """A short, stable id for the caller's X-API-Key — sha256 prefix, never the
    key — so calls can be grouped by key without the log holding a secret.
    None when no key was sent (the header is optional and not enforced)."""
    key = _scope_header(scope, "x-api-key")
    if not key:
        return None
    import hashlib
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


async def _send_json(send, status: int, payload: dict) -> None:
    """Emit a minimal ASGI JSON response (used by the AI-metering gate to refuse
    a request before it reaches a tool)."""
    body = json.dumps(payload).encode("utf-8")
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


class _InjectToolMiddleware:
    """
    Injects ``"tool"``, ``"valid"``, ``"datetime"``, and ``"request_id"`` into
    every JSON API response, and logs every call to the call-log SQLite DB.
    """

    def __init__(self, app):
        self._app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        path = scope.get("path", "")
        tool_name = _PATH_TO_TOOL.get(path)
        if tool_name is None:
            await self._app(scope, receive, send)
            return

        # CanvasXpress Cloud AI metering (off unless CX_AI_METER is configured;
        # a standalone/self-hosted MCP server is never metered). Reserve one
        # prepaid credit per model-backed generation before it runs; refuse with
        # 402 when the account is unknown or out of credits.
        if cloud_meter.metering_enabled() and path in cloud_meter.METERED_PATHS:
            account = _api_key_id(scope)
            if not account:
                await _send_json(send, 402, {"error": (
                    "AI generation on this server requires an API key with "
                    "CanvasXpress Cloud AI credits. See "
                    "https://www.canvasxpress.org/cloud.html")})
                return
            reserved = cloud_meter.reserve_credit(account, 1)
            if not reserved.get("ok"):
                await _send_json(send, 402, {
                    "error": ("Out of CanvasXpress Cloud AI credits. Buy a credit "
                              "pack at https://www.canvasxpress.org/cloud.html"),
                    "ai_credits": reserved.get("ai_credits", 0)})
                return

        # Request clock + LLM trace for the call log (see _attach_call_trace).
        import time as _time
        started_at = _time.perf_counter()
        begin_llm_trace()

        # --- Buffer the request body so we can log it ----------------------
        req_body_chunks: list[bytes] = []

        async def _buffered_receive():
            msg = await receive()
            if msg["type"] == "http.request":
                req_body_chunks.append(msg.get("body", b""))
            return msg

        # --- Intercept the response ----------------------------------------
        status_code = 200
        original_headers: list = []
        body_chunks: list[bytes] = []

        async def _intercept_send(message):
            nonlocal status_code, original_headers
            if message["type"] == "http.response.start":
                status_code = message["status"]
                original_headers = list(message.get("headers", []))
            elif message["type"] == "http.response.body":
                body_chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    raw = b"".join(body_chunks)
                    call_id = str(_uuid.uuid4())
                    # Detect JSONP: unwrap callback(json); before parsing
                    import re as _re
                    _jsonp_prefix: str | None = None
                    try:
                        _m = _re.match(
                            rb'^([a-zA-Z0-9_.]+)\(([\s\S]*)\);\s*$', raw.strip()
                        )
                        if _m:
                            _jsonp_prefix = _m.group(1).decode("utf-8")
                            raw = _m.group(2)
                    except Exception:
                        pass
                    try:
                        data = json.loads(raw)
                        if isinstance(data, dict) and "error" not in data:
                            data["tool"]       = tool_name
                            data["request_id"] = call_id
                            if "valid" not in data:
                                data["valid"] = True
                            if "datetime" not in data:
                                from datetime import datetime, timezone
                                data["datetime"] = datetime.now(timezone.utc).strftime(
                                    "%a, %d %b %Y %H:%M:%S GMT"
                                )
                        raw = json.dumps(data).encode()
                        if _jsonp_prefix:
                            raw = f"{_jsonp_prefix}({raw.decode()});".encode("utf-8")

                        # --- Log to SQLite (best-effort, never block response) ---
                        try:
                            req_raw = b"".join(req_body_chunks)
                            try:
                                req_obj = json.loads(req_raw) if req_raw else {}
                            except Exception:
                                req_obj = req_raw.decode(errors="replace")
                            # For GET/JSONP requests the body is empty — also capture query params
                            if not req_obj:
                                from urllib.parse import parse_qs
                                qs = scope.get("query_string", b"").decode(errors="replace")
                                req_obj = {k: v[0] if len(v) == 1 else v
                                           for k, v in parse_qs(qs).items()}
                            # Store only the non-binary parts of the response, on a
                            # copy so the trace fields never reach the client bytes
                            # (already serialised above).
                            resp_obj = dict(data) if isinstance(data, dict) else {}
                            _attach_call_trace(resp_obj, started_at, end_llm_trace())
                            _call_log.log(
                                call_id=call_id,
                                tool=tool_name,
                                path=path,
                                request=req_obj,
                                response=resp_obj,
                                status=status_code,
                                ip=_client_ip(scope),
                                api_key_id=_api_key_id(scope),
                            )
                        except Exception as _log_exc:
                            log.debug("call-log write failed: %s", _log_exc)

                    except Exception:
                        if _jsonp_prefix:
                            # Re-wrap stripped JSONP if inner JSON parse failed
                            raw = f"{_jsonp_prefix}({raw.decode()});".encode("utf-8")
                        # else pass through unchanged

                    new_headers = [
                        (k, v) for k, v in original_headers
                        if k.lower() not in (b"content-length",)
                    ]
                    new_headers.append((b"content-length", str(len(raw)).encode()))
                    await send({
                        "type":    "http.response.start",
                        "status":  status_code,
                        "headers": new_headers,
                    })
                    await send({
                        "type":      "http.response.body",
                        "body":      raw,
                        "more_body": False,
                    })

        await self._app(scope, _buffered_receive, _intercept_send)


class _BearerAuthMiddleware:
    """ASGI middleware enforcing ``Authorization: Bearer <token>`` when auth is
    required (``AUTH_REQUIRED``). Pure pass-through when auth is off, so a
    non-public instance is unchanged. CORS preflight (``OPTIONS``) and the exempt
    path prefixes (default ``/health``) are always allowed. Applies an optional
    per-token fixed-window rate limit (``CX_RATE_LIMIT_PER_MIN``)."""

    def __init__(self, app):
        self._app = app
        # token -> [window_minute, count] for the in-process rate limiter.
        self._hits: dict = {}

    async def __call__(self, scope, receive, send):
        # Pass through for non-HTTP scopes, or when auth is not required (the
        # middleware is normally only wired in when AUTH_REQUIRED, but honouring
        # it here keeps the class correct regardless of how it is mounted).
        if scope.get("type") != "http" or not AUTH_REQUIRED:
            await self._app(scope, receive, send)
            return
        method = scope.get("method", "")
        path = scope.get("path", "") or ""
        if method == "OPTIONS" or any(path.startswith(p) for p in AUTH_EXEMPT_PATHS):
            await self._app(scope, receive, send)
            return
        token = self._bearer(scope)
        if token is None or not _auth_token_ok(token):
            await self._send_json(
                send, 401,
                {"error": "unauthorized",
                 "detail": "Missing or invalid 'Authorization: Bearer <token>' header."},
                extra_headers=[(b"www-authenticate", b"Bearer")],
            )
            return
        # The part-fetch route stays authenticated (checked above) but is exempt
        # from the burst counter: it only re-reads a held result, and one large
        # dashboard is many such pieces — see _RATE_EXEMPT_PREFIXES.
        if (RATE_LIMIT_PER_MIN > 0 and not path.startswith(_RATE_EXEMPT_PREFIXES)
                and self._rate_limited(token)):
            await self._send_json(
                send, 429,
                {"error": "rate_limited",
                 "detail": f"Exceeded {RATE_LIMIT_PER_MIN} requests/min for this token."},
                extra_headers=[(b"retry-after", b"60")],
            )
            return
        await self._app(scope, receive, send)

    @staticmethod
    def _bearer(scope) -> str | None:
        for key, value in scope.get("headers", []):
            if key == b"authorization":
                raw = value.decode("latin-1").strip()
                if raw.lower().startswith("bearer "):
                    return raw[7:].strip()
                return None
        return None

    def _rate_limited(self, token: str) -> bool:
        window = int(_dt.datetime.now(_dt.timezone.utc).timestamp()) // 60
        rec = self._hits.get(token)
        if rec is None or rec[0] != window:
            self._hits[token] = [window, 1]
            return False
        rec[1] += 1
        return rec[1] > RATE_LIMIT_PER_MIN

    @staticmethod
    async def _send_json(send, status: int, payload: dict, extra_headers=None) -> None:
        body = json.dumps(payload).encode("utf-8")
        headers = [(b"content-type", b"application/json"),
                   (b"content-length", str(len(body)).encode())]
        if extra_headers:
            headers.extend(extra_headers)
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})


class _IpRateLimitMiddleware:
    """ASGI middleware applying a fixed-window per-IP request cap
    (``CX_RATE_LIMIT_PER_IP_PER_MIN``). Unlike the per-token limit in
    ``_BearerAuthMiddleware`` it is independent of auth, so it protects the OPEN
    instance (no token to key on) against a single caller hammering the costly
    LLM routes. CORS preflight (``OPTIONS``) and the ``AUTH_EXEMPT_PATHS``
    prefixes (default ``/health``) are never limited. Keyed on ``_client_ip()``
    (first ``X-Forwarded-For`` hop behind the local reverse proxy)."""

    def __init__(self, app):
        self._app = app
        # ip -> [window_minute, count]; pruned on window roll so the dict stays
        # bounded however many distinct IPs show up.
        self._hits: dict = {}
        self._window: int = -1

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or RATE_LIMIT_PER_IP_PER_MIN <= 0:
            await self._app(scope, receive, send)
            return
        method = scope.get("method", "")
        path = scope.get("path", "") or ""
        if method == "OPTIONS" or any(path.startswith(p) for p in AUTH_EXEMPT_PATHS):
            await self._app(scope, receive, send)
            return
        # Re-reading an already-produced held result costs nothing (no LLM, no
        # compute) and a single large dashboard is pulled in many such pieces, so
        # counting each part against the burst cap would throttle a caller mid-
        # fetch and abort the dashboard. Exempt the part-fetch route; the result's
        # own part count and TTL already bound it.
        if path.startswith(_RATE_EXEMPT_PREFIXES):
            await self._app(scope, receive, send)
            return
        ip = _client_ip(scope) or "unknown"
        if self._rate_limited(ip):
            await _BearerAuthMiddleware._send_json(
                send, 429,
                {"error": "rate_limited",
                 "detail": f"Exceeded {RATE_LIMIT_PER_IP_PER_MIN} requests/min from this address."},
                extra_headers=[(b"retry-after", b"60")],
            )
            return
        await self._app(scope, receive, send)

    def _rate_limited(self, ip: str) -> bool:
        window = int(_dt.datetime.now(_dt.timezone.utc).timestamp()) // 60
        if window != self._window:
            self._window = window
            self._hits = {}
        count = self._hits.get(ip, 0) + 1
        self._hits[ip] = count
        return count > RATE_LIMIT_PER_IP_PER_MIN


# Build the ASGI middleware list — passed to mcp.http_app()/mcp.run() below.
# Order is outermost-first: CORS (so OPTIONS preflight is answered before auth) →
# per-IP rate limit (only when configured) → bearer auth (only when required) →
# tool injection. CORS_ORIGINS is read from .env.
_cors_middleware: list = ([] if STRICT_REST else [
    Middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "X-Admin-Key", "Authorization"],
    ),
]) + ([Middleware(_IpRateLimitMiddleware)] if RATE_LIMIT_PER_IP_PER_MIN > 0 else []
) + ([Middleware(_BearerAuthMiddleware)] if (AUTH_REQUIRED and OAUTH_PROVIDER is None) else []) + [
    Middleware(_InjectToolMiddleware),
]


def resolve_data_headers(
    headers: list[str] | None, data: list[list] | None,
) -> tuple[list[str] | None, list[str]]:
    """
    The column names for a generate call, and any warnings about the data rows.

    With ``headers`` the caller has named the columns, so ``data`` holds data rows only and
    every row is data (none is consumed as a header row). Without ``headers`` the first row of
    ``data`` is the header row. Raises ValueError when ``data`` is not an array of arrays.
    """
    if data is None:
        return (list(headers) if headers is not None else None), []
    if not isinstance(data, list) or any(not isinstance(row, list) for row in data):
        raise ValueError(
            "data must be an array of arrays. Example: [[col1,col2,col3],[val1,val2,val3]]"
        )
    if headers is None:
        return extract_headers_from_data(data), []
    resolved = [str(h).strip() for h in headers]
    ragged = [i for i, row in enumerate(data) if len(row) != len(resolved)]
    warnings = []
    if ragged:
        warnings.append(
            "%d data row(s) do not have %d values (the number of headers), e.g. row %d"
            % (len(ragged), len(resolved), ragged[0])
        )
    return resolved, warnings


# Graph types intentionally not implemented by this server. A request that clearly
# asks for one of these returns a plain "not implemented" error instead of silently
# generating the closest supported type.
_UNIMPLEMENTED_GRAPHS = {
    "Genome":      ["genome browser", "genome track", "genome-track", "genomic track",
                    "ideogram", "coverage track", "genome viewer", "gene model track",
                    # regional-association vocabulary: these ARE supported, by
                    # create_locus_config, so the message below routes them there
                    "locuszoom", "locus zoom", "regional association", "gwas locus",
                    "locus plot", "fine-mapping plot", "association signal around"],
    "Fish":        ["fish plot", "fishplot", "clonal evolution", "tumor clone", "clone plot"],
    "OptionsWall": ["options wall", "optionswall", "option wall", "option chain wall"],
    "TreeBracket": ["tree bracket", "treebracket", "tournament bracket", "bracket diagram"],
    "Upset":       ["upset plot", "upset diagram", "upset chart", "upsetplot"],
}


def _detect_unimplemented_graph(description: str) -> str | None:
    """Return the name of an intentionally-unimplemented graph type the description asks
    for, or None. Keyword match on lowercased text; triggers are kept specific so a
    supported type is never caught (e.g. "Circos" maps to the supported Circular type)."""
    text = (description or "").lower()
    for name, triggers in _UNIMPLEMENTED_GRAPHS.items():
        if any(trigger in text for trigger in triggers):
            return name
    return None


@mcp.tool(
    annotations={"title": "Generate Chart Config", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description=(
        "Generate a CanvasXpress visualization config from a plain English description. "
        "Accepts headers, a CSV-style data array, and optional column_types metadata "
        "(string/numeric/factor/date) to guide axis assignment and grouping. "
        "All column references in the generated config are validated against the provided columns. "
        "Examples: 'clustered heatmap with RdBu colors', 'volcano plot with fold change on x-axis', "
        "'violin plot of gene expression by cell type', 'survival curve for two treatment groups'. "
        "Also handles Map (choropleth) charts — include headers where the first column contains "
        "geographic IDs (ISO-3 country codes for world maps, 2-letter state codes for US maps, etc.) "
        "and remaining columns hold the values to display. "
        "Returns a validated JSON config object ready to pass to new CanvasXpress()."
    ),
    meta=_META_FOR_CHART,
)
def generate_canvasxpress_config(
    description: Annotated[str, Field(description="Plain English chart description (e.g. 'clustered heatmap with RdBu colors'). For Map charts, mention the geographic scope, e.g. 'world map', 'US states'.")],
    headers: Annotated[list[str] | None, Field(description="Optional column names from your dataset, e.g. [\"Gene\",\"Sample1\",\"Treatment\"]. For Map charts the first column is the geographic ID column (ISO-3 country or 2-letter state codes).")] = None,
    data: Annotated[list[list] | None, Field(description="Optional CSV-style array of arrays. Without headers the first row is the header row; with headers every row is a data row.")] = None,
    column_types: Annotated[dict[str, str] | None, Field(description="Optional map of column name to type: one of 'string', 'numeric', 'factor', 'date'. Guides axis assignment and grouping.")] = None,
    semantic_types: Annotated[dict[str, str] | None, Field(description="Optional map of column name to a semantic type (e.g. 'PercentageChange', 'Rank', 'Percentage', 'Date', 'Count') that drives palette/baseline/scale defaults. Omit to auto-infer.")] = None,
    temperature: Annotated[float, Field(description="LLM sampling temperature 0.0-1.0 (default 0.0 = deterministic).")] = 0.0,
) -> dict:
    """
    Args:
        description: Plain English chart description.
                     For Map charts, mention the geographic scope
                     (e.g. 'world map', 'US states', 'map of Canada').
        headers: Optional list of column names from your dataset.
                 e.g. ["Gene", "Sample1", "Sample2", "Treatment"]
                 For Map charts, the first column should be the geographic ID column
                 (ISO-3 country codes for world maps, 2-letter state codes for US maps, etc.)
                 and subsequent columns should contain numeric values to display.
                 e.g. ["Country", "GDP", "Population"] for a world map
                      ["State", "Sales", "Units"]     for a US states map
        data: Optional flat CSV-style array of arrays.
              Without headers, the first row contains the column headers and the
              rest are data rows, e.g. [["Gene","Sample1","Treatment"],["BRCA1",1.2,"Control"]].
              With headers, headers are the header row and EVERY row of data is a
              data row (none is read as a header), e.g. headers=["Gene","Sample1"],
              data=[["BRCA1",1.2],["TP53",2.1]].
              For Map charts, first-column values must be geographic ID codes:
                World map:  ISO-3 codes like "ALB", "ARG", "AUS", "CAN", "FRA" ...
                US States:  2-letter codes like "CA", "TX", "NY", "FL", "WA" ...
                US Counties: 5-digit FIPS codes like "06037", "48113" ...
                Country sub-regions: feature property values from
                  https://canvasxpress.org/data/maps/<ISO3>.json —
                  set mapPropertyId in config to specify the matching property.
        column_types: Optional dict mapping column name to type.
                      Valid types: "string", "numeric", "factor", "date".
                      e.g. {"Gene": "string", "Expression": "numeric", "Treatment": "factor"}
                      Guides axis assignment: numerics to yAxis, factors to groupingFactors.
        semantic_types: Optional dict mapping column name to a *semantic* type describing
                      what the field MEANS, which deterministically drives
                      palette/baseline/scale defaults (merged only where you did not already
                      set that config key). Omit to auto-infer from column names and values.
                      Valid types: "PercentageChange" (alias "Delta"/"Change") → diverging
                      colorSpectrum centred on 0 when used as the colour channel; "Rank" →
                      sequential Viridis in rank order on the colour channel; "Percentage"
                      (alias "Proportion") → setMin:0/setMax:100 on the value axis; "Date"
                      (alias "YearMonth") → proportional time scale on the sample axis;
                      "Count" (alias "Quantity") → sequential colour or a 0 baseline.
                      e.g. {"pct_change": "PercentageChange", "rank": "Rank"}
        temperature: LLM creativity 0.0-1.0 (default 0.0 = deterministic).

    Returns:
        Dict with keys:
          config       (dict)  - the CanvasXpress JSON config object
          valid        (bool)  - True if all column refs are valid (or no headers given)
          warnings     (list)  - column validation warnings (empty if valid)
          invalid_refs (dict)  - map of config key to list of missing column names
          headers_used (list)  - the column names actually used for validation
          types_used   (dict)  - the column types passed in (if provided)
    """
    # ── Resolve headers ──────────────────────────────────────────────────────
    # headers (when given) name the columns; data then holds data rows only
    resolved_headers: list[str] | None = None
    data_warnings: list[str] = []
    try:
        resolved_headers, data_warnings = resolve_data_headers(headers, data)
    except ValueError as e:
        return {
            "config": {},
            "valid": False,
            "warnings": [str(e)],
            "invalid_refs": {},
            "headers_used": [],
        }
    if DEBUG and data is not None:
        bar = "─" * 64
        print(f"\n{bar}\n  DATA INPUT\n{bar}", file=sys.stderr)
        print(f"  Rows : {len(data)} ({'all data' if headers is not None else 'incl. header row'})", file=sys.stderr)
        print(f"  Columns : {resolved_headers}", file=sys.stderr)

    # Validate column_types values
    VALID_TYPES = {"string", "numeric", "factor", "date"}
    if column_types:
        bad = {k: v for k, v in column_types.items() if v not in VALID_TYPES}
        if bad:
            log.warning("Unknown column types ignored: %s. Valid: %s", bad, VALID_TYPES)
            column_types = {k: v for k, v in column_types.items() if v in VALID_TYPES}

    if DEBUG and column_types:
        bar = "─" * 64
        print(f"\n{bar}\n  COLUMN TYPES\n{bar}", file=sys.stderr)
        for col, typ in column_types.items():
            print(f"  {col:25s} → {typ}", file=sys.stderr)

    # ── Semantic types: validate supplied values, else auto-infer ───────────
    # Semantic types describe what each field MEANS and deterministically drive
    # presentation defaults (palette/baseline/scale) at the MCP layer. Explicit
    # values are validated against the vocabulary (unknowns dropped + logged, same
    # pattern as column_types); when omitted, inferred from names + values.
    if semantic_types:
        bad_sem = {k: v for k, v in semantic_types.items()
                   if cx_semantics.canonical_type(v) is None}
        if bad_sem:
            log.warning("Unknown semantic types ignored: %s. Valid: %s",
                        bad_sem, sorted(cx_semantics.SEMANTIC_TYPES))
            semantic_types = {k: v for k, v in semantic_types.items()
                              if cx_semantics.canonical_type(v) is not None}
    elif resolved_headers:
        semantic_types = cx_semantics.infer_semantic_types(
            resolved_headers, data, column_types)

    if DEBUG and semantic_types:
        bar = "─" * 64
        print(f"\n{bar}\n  SEMANTIC TYPES\n{bar}", file=sys.stderr)
        for col, typ in semantic_types.items():
            print(f"  {col:25s} → {typ}", file=sys.stderr)

    # ── Intentionally-unimplemented graph types ─────────────────────────────
    unimplemented = _detect_unimplemented_graph(description)
    if unimplemented:
        message = f"The '{unimplemented}' graph type is not implemented in this server."
        if unimplemented == "Genome":
            message += (" For a GWAS regional association (LocusZoom) plot \u2014 -log10(p) over "
                        "position with LD colouring and a transcript track \u2014 use the "
                        "create_locus_config tool instead.")
        log.info("Unimplemented graph type requested: %s", unimplemented)
        return {
            "config":         {},
            "valid":          False,
            "error":          message,
            "warnings":       [message],
            "invalid_refs":   {},
            "headers_used":   resolved_headers or [],
            "types_used":     column_types or {},
            "semantic_types_used": semantic_types or {},
            "removed_params": [],
        }

    log.info("Generating config for: %s", description)
    begin_request_usage()
    result = generate_config(description, resolved_headers, column_types, temperature)
    if isinstance(result, tuple):
        config, removed_params = result
    else:
        config, removed_params = result, []

    if not config:
        log.warning("LLM did not return a usable config for description: %s", description)
        return {
            "config":         {},
            "valid":          False,
            "warnings":       [
                "The description did not produce a valid CanvasXpress configuration. "
                "Try rephrasing — for example: 'Bar chart of expression values by gene', "
                "'Heatmap with RdBu colors', or 'Violin plot of score grouped by treatment'."
            ],
            "invalid_refs":   {},
            "headers_used":   resolved_headers or [],
            "types_used":     column_types or {},
            "semantic_types_used": semantic_types or {},
            "removed_params": [],
        }

    graph_type = config.get("graphType", "unknown")
    log.info("Generated graphType: %s", graph_type)

    # ── Map post-processing: ensure mapId is always set ─────────────────────
    if graph_type == "Map" and not config.get("mapId"):
        inferred = _infer_map_id(description)
        if inferred:
            config["mapId"] = inferred
            log.info("Inferred mapId '%s' from description", inferred)
        else:
            log.warning("Map config missing mapId and could not infer from description: %s", description)

    # ── Map post-processing: geocode _markers_to_geocode if LLM emitted them ─
    _geocode_warnings: list[str] = []
    raw_markers = config.pop("_markers_to_geocode", None)
    if graph_type == "Map" and raw_markers and isinstance(raw_markers, list):
        log.info("Geocoding %d marker(s) from _markers_to_geocode", len(raw_markers))
        map_result = create_map_config(
            map_id=config.get("mapId", "World"),
            markers=raw_markers,
        )
        geocoded_decos = map_result.get("config", {}).get("decorations")
        if geocoded_decos:
            # Merge with any existing decorations (e.g. pie) from the LLM config
            existing = config.get("decorations", {})
            if isinstance(existing, dict):
                existing.update(geocoded_decos)
            else:
                existing = geocoded_decos
            config["decorations"] = existing
            log.info("Added %d geocoded marker(s) to config", len(geocoded_decos.get("marker", [])))
        if map_result.get("warnings"):
            _geocode_warnings = map_result["warnings"]
            log.warning("Geocoding warnings: %s", _geocode_warnings)

    # ── KaplanMeier post-processing: fix colorBy type + fill missing axes ───
    if graph_type == "KaplanMeier":
        # colorBy must be a plain string, not a list
        color_by = config.get("colorBy")
        if isinstance(color_by, list):
            config["colorBy"] = color_by[0] if color_by else None
            if not color_by:
                config.pop("colorBy", None)
            log.info("KM: converted colorBy list to string: %s", config.get("colorBy"))

        # If headers available and axes are missing/wrong, use heuristic detection
        if resolved_headers and (not config.get("xAxis") or not config.get("yAxis")):
            detection = cx_survival.detect_km_columns(resolved_headers)
            if not config.get("xAxis") and detection.get("time_col"):
                config["xAxis"] = [detection["time_col"]]
                log.info("KM: auto-assigned xAxis=%s from column detection", config["xAxis"])
            if not config.get("yAxis") and detection.get("event_col"):
                config["yAxis"] = [detection["event_col"]]
                log.info("KM: auto-assigned yAxis=%s from column detection", config["yAxis"])
            if not config.get("colorBy") and detection.get("color_cols"):
                config["colorBy"] = detection["color_cols"][0]
                log.info("KM: auto-assigned colorBy=%s from column detection", config["colorBy"])

    # ── Auto-correct loess mis-routing ──────────────────────────────────────
    # LLMs sometimes set regressionType="loess" — loess is a separate param.
    if config.get("regressionType") == "loess":
        config.pop("regressionType")
        config.setdefault("showLoessFit", True)
        log.info("Auto-corrected regressionType=loess → showLoessFit=true")

    # ── Auto-correct grouping by a row-identifier column ─────────────────────
    # LLMs sometimes group a distribution chart by the ID column of wide data
    # (e.g. groupingFactors:["Rep"] with one row per replicate). Every group then
    # holds a single observation, so no distribution can be drawn and the engine
    # falls back to bars. Drop any grouping column whose values are all distinct.
    if graph_type in ("Boxplot", "Violin", "Dotplot") and resolved_headers and data:
        _gf = config.get("groupingFactors")
        if isinstance(_gf, list) and _gf:
            _kept = []
            for _col in _gf:
                _vals = [v for v in cx_semantics._column_values(_col, resolved_headers, data)
                         if not (v is None or (isinstance(v, str) and v.strip() == ""))]
                if len(_vals) > 1 and len(set(map(str, _vals))) == len(_vals):
                    log.info("Auto-removed groupingFactors column %r: one row per value", _col)
                else:
                    _kept.append(_col)
            if _kept:
                config["groupingFactors"] = _kept
            else:
                config.pop("groupingFactors", None)

    # ── Semantic-type presentation defaults (deterministic, respects explicit config) ──
    # Derive palette/baseline/scale from each column's meaning and fill ONLY keys the
    # LLM left unset — never overwrite an explicit choice. Inserted here so any column
    # refs the fragment introduces are still covered by validate_config_headers below.
    # Every emitted key is a real engine param in KNOWN_PARAMS, so the hallucinated-param
    # strip leaves it intact.
    if semantic_types and config:
        fragment = cx_semantics.derive_config_fragment(
            semantic_types, config, resolved_headers, data)
        for key, value in fragment.items():
            if key not in config:
                config[key] = value
                log.info("Semantic default applied: %s=%r", key, value)

    # ── Validate column references ───────────────────────────────────────────
    if resolved_headers and config:
        validation = validate_config_headers(config, resolved_headers)
        if DEBUG:
            bar = "─" * 64
            print(f"\n{bar}\n  STEP 6 — HEADER VALIDATION\n{bar}", file=sys.stderr)
            print(f"  Headers used : {resolved_headers}", file=sys.stderr)
            print(f"  Source       : {'data array' if data is not None else 'headers list'}", file=sys.stderr)
            print(f"  Valid        : {validation['valid']}", file=sys.stderr)
            if validation["warnings"]:
                for w in validation["warnings"]:
                    print(f"  ⚠️  {w}", file=sys.stderr)
            else:
                print("  ✅ All column references match provided columns", file=sys.stderr)
            print(f"{'─' * 64}\n", file=sys.stderr)
        if not validation["valid"]:
            log.warning("Header validation warnings: %s", validation["warnings"])
    else:
        # No columns to check references against, but still validate parameter VALUES
        # (enum members like networkLayoutType) so invalid values never pass silently.
        value_check = cx_knowledge.validate_param_values(config) if config else \
            {"warnings": [], "invalid_values": {}}
        validation = {
            "valid":          len(value_check["warnings"]) == 0,
            "warnings":       value_check["warnings"],
            "invalid_refs":   {},
            "invalid_values": value_check["invalid_values"],
        }
        if DEBUG:
            log.debug("No headers — column refs skipped; parameter values checked")

    # Warn, never silently drop: any param the strip removed (and the synonym layer
    # did not recover) is surfaced so an intent-bearing drop is visible to the caller.
    _removed_warnings = [
        f"Parameter '{p}' was not recognized and was removed from the config."
        for p in (removed_params or [])
    ]
    # Observability: which plain-English synonym (if any) seeded this config.
    _seed = cx_synonyms.seed_from_prompt(description)
    _matched_synonym = _seed["phrase"] if _seed else None

    # ── Render-ready data for the inline chart App view ──────────────────────
    # The view's renderChart expects data as [[headers],[row,...],...] (header row
    # first, so the engine's arrayToCX can name columns). When the caller passed
    # `headers` separately, `data` holds data rows only, so prepend the resolved
    # header row. When `headers` was None, data[0] IS already the header row — pass
    # it through unchanged. No data → unchanged (None), keeping the no-data path intact.
    view_data = data
    if data is not None and headers is not None and resolved_headers \
            and isinstance(data, list) and all(isinstance(row, list) for row in data):
        view_data = [list(resolved_headers)] + data

    return {
        "config":         config,
        "data":           view_data,
        "valid":          validation["valid"],
        "warnings":       validation["warnings"] + _geocode_warnings + data_warnings + _removed_warnings,
        "invalid_refs":   validation["invalid_refs"],
        "invalid_values": validation.get("invalid_values", {}),
        "headers_used":   resolved_headers or [],
        "types_used":     column_types or {},
        "semantic_types_used": semantic_types or {},
        "removed_params": removed_params,
        "matched_synonym": _matched_synonym,
        # Token/cost accounting for THIS request, so a caller (e.g. the
        # dashboards bridge) can report what a dashboard actually cost.
        "usage":          end_request_usage(),
    }
# Note: tier info is logged in debug mode but not returned to keep response lean


# ---------------------------------------------------------------------------------------------
# Figure reconstruction tool (cx_figure): publication URL + "figure N" -> live chart.
# Image-bearing calls cost 10-50x a text tool call, so this has its OWN per-caller cap and a
# whole-call deadline on top of the shared cost/kill-switch controls.
# ---------------------------------------------------------------------------------------------
FIGURE_DISABLED: bool = os.environ.get("CX_FIGURE_DISABLED", "").lower() in ("1", "true", "yes")
FIGURE_LIMIT_PER_MIN: int = int(os.environ.get("CX_FIGURE_LIMIT_PER_MIN", "5") or 0)
FIGURE_DEADLINE_S: float = float(os.environ.get("CX_FIGURE_DEADLINE_S", "50") or 0)
_FIGURE_CALLS: dict = {}   # caller -> [minute_bucket, count]

# Image-in route (iOS Figure-Capture plan P0). The anonymous /figure/reconstruct route is gated by
# Apple App Attest (a self-asserted install id is trivially rotated) and has a per-attested-key daily
# cap on top of the per-minute/per-IP caps the URL tool already uses.
FIGURE_ATTEST: str = os.environ.get("CX_FIGURE_ATTEST", "on").lower()      # "off" = dev only
FIGURE_ANON_PER_DAY: int = int(os.environ.get("CX_FIGURE_ANON_PER_DAY", "20") or 0)
FIGURE_IMAGE_MAX: int = 10 * 1024 * 1024                                   # well under _UPLOAD_MAX
APPLE_TEAM_ID: str = os.environ.get("CX_APPLE_TEAM_ID", "")
FIGURE_BUNDLE_ID: str = os.environ.get("CX_FIGURE_BUNDLE_ID", "org.canvasxpress.capture")
APPATTEST_ENV: str = os.environ.get("CX_APPATTEST_ENV", "production")
_FIGURE_DAY_CALLS: dict = {}   # attested key id (or IP when attest off) -> [utc_day, count]
_FIGURE_ATTEST_STORE = None    # lazy AttestStore


def _figure_attest_enabled() -> bool:
    """True unless CX_FIGURE_ATTEST is off/0/false/no (dev only)."""
    return FIGURE_ATTEST not in ("off", "0", "false", "no")


def _check_figure_attest_startup() -> None:
    """Refuse to start a PUBLIC instance with the App Attest gate disabled — the anonymous image
    route must never be open on a public profile. Called at import and unit-tested directly."""
    if not _figure_attest_enabled() and PUBLIC_PROFILE:
        raise RuntimeError(
            "CX_FIGURE_ATTEST=off is refused with CX_PUBLIC=1: the anonymous /figure/reconstruct "
            "route must be gated by Apple App Attest on a public instance."
        )


def _attest_store():
    """Lazily open the App Attest key store (SQLite under STATE_DIR)."""
    global _FIGURE_ATTEST_STORE
    if _FIGURE_ATTEST_STORE is None:
        from cx_figure.attest import AttestStore
        _FIGURE_ATTEST_STORE = AttestStore(STATE_DIR / "figure_attest.db")
    return _FIGURE_ATTEST_STORE


def _verify_figure_assertion(key_id, assertion_b64, image_bytes, challenge):
    """Verify a per-call App Attest assertion. Returns None on success or an error string (never
    raises). Isolated so the route's gate logic is unit-testable without a device signature."""
    import base64
    from cx_figure import attest as cxattest
    try:
        cxattest.verify_assertion(key_id, base64.b64decode(assertion_b64 or b""), image_bytes,
                                  challenge, team_id=APPLE_TEAM_ID, bundle_id=FIGURE_BUNDLE_ID,
                                  store=_attest_store())
    except Exception as exc:  # noqa: BLE001 - surface a reason, never raise to the handler
        return str(exc)
    return None


def _figure_over_daily_cap(key: str) -> bool:
    """Fixed-window per-UTC-day cap (CX_FIGURE_ANON_PER_DAY) keyed on the attested key id; 0 disables."""
    if FIGURE_ANON_PER_DAY <= 0:
        return False
    import time as _t
    day = int(_t.time() // 86400)
    rec = _FIGURE_DAY_CALLS.get(key)
    if not rec or rec[0] != day:
        _FIGURE_DAY_CALLS[key] = [day, 1]
        return False
    rec[1] += 1
    return rec[1] > FIGURE_ANON_PER_DAY


def _run_image_reconstruction(image_bytes, media_type, caption=None, want_dashboard=False) -> dict:
    """Shared core for the REST route and the MCP tool: disabled/budget checks, then
    cx_figure.image.reconstruct_from_image, metering the vision spend. Returns a result dict
    ({data, config, provenance, dashboard_spec?} / {declined, provenance} / {error})."""
    try:
        from cx_figure import image as cximage
    except Exception as exc:  # noqa: BLE001 - optional extra absent
        return {"error": "figure reconstruction is not installed on this server "
                         "(pip install canvasxpress-mcp[figure]): %s" % exc}
    if FIGURE_DISABLED:
        return {"error": "figure reconstruction is disabled by the operator (CX_FIGURE_DISABLED)"}
    block = generation_block_reason()
    if block:
        return {"error": block}
    try:
        result = cximage.reconstruct_from_image(image_bytes, media_type=media_type, caption=caption,
                                                want_dashboard=want_dashboard)
    except Exception as exc:  # noqa: BLE001 - HEIC and any read error surface as text, never bytes
        return {"error": str(exc)}
    prov = result.get("provenance", {})
    usage = prov.pop("_llm_usage", None)
    if usage:
        try:
            record_generation_cost(usage_cost(usage))
        except Exception:  # noqa: BLE001 - metering must not fail the call
            pass
    return result


def _sniff_media_type(image_bytes, fallback="image/jpeg") -> str:
    if image_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if image_bytes[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    return fallback


_check_figure_attest_startup()


def _figure_rate_limited(caller: str) -> bool:
    """Fixed-window per-caller cap (CX_FIGURE_LIMIT_PER_MIN); 0 disables it."""
    if FIGURE_LIMIT_PER_MIN <= 0:
        return False
    import time as _t
    now = int(_t.time() // 60)
    rec = _FIGURE_CALLS.get(caller)
    if not rec or rec[0] != now:
        _FIGURE_CALLS[caller] = [now, 1]
        return False
    rec[1] += 1
    return rec[1] > FIGURE_LIMIT_PER_MIN


def _figure_caller() -> str:
    """Best-effort caller id for the per-caller cap (the last X-Forwarded-For hop, via _client_ip)."""
    try:
        from fastmcp.server.dependencies import get_http_request
        return _client_ip(get_http_request().scope) or "anon"
    except Exception:  # noqa: BLE001 - no HTTP context (stdio / tests)
        return "anon"


@mcp.tool(
    annotations={"title": "Reconstruct Figure From URL", "readOnlyHint": True,
                 "destructiveHint": False, "openWorldHint": True},
    description=(
        "Reconstruct a published figure as a live CanvasXpress chart from its article URL and figure "
        "number. Fetches the open-access article (robots.txt + licence respected), locates figure N, "
        "and rebuilds it: exact when the data is embedded in the image, from the paper's data table "
        "for a volcano/survival figure when a table is linked, else by reading the chart. Returns "
        "{data, config, provenance} (and dashboard_spec when want_dashboard), or {error}."
    ),
)
def reconstruct_figure_from_url(
    url: Annotated[str, Field(description="URL of the open-access article page containing the figure to reconstruct.")],
    figure: Annotated[int | str, Field(description="Which figure to reconstruct: a figure number (e.g. 2) or label (e.g. \"Figure 2\").")],
    want_dashboard: Annotated[bool, Field(description="When True, also return a dashboard_spec built around the reconstructed figure.")] = False,
) -> dict:
    """Reconstruct figure `figure` at `url`. Never returns raw fetched bytes."""
    try:
        from cx_figure import orchestrate
    except Exception as exc:  # noqa: BLE001 - optional extra absent
        return {"error": "figure reconstruction is not installed on this server "
                         "(pip install canvasxpress-mcp[figure]): %s" % exc}
    if FIGURE_DISABLED:
        return {"error": "figure reconstruction is disabled by the operator (CX_FIGURE_DISABLED)"}
    block = generation_block_reason()
    if block:
        return {"error": block}
    caller = _figure_caller()
    if _figure_rate_limited(caller):
        return {"error": "rate limited: at most %d figure calls/min from one caller" % FIGURE_LIMIT_PER_MIN}

    import time as _t
    deadline = (_t.monotonic() + FIGURE_DEADLINE_S) if FIGURE_DEADLINE_S > 0 else None
    try:
        result = orchestrate.reconstruct(str(url), figure, deadline_ts=deadline)
    except orchestrate.FigureTimeout as exc:
        return {"error": "timed out", "provenance": {"stopped_at": exc.stopped_at, "partial": False}}
    except Exception as exc:  # noqa: BLE001 - surface the reason, never bytes
        return {"error": str(exc)}

    prov = result.get("provenance", {})
    usage = prov.pop("_llm_usage", None)
    if usage:
        try:
            record_generation_cost(usage_cost(usage))
        except Exception:  # noqa: BLE001 - metering must not fail the call
            pass
    out = {"provenance": prov}
    if result.get("declined"):
        out["declined"] = result["declined"]
        return out
    out["data"] = result["data"]
    out["config"] = result["config"]
    if want_dashboard:
        from cx_figure.to_dashboard_spec import to_spec
        out["dashboard_spec"] = to_spec({"data": result["data"], "config": result["config"],
                                         "provenance": prov})
    return out


# ---------------------------------------------------------------------------------------------
# Image-in reconstruction (iOS Figure-Capture plan P0): REST routes for the app + an MCP tool.
# /figure/* is served on the authenticated public instance (:8101) with /figure/ in its
# CX_AUTH_EXEMPT_PATHS, so the app calls without a bearer token but every reconstruct is gated by an
# Apple App Attest assertion instead. Images are processed in memory and never stored, logged or
# echoed back.
# ---------------------------------------------------------------------------------------------
def _figure_cors():
    return {} if STRICT_REST else {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*"}


@mcp.custom_route("/figure/info", methods=["GET", "OPTIONS"])
async def rest_figure_info(request: Request) -> Response:
    """What the app needs before its first upload: the third-party AI provider name for the consent
    screen (so it never drifts from the server), and whether attestation is required / the gate is off."""
    cors = _figure_cors()
    if request.method == "OPTIONS":
        return Response(status_code=204, headers=cors)
    from llm_providers import MODEL, PROVIDER
    return JSONResponse({"provider": PROVIDER, "model": MODEL,
                         "attest_required": _figure_attest_enabled(),
                         "disabled": FIGURE_DISABLED}, headers=cors)


@mcp.custom_route("/figure/challenge", methods=["GET", "OPTIONS"])
async def rest_figure_challenge(request: Request) -> Response:
    """Issue a single-use server challenge the device folds into its next attestation or assertion."""
    cors = _figure_cors()
    if request.method == "OPTIONS":
        return Response(status_code=204, headers=cors)
    from cx_figure.attest import issue_challenge
    return JSONResponse({"challenge": issue_challenge()}, headers=cors)


@mcp.custom_route("/figure/attest", methods=["POST", "OPTIONS"])
async def rest_figure_attest(request: Request) -> Response:
    """Register a device's App Attest key once: verify the attestation object and store the public key.
    Body (JSON): {key_id, attestation (base64), challenge}."""
    cors = _figure_cors()
    if request.method == "OPTIONS":
        return Response(status_code=204, headers=cors)
    if not _figure_attest_enabled():
        return JSONResponse({"error": "attestation is disabled on this instance"}, status_code=400, headers=cors)
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return JSONResponse({"error": "invalid JSON body"}, status_code=400, headers=cors)
    key_id = body.get("key_id")
    attestation_b64 = body.get("attestation")
    challenge = body.get("challenge")
    if not key_id or not attestation_b64 or not challenge:
        return JSONResponse({"error": "key_id, attestation and challenge are required"},
                            status_code=400, headers=cors)
    import base64
    from cx_figure import attest as cxattest
    try:
        cxattest.verify_attestation(key_id, base64.b64decode(attestation_b64), challenge,
                                    team_id=APPLE_TEAM_ID, bundle_id=FIGURE_BUNDLE_ID,
                                    environment=APPATTEST_ENV, store=_attest_store())
    except cxattest.AttestError as exc:
        return JSONResponse({"error": "attestation failed: %s" % exc}, status_code=401, headers=cors)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": "attestation could not be verified: %s" % exc},
                            status_code=400, headers=cors)
    return JSONResponse({"ok": True}, headers=cors)


@mcp.custom_route("/figure/reconstruct", methods=["POST", "OPTIONS"])
async def rest_figure_reconstruct(request: Request) -> Response:
    """Reconstruct a photographed chart. Multipart `image` (<=10 MB) + optional `caption` +
    `want_dashboard`; headers `X-Cx-Key-Id`, `X-Cx-Assertion`, `X-Cx-Challenge` carry the App Attest
    assertion. Returns {data, config, provenance, dashboard_spec?} or {declined, provenance} / {error}."""
    cors = _figure_cors()
    if request.method == "OPTIONS":
        return Response(status_code=204, headers=cors)

    # Read the image + options from multipart (preferred) or a raw body.
    content_type = request.headers.get("content-type", "")
    caption = None
    want_dashboard = False
    part_media_type = None
    try:
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            part = form.get("image")
            if part is None or not hasattr(part, "read"):
                return JSONResponse({"error": "multipart body has no 'image' file part"},
                                    status_code=400, headers=cors)
            image_bytes = await part.read()
            part_media_type = getattr(part, "content_type", None)
            caption = form.get("caption") or None
            want_dashboard = str(form.get("want_dashboard", "")).lower() in ("1", "true", "yes", "on")
        else:
            image_bytes = await request.body()
            caption = request.query_params.get("caption") or None
            want_dashboard = request.query_params.get("want_dashboard", "").lower() in ("1", "true", "yes", "on")
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": "could not read the image: %s" % exc}, status_code=400, headers=cors)
    if not image_bytes:
        return JSONResponse({"error": "no image in request"}, status_code=400, headers=cors)
    if len(image_bytes) > FIGURE_IMAGE_MAX:
        return JSONResponse({"error": "image larger than %d MB" % (FIGURE_IMAGE_MAX // (1024 * 1024))},
                            status_code=413, headers=cors)

    # App Attest gate → the cost caps are keyed on the attested key id (the real cost identity);
    # the corrected per-IP cap is applied as a second key.
    client_ip = _client_ip(request.scope) or "anon"
    if _figure_attest_enabled():
        key_id = request.headers.get("x-cx-key-id")
        assertion = request.headers.get("x-cx-assertion")
        challenge = request.headers.get("x-cx-challenge")
        if not key_id or not assertion or not challenge:
            return JSONResponse({"error": "missing App Attest assertion (X-Cx-Key-Id / X-Cx-Assertion / X-Cx-Challenge)"},
                                status_code=401, headers=cors)
        err = _verify_figure_assertion(key_id, assertion, image_bytes, challenge)
        if err:
            return JSONResponse({"error": "attestation failed: %s" % err}, status_code=401, headers=cors)
        cap_key = "key:" + key_id
    else:
        cap_key = "ip:" + client_ip

    # Per-minute (shared) + per-IP (corrected last-hop) + per-day caps. Dedup the keys so an
    # attest-off call (where cap_key already IS the IP key) is not counted twice.
    minute_keys = {cap_key, "ip:" + client_ip}
    if any(_figure_rate_limited(k) for k in minute_keys):
        return JSONResponse({"error": "rate limited: at most %d figure calls/min" % FIGURE_LIMIT_PER_MIN},
                            status_code=429, headers=cors)
    if _figure_over_daily_cap(cap_key):
        return JSONResponse({"error": "daily limit reached: at most %d reconstructions/day" % FIGURE_ANON_PER_DAY},
                            status_code=429, headers=cors)

    media_type = part_media_type or _sniff_media_type(image_bytes)
    out = _run_image_reconstruction(image_bytes, media_type, caption=caption, want_dashboard=want_dashboard)
    if "error" in out:
        msg = out["error"]
        status = 503 if ("disabled" in msg or "paused" in msg) else 400
        return JSONResponse(out, status_code=status, headers=cors)
    return JSONResponse(out, headers=cors)


@mcp.tool(
    annotations={"title": "Reconstruct Figure From Image", "readOnlyHint": True,
                 "destructiveHint": False, "openWorldHint": False},
    description=(
        "Reconstruct a chart image as a live CanvasXpress figure. Pass the image base64-encoded with "
        "its media type (image/png or image/jpeg). Exact when the image is a saved CanvasXpress PNG "
        "(the data is embedded), else read from the pixels by vision. Volcano/survival images are "
        "declined (their values cannot be read from a picture). Returns {data, config, provenance} "
        "(and dashboard_spec when want_dashboard), or {declined, provenance} / {error}."
    ),
)
def reconstruct_figure_from_image(
    image_base64: Annotated[str, Field(description="The chart image, base64-encoded.")],
    media_type: Annotated[str, Field(description="MIME type of the image: 'image/png' or 'image/jpeg' (default 'image/png').")] = "image/png",
    caption: Annotated[str | None, Field(description="Optional caption or context for the figure to aid reconstruction.")] = None,
    want_dashboard: Annotated[bool, Field(description="When True, also return a dashboard_spec built around the reconstructed figure.")] = False,
) -> dict:
    """Reconstruct a chart from an inline image (MCP clients). Never returns raw image bytes."""
    import base64
    try:
        image_bytes = base64.b64decode(image_base64)
    except Exception as exc:  # noqa: BLE001
        return {"error": "image_base64 is not valid base64: %s" % exc}
    if len(image_bytes) > FIGURE_IMAGE_MAX:
        return {"error": "image larger than %d MB" % (FIGURE_IMAGE_MAX // (1024 * 1024))}
    return _run_image_reconstruction(image_bytes, media_type or "image/png", caption=caption,
                                     want_dashboard=want_dashboard)


@mcp.tool(
    annotations={"title": "Modify Chart Config", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description=(
        "Modify an existing CanvasXpress config using a plain English instruction. "
        "Pass in your current config and describe what you want to change — add parameters, "
        "remove parameters, change values, switch color scheme, update axis titles, etc. "
        "The full existing config is preserved except for the changes you request. "
        "Examples: 'add a title My Chart', 'change the color scheme to Tableau', "
        "'remove the legend', 'set the x-axis title to Fold Change', "
        "'add groupingFactors for the Treatment column', 'switch to dark theme'. "
        "Returns the complete modified config ready to pass to new CanvasXpress()."
    ),
    meta=_META_FOR_CHART,
)
def modify_canvasxpress_config(
    config: Annotated[dict, Field(description="The existing CanvasXpress config to modify; preserved except for the requested changes.")],
    instruction: Annotated[str, Field(description="Plain English description of the change to apply, e.g. 'change colorScheme to Tableau', 'remove the legend'.")],
    headers: Annotated[list[str] | None, Field(description="Optional column names, used to validate any new column references the instruction introduces.")] = None,
    data: Annotated[list[list] | None, Field(description="Optional CSV-style data array (first row = headers); overrides headers for validation.")] = None,
    column_types: Annotated[dict[str, str] | None, Field(description="Optional map of column name to type: 'string', 'numeric', 'factor' or 'date'.")] = None,
    temperature: Annotated[float, Field(description="LLM sampling temperature 0.0-1.0 (default 0.0 = deterministic).")] = 0.0,
) -> dict:
    """
    Args:
        config:       The existing CanvasXpress JSON config to modify.
                      e.g. {"graphType": "Heatmap", "xAxis": ["Gene"], "colorScheme": "RdBu"}
        instruction:  Plain English description of the modification to apply.
                      e.g. "add a title", "change colorScheme to Tableau", "remove the legend"
        headers:      Optional column names — used to validate any new column references
                      introduced by the instruction.
        data:         Optional CSV-style data array (first row = headers). Overrides headers.
        column_types: Optional map of column name → type (string/numeric/factor/date).
        temperature:  LLM creativity 0.0–1.0 (default 0.0 = deterministic).

    Returns:
        Dict with keys:
          config        (dict) - the complete modified CanvasXpress JSON config
          valid         (bool) - True if all column refs exist in the provided columns
          warnings      (list) - column validation warnings (empty if valid)
          invalid_refs  (dict) - map of config key → missing column names
          headers_used  (list) - column names used for validation
          types_used    (dict) - column types passed in (if provided)
          changes       (dict) - summary of keys added, removed, and changed
    """
    if not config:
        return {
            "config": {},
            "valid": False,
            "warnings": ["config parameter is empty — nothing to modify."],
            "invalid_refs": {},
            "headers_used": [],
            "types_used":   {},
            "changes":      {},
        }

    # ── Resolve headers ──────────────────────────────────────────────────────
    resolved_headers: list[str] | None = None
    if data is not None:
        try:
            resolved_headers = extract_headers_from_data(data)
            log.info("Extracted %d headers from data array", len(resolved_headers))
        except ValueError as e:
            return {
                "config": config,
                "valid": False,
                "warnings": [str(e)],
                "invalid_refs": {},
                "headers_used": [],
                "types_used":   {},
                "changes":      {},
            }
    elif headers is not None:
        resolved_headers = headers

    # Validate column_types
    VALID_TYPES = {"string", "numeric", "factor", "date"}
    if column_types:
        bad = {k: v for k, v in column_types.items() if v not in VALID_TYPES}
        if bad:
            log.warning("Unknown column types ignored: %s", bad)
            column_types = {k: v for k, v in column_types.items() if v in VALID_TYPES}

    if DEBUG:
        bar = "─" * 64
        print(f"\n{bar}\n  MODIFY REQUEST\n{bar}", file=sys.stderr)
        print(f"  Instruction   : {instruction}", file=sys.stderr)
        print(f"  Existing keys : {list(config.keys())}", file=sys.stderr)
        if resolved_headers:
            print(f"  Headers       : {resolved_headers}", file=sys.stderr)

    log.info("Modifying config — instruction: %s", instruction)
    result = modify_config(config, instruction, resolved_headers, column_types, temperature)
    if isinstance(result, tuple):
        modified, removed_params = result
    else:
        modified, removed_params = result, []

    # ── Build change summary ─────────────────────────────────────────────────
    changes = {
        "added":   [k for k in modified if k not in config],
        "removed": [k for k in config   if k not in modified],
        "changed": [k for k in config   if k in modified and config[k] != modified[k]],
    }
    log.info(
        "Modification complete — added: %s  removed: %s  changed: %s",
        changes["added"], changes["removed"], changes["changed"],
    )

    # ── Auto-correct loess mis-routing ──────────────────────────────────────
    if modified.get("regressionType") == "loess":
        modified.pop("regressionType")
        modified.setdefault("showLoessFit", True)
        log.info("Auto-corrected regressionType=loess → showLoessFit=true")

    # ── Validate column references ───────────────────────────────────────────
    if resolved_headers and modified:
        validation = validate_config_headers(modified, resolved_headers)
        if DEBUG:
            bar = "─" * 64
            print(f"\n{bar}\n  MODIFY — HEADER VALIDATION\n{bar}", file=sys.stderr)
            print(f"  Valid : {validation['valid']}", file=sys.stderr)
            if validation["warnings"]:
                for w in validation["warnings"]:
                    print(f"  ⚠️  {w}", file=sys.stderr)
    else:
        validation = {"valid": True, "warnings": [], "invalid_refs": {}}

    return {
        "config":         modified,
        "data":           data,
        "prompt":         instruction,
        "valid":          validation["valid"],
        "warnings":       validation["warnings"],
        "invalid_refs":   validation["invalid_refs"],
        "headers_used":   resolved_headers or [],
        "types_used":     column_types or {},
        "changes":        changes,
        "removed_params": removed_params,
    }



@mcp.tool(
    annotations={"title": "Generate Kaplan-Meier Config", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description=(
        "Generate, validate, and detect columns for Kaplan-Meier survival plot configs. "
        "Accepts any combination of: a plain English description, column headers or a full data "
        "array, and/or an existing config to validate and fix. "
        "Automatically detects which columns are time, event, and grouping from the dataset. "
        "KM statistics (median survival, confidence intervals, log-rank p-value) are computed "
        "and rendered by CanvasXpress itself. "
        "Examples: description='OS curve by treatment arm' with headers=['PatientID','OS_Time','OS_Status','Treatment']; "
        "or config={...} to validate an existing KM config."
    ),
    meta=_META_FOR_CHART,
)
def generate_km_config(
    description: Annotated[str | None, Field(description="Plain English description of the Kaplan-Meier plot, e.g. 'Overall survival by treatment arm with 95% CI'.")] = None,
    headers:     Annotated[list[str] | None, Field(description="Column names from your dataset, e.g. [\"PatientID\",\"OS_Time\",\"OS_Status\",\"Treatment\"].")] = None,
    data:        Annotated[list[list] | None, Field(description="Full data array with the first row as column headers; headers are extracted automatically when provided.")] = None,
    config:      Annotated[dict | None, Field(description="An existing KM config to validate, fix and/or enrich.")] = None,
    temperature: Annotated[float, Field(description="LLM sampling temperature 0.0-1.0 (default 0.0 = deterministic).")] = 0.0,
) -> dict:
    """
    Args:
        description: Plain English description of the KM plot you want.
                     e.g. "Overall survival by treatment arm with 95% CI"
        headers:     Column names from your dataset.
                     e.g. ["PatientID", "OS_Time", "OS_Status", "Treatment"]
        data:        Full data array — first row must be column headers.
                     e.g. [["ID","Time","Event","Arm"],["P1",24,1,"A"],...]
                     When provided, headers are extracted automatically.
        config:      An existing KM config to validate, fix, and/or enrich.
                     e.g. {"graphType":"KaplanMeier","xAxis":["OS_Time"],...}
        temperature: LLM creativity 0.0–1.0 (default 0.0 = deterministic).

    Returns:
        Dict with keys:
          config           (dict)      - the CanvasXpress KM JSON config
          valid            (bool)      - True if config passes all KM validation rules
          errors           (list)      - must-fix issues (e.g. missing xAxis)
          warnings         (list)      - should-fix issues and notes
          suggestions      (list)      - optional improvements
          column_detection (dict|None) - detected time/event/group columns + confidence
    """
    log.info(
        "KM skill: description=%s headers=%s data_rows=%s config_keys=%s",
        bool(description), bool(headers),
        len(data) - 1 if data else 0,
        list(config.keys()) if config else None,
    )

    if not any([description, headers, data, config]):
        return {
            "config":           {"graphType": "KaplanMeier"},
            "data":             None,
            "valid":            False,
            "errors":           ["At least one of description, headers, data, or config must be provided."],
            "warnings":         [],
            "suggestions":      ["Pass headers or data so columns can be detected automatically."],
            "column_detection": None,
        }

    result = cx_survival.handle_generate_km(
        description     = description,
        headers         = headers,
        data            = data,
        config          = config,
        temperature     = temperature,
        llm_complete_fn = llm_complete,
    )
    if isinstance(result, dict):
        result.setdefault("data", data)
    return result


@mcp.tool(
    annotations={"title": "Search Chart Parameters", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description=(
        "Query the CanvasXpress parameter knowledge base. "
        "Fetch parameters, their valid values, and descriptions from the "
        "canvasxpress-LLM schema — sourced live from GitHub with local cache fallback. "
        "Usage: pass graph_type to list all parameters for a chart type, "
        "param_name to look up a single parameter's valid values and description, "
        "or both to check whether a parameter applies to a specific chart type. "
        "Examples: graph_type='Heatmap', param_name='colorScheme', "
        "param_name='areaType' graph_type='Area'."
    )
)
def query_canvasxpress_params(
    graph_type: Annotated[str | None, Field(description="A CanvasXpress chart type (e.g. \"Heatmap\", \"Scatter2D\", \"Violin\"); returns all parameters that apply to it.")] = None,
    param_name: Annotated[str | None, Field(description="A parameter name (e.g. \"colorScheme\", \"areaType\"); returns its full definition, valid values and applicable graph types.")] = None,
    refresh: Annotated[bool, Field(description="When True, re-fetch SCHEMA.md from GitHub even if the cache is fresh.")] = False,
) -> dict:
    """
    Args:
        graph_type: CanvasXpress chart type e.g. "Heatmap", "Scatter2D", "Violin".
                    Returns all parameters that apply to this chart type.
        param_name: Parameter name e.g. "colorScheme", "areaType", "histogramType".
                    Returns full definition including valid values and applicable graph types.
        refresh:    If True, re-fetch SCHEMA.md from GitHub even if cache is fresh.

    Returns:
        Dict with:
          For a single param:  {found, param, description, type, valid_values, graph_types, schema_source}
          For a graph type:    {graph_type, param_count, params: {name: {description, type, valid_values}}, schema_source}
          For all params:      {param_count, params, schema_source, tip}
    """
    if refresh:
        cx_knowledge.load_schema(force=True)
        log.info("cx_knowledge schema refreshed on request")
    return cx_knowledge.handle_query_params(
        graph_type=graph_type,
        param_name=param_name,
    )

@mcp.tool(
    annotations={"title": "Get Axes Info", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description=(
        "Return axis assignment rules for a given CanvasXpress graph type. "
        "Explains which axis keys are valid (xAxis, yAxis, zAxis, xAxis2), "
        "which are forbidden, what data types belong on each axis, and which "
        "axis title parameter applies (smpTitle vs xAxisTitle/yAxisTitle). "
        "Use this before generating or modifying a config when you are unsure "
        "about axis structure for a chart type. "
        "Examples: graph_type='Bar', 'Scatter2D', 'Heatmap', 'KaplanMeier', 'BarLine'."
    )
)
def get_axes_info(
    graph_type: Annotated[str, Field(description="A CanvasXpress chart type, e.g. 'Bar', 'Scatter2D', 'Heatmap', 'KaplanMeier', 'BarLine'.")],
) -> dict:
    """
    Args:
        graph_type: CanvasXpress graph type string, e.g. "Bar", "Scatter2D", "Heatmap".

    Returns:
        Dict with keys:
          graph_type        (str)  - the requested graph type
          category          (str)  - "single_dim" | "multi_dim" | "combined"
          valid_axes        (list) - axis keys that apply (e.g. ["xAxis"])
          invalid_axes      (list) - axis keys that must NOT be used
          axis_title_param  (str)  - correct axis title param for the category
          notes             (str)  - human-readable summary of the axis rules
          schema_snippet    (str)  - relevant axis params from the live cx_knowledge schema
    """
    COMBINED = {"AreaLine", "BarLine", "DotLine", "Pareto", "StackedLine", "StackedPercentLine"}
    MULTI_DIM = {
        "Scatter2D", "Scatter3D", "ScatterBubble2D", "Volcano", "Spaghetti",
        "Contour", "Streamgraph", "Bump", "KaplanMeier", "TimeSeries",
    }

    gt = graph_type.strip()

    if gt in MULTI_DIM:
        needs_z = gt in {"Scatter3D", "ScatterBubble2D"}
        valid_axes = ["xAxis", "yAxis"] + (["zAxis"] if needs_z else [])
        category = "multi_dim"
        invalid_axes = []
        axis_title_param = "xAxisTitle / yAxisTitle"
        notes = (
            f"{gt} requires both xAxis (numeric) and yAxis (numeric). "
            + ("Also requires zAxis. " if needs_z else "")
            + "Use xAxisTitle and yAxisTitle for axis labels. Never use smpTitle."
        )
    elif gt in COMBINED:
        valid_axes = ["xAxis", "xAxis2"]
        category = "combined"
        invalid_axes = ["yAxis"]
        axis_title_param = "smpTitle"
        notes = (
            f"{gt} uses xAxis for the primary numeric series and xAxis2 for the "
            "secondary numeric series. Never use yAxis. "
            "Use smpTitle to label the categorical sample axis, never yAxisTitle."
        )
    else:
        # Default to single_dim (covers known + unknown graph types)
        valid_axes = ["xAxis"]
        category = "single_dim"
        invalid_axes = ["yAxis"]
        axis_title_param = "smpTitle"
        heatmap_note = (
            " Exception: for Heatmap, the variable names (genes/features) go in "
            "xAxis because that is how CanvasXpress structures heatmap data."
            if gt == "Heatmap" else ""
        )
        notes = (
            f"{gt} is single-dimensional: xAxis holds the NUMERIC column(s). "
            "The categorical dimension (samples) is populated automatically from the data — "
            "do not put category names in xAxis. "
            "Use smpTitle to label the sample axis. "
            "Never use yAxis or yAxisTitle." + heatmap_note
        )

    snippet = cx_knowledge.get_param_snippet(graph_type=gt)
    return {
        "graph_type":       gt,
        "category":         category,
        "valid_axes":       valid_axes,
        "invalid_axes":     invalid_axes,
        "axis_title_param": axis_title_param,
        "notes":            notes,
        "schema_snippet":   snippet or "(schema not loaded)",
    }


@mcp.tool(
    annotations={"title": "Annotate Semantic Types", "readOnlyHint": True,
                 "destructiveHint": False, "openWorldHint": False},
    description=(
        "Suggest a SEMANTIC type for each column — what the field MEANS — so presentation "
        "defaults (palette/baseline/scale) can be derived deterministically rather than guessed. "
        "Read-only: inspect or override the inferred types before calling "
        "generate_canvasxpress_config (pass the result back as its semantic_types argument). "
        "For each tagged column it returns the type, a one-line rationale (which signal fired), "
        "and the CanvasXpress config fragment that type would contribute. "
        "Vocabulary: PercentageChange/Delta, Rank, Percentage/Proportion, Date/YearMonth, "
        "Count/Quantity. Supply column values in `data` for value-based inference; names alone "
        "work too."
    )
)
def annotate_semantic_types(
    headers: Annotated[list[str], Field(description="Column names to annotate, e.g. [\"gene\",\"pct_change\",\"rank\"].")],
    data: Annotated[list[list] | None, Field(description="Optional row-oriented 2-D array (a header row is tolerated) enabling value-based inference.")] = None,
    column_types: Annotated[dict[str, str] | None, Field(description="Optional coarse types per column: 'string', 'numeric', 'factor' or 'date'.")] = None,
) -> dict:
    """
    Args:
        headers:      Column names to annotate, e.g. ["gene", "pct_change", "rank"].
        data:         Optional row-oriented 2-D array (header row tolerated) enabling
                      value-based inference (e.g. values straddling 0 → PercentageChange).
        column_types: Optional coarse types ({"string","numeric","factor","date"}).

    Returns:
        Dict with keys:
          semantic_types   (dict) - {column: semantic_type} for each tagged column
          rationale        (dict) - {column: why that type was chosen}
          fragment_preview (dict) - the config keys these types would contribute
          vocabulary       (list) - the supported semantic-type names
    """
    types = cx_semantics.infer_semantic_types(headers, data, column_types)
    rationale = {
        col: cx_semantics.rationale_for(col, stype, headers, data, column_types)
        for col, stype in types.items()
    }
    # Preview each type's contribution on its NATURAL channel: colour-channel types
    # (Delta/Rank/Count) probed as the colorBy column; axis types (Percentage/Date) probed
    # with no aesthetic. Merged into one preview (first column wins on a shared global key).
    fragment_preview: dict = {}
    for col, stype in types.items():
        canon = cx_semantics.canonical_type(stype)
        probe = {"colorBy": col} if canon in ("PercentageChange", "Rank", "Count") else {}
        for key, value in cx_semantics.derive_config_fragment({col: stype}, probe, headers, data).items():
            fragment_preview.setdefault(key, value)
    return {
        "semantic_types":   types,
        "rationale":        rationale,
        "fragment_preview": fragment_preview,
        "vocabulary":       sorted(cx_semantics.SEMANTIC_TYPES),
    }




@mcp.tool(
    annotations={"title": "Select Chart Type", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description=(
        "Recommend the most appropriate CanvasXpress graphType given column names, "
        "column types, and an optional plain-English description of what you want to show. "
        "Use this BEFORE generate_canvasxpress_config when you are unsure which chart "
        "type best fits your data structure. Accepts structured column metadata "
        "(numeric/factor/string/date) and returns a ranked list of graphType candidates "
        "with rationale, clinical use notes, and a ready-made description hint to pass "
        "directly to generate_canvasxpress_config. "
        "By default deterministic and instant (no LLM call). "
        "Set llm_first=true to ask the LLM to freely choose the best chart type from the "
        "full catalogue before falling back to scoring for alternatives. "
        "intent is optional — omitting it scores purely on column structure and column name patterns. "
        "Examples: column_types={\'SOC\':\'factor\',\'Treatment\':\'factor\',\'AE_Count\':\'numeric\'}; "
        "intent=\'overall survival by arm\' with "
        "column_types={\'Time\':\'numeric\',\'Event\':\'numeric\',\'Arm\':\'factor\'}."
    )
)
def select_canvasxpress_chart(
    intent: Annotated[str, Field(description="Plain-English description of what you want to show, e.g. 'AE counts by SOC across 3 treatment arms'.")],
    column_types: Annotated[dict[str, str], Field(description="Map of column name to type: 'numeric', 'factor', 'string', 'date', 'integer' or 'binary'.")],
    n_samples: Annotated[Optional[int], Field(description="Optional total row count; used to prefer Dotplot over Boxplot for small cohorts (n<30) and warn about overplotting (n>5000).")] = None,
    category_cardinalities: Annotated[Optional[dict[str, int]], Field(description="Optional map of column name to its distinct-value count; a count over 50% of n_samples marks the column as a row label, unfit for grouping.")] = None,
    max_level_fractions: Annotated[Optional[dict[str, float]], Field(description="Optional map of column name to the fraction of rows in its largest level; a value over 0.9 marks a near-constant column, unfit for grouping.")] = None,
    llm_first: Annotated[bool, Field(description="When True, the LLM freely chooses the best chart type before the deterministic scorer runs (default False = deterministic only).")] = False,
) -> dict:
    """
    Args:
        intent:       Plain-English description of what you want to show.
                      e.g. "AE counts by SOC across 3 treatment arms"
        column_types: Dict mapping column name to type.
                      Valid types: "numeric", "factor", "string", "date", "integer", "binary".
                      e.g. {"SOC": "factor", "Treatment": "factor", "AE_Count": "numeric"}
        n_samples:    Optional total row count. Used to prefer Dotplot over Boxplot for
                      small cohorts (n < 30) and warn about overplotting for large datasets
                      (n > 5000).
        llm_first:    When True, the LLM is asked to freely choose the best chart type from
                      the full CanvasXpress catalogue before the deterministic scorer runs.
                      The LLM's choice becomes the top recommendation; the scorer populates
                      alternatives. Defaults to False (deterministic only).

    Returns:
        Dict with keys:
          intent             (str)  - echoed back
          column_summary     (dict) - {n_factor, n_numeric, n_time}
          top_recommendation (dict) - best graphType with description, clinical_use, next_step
          alternatives       (list) - up to 3 other candidate graphTypes
          generate_hint      (str)  - suggested description string to pass to
                                      generate_canvasxpress_config as the \'description\' argument
          llm_first          (bool) - echoed back
    """
    log.info(
        "select_canvasxpress_chart: intent=%r  columns=%s  n_samples=%s  llm_first=%s",
        intent, list(column_types.keys()), n_samples, llm_first,
    )
    def _llm_text(system: str, user: str) -> str:
        text, usage = _guarded_llm_complete(system, user, temperature=0.0, max_tokens=300)
        log.debug("tiebreak LLM raw=%r  stop=%s", text[:120] if text else "", usage.get("stop_reason"))
        return text

    # ── LLM-first mode: ask LLM to pick freely from the full catalogue ────────
    llm_first_choice: str | None = None
    llm_first_reason: str = ""
    if llm_first:
        llm_first_choice, llm_first_reason = _llm_select_chart(
            intent=intent,
            column_types=column_types,
            n_samples=n_samples or 0,
            llm_complete=_llm_text,
        )
        log.info("llm_first choice=%r  reason=%r", llm_first_choice, llm_first_reason)

    result = cx_selector.select_chart(intent, column_types, n_samples,
                                       category_cardinalities=category_cardinalities,
                                       llm_complete=_llm_text)

    # If LLM-first produced a valid choice, promote it to the top recommendation
    if llm_first_choice and llm_first_choice != result["top_recommendation"]["graphType"]:
        import cx_selector as _cxs
        info = _cxs.CHART_CATALOGUE.get(llm_first_choice, {})
        llm_top = {
            "graphType":       llm_first_choice,
            "score":           result["top_recommendation"].get("score", 1.0),
            "category":        info.get("category", ""),
            "description":     info.get("description", ""),
            "clinical_use":    info.get("clinical_use", ""),
            "next_step":       info.get("next_step",
                                        f"generate_canvasxpress_config with description='{llm_first_choice} chart'"),
            "scoring_factors": [f"LLM selected: {llm_first_reason}"],
        }
        # Move old top into alternatives (dedup)
        old_top = result["top_recommendation"]
        existing_gts = {a["graphType"] for a in result["alternatives"]}
        if old_top["graphType"] not in existing_gts:
            result["alternatives"] = [old_top] + result["alternatives"]
        result["alternatives"] = result["alternatives"][:3]
        result["top_recommendation"] = llm_top
    tb = result.get("tiebreak", {})
    log.info(
        "select_canvasxpress_chart → top=%s  alts=%s  tiebreak_used=%s",
        result["top_recommendation"]["graphType"],
        [a["graphType"] for a in result["alternatives"]],
        tb.get("used", False),
    )

    # Attach minimal config to top recommendation and each alternative
    # and validate that all required axes are populated
    warnings: list[str] = []

    def _validate_minimal_config(gt: str, cfg: dict) -> list[str]:
        """Return a list of warnings for any required axis that is empty/missing."""
        req = get_minimal_parameters(gt).get("required_parameters", [])
        issues = []
        for param in req:
            if param == "graphType":
                continue
            val = cfg.get(param)
            if not val or val == []:
                issues.append(f"{gt}: required parameter '{param}' is not populated")
        return issues

    _bmc_kwargs = dict(
        max_level_fractions=max_level_fractions,
        category_cardinalities=category_cardinalities,
        n_samples=n_samples,
    )
    top_cfg = _build_minimal_config(result["top_recommendation"]["graphType"], column_types, **_bmc_kwargs)
    result["top_recommendation"]["minimal_config"] = top_cfg
    warnings.extend(_validate_minimal_config(result["top_recommendation"]["graphType"], top_cfg))

    for alt in result["alternatives"]:
        alt_cfg = _build_minimal_config(alt["graphType"], column_types, **_bmc_kwargs)
        alt["minimal_config"] = alt_cfg

    result["valid"]     = len(warnings) == 0
    result["warnings"]  = warnings
    result["llm_first"] = llm_first

    return result


def _llm_select_chart(
    intent: str,
    column_types: dict[str, str],
    n_samples: int,
    llm_complete: Any,
) -> tuple[str | None, str]:
    """
    Ask the LLM to freely choose the best CanvasXpress chart type from the full catalogue.

    Returns (graphType, reason) or (None, error_message).
    """
    import cx_selector as _cxs

    valid_names = list(_cxs.CHART_CATALOGUE.keys())
    catalogue_lines = "\n".join(
        f"  {gt}: {_cxs.CHART_CATALOGUE[gt].get('description', '')}"
        for gt in valid_names
    )
    col_lines = "\n".join(f"  - {col} ({typ})" for col, typ in column_types.items())
    intent_line = f"Goal: {intent}\n" if intent else ""

    system = (
        "You are a data visualization expert specializing in CanvasXpress charts. "
        "Choose the single most appropriate chart type for the given dataset and goal. "
        "Reply with EXACTLY one chart name from the provided list, a pipe |, and a brief "
        "one-sentence reason. Example: Scatter2D | Best for showing correlation between two numeric variables."
    )
    user = (
        f"{intent_line}"
        f"Dataset: {n_samples} rows, columns:\n{col_lines}\n\n"
        f"Available chart types:\n{catalogue_lines}\n\n"
        f"Reply with exactly one of these names: {', '.join(valid_names)}"
    )

    try:
        raw = _guarded_llm_complete(system, user).strip()
        if not raw:
            return None, "LLM returned empty response"
        if "|" in raw:
            chosen, reason = raw.split("|", 1)
            chosen = chosen.strip()
            reason = reason.strip()
        else:
            parts = raw.split()
            chosen = parts[0].rstrip(".,:;") if parts else ""
            reason = ""
        if chosen in valid_names:
            return chosen, reason
        for name in valid_names:
            if name.lower() == chosen.lower():
                return name, reason
        return None, f"LLM returned unrecognised chart type: {chosen!r}"
    except Exception as exc:
        return None, f"LLM error: {exc}"


@mcp.tool(
    annotations={"title": "List Chart Types", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description="List all supported CanvasXpress chart types with descriptions and categories.",
)
def list_chart_types() -> dict:
    """Returns chart types organized by category."""
    return {
        "single_dimensional": {
            "Bar": "Vertical or horizontal bars; grouped, stacked, diverging",
            "Line": "Trends over time or categories",
            "Area": "Filled line; overlapping, stacked, or percent",
            "Boxplot": "Box-and-whisker distribution summary",
            "Violin": "Kernel density distribution",
            "Heatmap": "Color matrix with optional clustering/dendrograms",
            "Pie": "Part-to-whole circular",
            "Donut": "Pie with center hole",
            "Stacked": "Stacked bars (absolute)",
            "StackedPercent": "100% stacked bars",
            "Histogram": "Binned frequency",
            "Density": "Smooth kernel density curve",
            "Dotplot": "Individual data points",
            "Lollipop": "Dot + stem for rankings",
            "Waterfall": "Cumulative change",
            "Cleveland": "Horizontal dot plot",
            "Dumbbell": "Before/after comparison",
            "Ridgeline": "Overlapping density curves by group",
            "Treemap": "Hierarchical nested rectangles",
            "Sankey": "Flow diagram",
            "Chord": "Circular flow between categories",
            "Alluvial": "Multi-level flow",
            "Venn": "Set overlaps",
            "Radar": "Spider/radar chart",
            "WordCloud": "Text frequency visualization",
            "CDF": "Cumulative distribution function",
            "StripPlot": "Jittered individual points per category",
            "Slope": "Before/after slopegraph of change between two conditions",
            "Pyramid": "Population/age pyramid — back-to-back bars split by group",
            "Sparklines": "Small-multiples strips — one compact trend per series",
        },
        "multi_dimensional": {
            "Scatter2D": "2D scatter; PCA, UMAP, tSNE, MA, volcano-style",
            "Scatter3D": "3D scatter",
            "ScatterBubble2D": "Bubble chart (size = 3rd variable)",
            "Volcano": "Volcano plot for differential expression",
            "Contour": "2D density contour",
            "Spaghetti": "Connected scatter for longitudinal data",
            "Streamgraph": "Flowing stacked area over time",
        },
        "combined": {
            "BarLine": "Bar + line overlay",
            "AreaLine": "Area + line overlay",
            "DotLine": "Dot + line overlay",
            "Pareto": "Bar + cumulative line",
        },
        "network_hierarchy": {
            "Network": "Force-directed node-edge graph",
            "Tree": "Hierarchical tree",
            "Sunburst": "Radial hierarchy",
            "TreeBracket": "Tournament-style bracket from a hierarchy",
        },
        "special": {
            "KaplanMeier": "Survival curves",
            "Correlation": "Correlation matrix",
            "Gantt": "Project scheduling",
            "Tornado": "Sensitivity analysis",
            "TimeSeries": "Time series with irregular intervals",
            "Fish": "Clonal evolution over time",
            "Genome": "Genome browser with feature/signal tracks (LocusZoom)",
            "Upset": "UpSet plot of set intersections",
            "OptionsWall": "Candlesticks + options chain (IV/premium flanks)",
        },
        # Named scatterType variants of Scatter2D — chart types users ask for by
        # name, selected via graphType:"Scatter2D" + scatterType (not distinct
        # graphTypes). The intent-synonym map seeds these from plain English.
        "scatter_variants": {
            "Manhattan": "Genome-wide Manhattan plot — graphType Scatter2D + scatterType:'manhattan'",
            "Miami": "Mirrored dual-Manhattan — graphType Scatter2D + scatterType:'miami'",
            "Clustree": "Clustering-resolution tree — graphType Scatter2D + scatterType:'clustree'",
        },
    }


@mcp.tool(
    annotations={"title": "Explain Config Property", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description="Get an explanation of any CanvasXpress configuration property.",
)
def explain_config_property(
    property: Annotated[str, Field(description="The CanvasXpress config property name to explain, e.g. 'colorScheme', 'graphOrientation'.")],
) -> str:
    """
    Args:
        property: The config property name to explain.
    """
    VALID_COLOR_SCHEMES = (
        "YlGn, YlGnBu, GnBu, BuGn, PuBuGn, PuBu, BuPu, RdPu, PuRd, OrRd, YlOrRd, YlOrBr, "
        "Purples, Blues, Greens, Oranges, Reds, Greys, PuOr, BrBG, PRGn, PiYG, RdBu, RdGy, "
        "RdYlBu, Spectral, RdYlGn, Bootstrap, Economist, Excel, GGPlot, Solarized, PaulTol, "
        "ColorBlind, Tableau, WallStreetJournal, Stata, BlackAndWhite, CanvasXpress"
    )
    VALID_THEMES = (
        "bw, classic, cx, dark, economist, excel, ggblanket, ggplot, gray, grey, "
        "highcharts, igray, light, linedraw, minimal, none, ptol, solarized, stata, "
        "tableau, void0, wsj"
    )
    explanations = {
        "graphType": "The chart type. One of 70+ supported types (Bar, Heatmap, Scatter2D, etc.)",
        "xAxis": "Array of column names for the x-axis. For single-dimensional graphs this is the only axis.",
        "yAxis": "Array of column names for the y-axis. Only for multi-dimensional graph types.",
        "zAxis": "Array of column names for the z-axis. Required for Scatter3D and ScatterBubble2D.",
        "xAxis2": "Secondary x-axis for combined graph types (BarLine, AreaLine, etc.)",
        "groupingFactors": "Array of column names used to group/color data. e.g. ['Treatment', 'CellType']",
        "colorBy": "Column name to color data points by. e.g. 'Species'",
        "shapeBy": "Column name to assign different shapes to data points.",
        "sizeBy": "Column name to scale data point sizes.",
        "colorScheme": f"Color palette. Valid options: {VALID_COLOR_SCHEMES}",
        "theme": f"Visual theme. Valid options: {VALID_THEMES}",
        "title": "Chart title string.",
        "xAxisTitle": "X-axis label (for multi-dimensional graphs).",
        "yAxisTitle": "Y-axis label (for multi-dimensional graphs).",
        "smpTitle": "Sample axis title for single-dimensional graphs (replaces yAxisTitle).",
        "samplesClustered": "Hierarchically cluster columns with a dendrogram. Use for heatmaps.",
        "variablesClustered": "Hierarchically cluster rows with a dendrogram. Use for heatmaps.",
        "showLegend": "Show/hide legend. Boolean.",
        "legendPosition": "Legend position: topRight, right, bottomRight, bottom, bottomLeft, left, topLeft, top.",
        "graphOrientation": "Bar/chart direction: 'horizontal' or 'vertical'.",
        "showRegressionFit": "Show regression line on scatter plots. Boolean.",
        "regressionType": "Regression type for showRegressionFit. Valid values: linear, exponential, logarithmic, power, polynomial. Do NOT use 'loess' here — use showLoessFit instead.",
        "showLoessFit": "Show LOESS/lowess smooth curve on scatter plots (separate from regressionType). Boolean or variable annotation name.",
        "showConfidenceIntervals": "Show confidence bands. Boolean.",
        "transformData": "Data transformation: log2, log10, -log2, -log10, exp2, exp10, sqrt, percentile, zscore.",
        "xAxisTransform": "X-axis transform: log2, log10, -log2, -log10, etc.",
        "yAxisTransform": "Y-axis transform: log2, log10, -log2, -log10, etc.",
        "segregateSamplesBy": "Array of columns to facet/split samples into subplots.",
        "segregateVariablesBy": "Array of columns to facet/split variables into subplots.",
        "filterData": 'Array of filter arrays: [["guess", "colName", "like", "value"]]',
        "sortData": 'Array of sort arrays: [["smp", "smp", "colName"]]',
        "areaType": "Area chart subtype: overlapping, stacked, percent.",
        "densityPosition": "Density chart layout: normal (overlapping), stacked, filled.",
        "histogramType": "Histogram style with multiple series: dodged, staggered, stacked.",
        "dumbbellType": "Dumbbell style: arrow, bullet, cleveland, connected, line, lineConnected, stacked.",
        "boxplotNotched": "Show notched boxplots. Boolean.",
        "showBoxplotOriginalData": "Overlay original data points on boxplots. Boolean.",
        "jitter": "Jitter data points in dotplots/boxplots/scatter. Boolean.",
        "showViolinBoxplot": "Show embedded boxplot inside violin. Boolean.",
        "decorations": "Visual annotations: lines, points, or text overlaid on the chart.",
        "smpOverlays": "Sample metadata columns to overlay as annotation tracks on 1D plots.",
        "varOverlays": "Variable metadata columns to overlay on heatmaps.",
        "setMinX": "Set minimum x-axis value.",
        "setMaxX": "Set maximum x-axis value.",
        "setMinY": "Set minimum y-axis value.",
        "setMaxY": "Set maximum y-axis value.",
        "ridgeBy": "Column name for creating ridgeline plots (replaces groupingFactors for Ridgeline).",
        "sankeyAxes": "Array of column names for Sankey/Alluvial/Ribbon flow axes.",
        "pivotBy": "Column to pivot data with (reshape from wide to long).",
        "stackBy": "Column to stack samples in bar graphs.",
    }
    if property in explanations:
        return f"**`{property}`** — {explanations[property]}"
    return (
        f"No built-in explanation for `{property}`. "
        f"See the full API: https://canvasxpress.org/parameters.html"
    )


@mcp.tool(
    annotations={"title": "CanvasXpress in R Guide", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description=(
        "Explain how to use CanvasXpress in R. "
        "Covers installation, basic usage, creating charts with canvasXpress(), "
        "passing data frames, setting config parameters, and running in Shiny or R Markdown. "
        "Optionally filter by topic: 'installation', 'basic', 'shiny', 'rmarkdown', 'data', 'config'. "
        "Use this when a user asks how to use CanvasXpress in R or wants R code examples."
    )
)
def explain_canvasxpress_r(
    topic: Annotated[str | None, Field(description="Optional topic filter: 'installation', 'basic', 'shiny', 'rmarkdown', 'data' or 'config'. Omit for the full guide.")] = None,
) -> dict:
    """
    Args:
        topic: Optional topic filter. One of: 'installation', 'basic', 'shiny',
               'rmarkdown', 'data', 'config'. Returns all topics if omitted.

    Returns:
        Dict with topic sections explaining CanvasXpress usage in R.
    """
    sections = {
        "installation": {
            "title": "Installation",
            "content": (
                "Install from CRAN:\n"
                "  install.packages('canvasXpress')\n\n"
                "Or install the development version from GitHub:\n"
                "  # install.packages('devtools')\n"
                "  devtools::install_github('neuhausi/canvasXpress')\n\n"
                "Load the package:\n"
                "  library(canvasXpress)"
            ),
        },
        "basic": {
            "title": "Basic Usage",
            "content": (
                "The main function is canvasXpress(). It accepts a data matrix/data frame "
                "and a list of configuration options.\n\n"
                "Simple bar chart example:\n"
                "  library(canvasXpress)\n\n"
                "  # Data: rows = variables/genes, cols = samples\n"
                "  data <- t(mtcars[1:5, 1:4])\n\n"
                "  canvasXpress(\n"
                "    data            = data,\n"
                "    graphType       = 'Bar',\n"
                "    title           = 'My Bar Chart',\n"
                "    colorScheme     = 'Blues'\n"
                "  )\n\n"
                "Scatter plot example:\n"
                "  canvasXpress(\n"
                "    data            = mtcars,\n"
                "    asSampleData    = TRUE,\n"
                "    graphType       = 'Scatter2D',\n"
                "    xAxis           = list('wt'),\n"
                "    yAxis           = list('mpg'),\n"
                "    colorBy         = 'cyl',\n"
                "    title           = 'Weight vs MPG'\n"
                "  )"
            ),
        },
        "data": {
            "title": "Data Format",
            "content": (
                "CanvasXpress in R expects data in one of two orientations:\n\n"
                "1. Standard matrix orientation (default):\n"
                "   - Rows = variables (genes, features, metrics)\n"
                "   - Columns = samples\n"
                "   - Use for heatmaps, bar charts, boxplots, etc.\n\n"
                "   data <- matrix(rnorm(20), nrow=4,\n"
                "                  dimnames=list(c('GeneA','GeneB','GeneC','GeneD'),\n"
                "                               c('S1','S2','S3','S4','S5')))\n\n"
                "2. Sample-as-rows orientation (asSampleData = TRUE):\n"
                "   - Rows = observations/samples\n"
                "   - Columns = variables\n"
                "   - Use for scatter plots, PCA, regression, etc.\n\n"
                "   canvasXpress(data = iris, asSampleData = TRUE, ...)\n\n"
                "3. Annotation data (smpAnnot / varAnnot):\n"
                "   - smpAnnot: data frame of sample metadata (rows = samples)\n"
                "   - varAnnot: data frame of variable metadata (rows = variables)\n\n"
                "   smp_meta <- data.frame(Treatment = c('A','A','B','B','B'),\n"
                "                          row.names  = colnames(data))\n"
                "   canvasXpress(\n"
                "     data     = data,\n"
                "     smpAnnot = smp_meta,\n"
                "     graphType = 'Heatmap',\n"
                "     smpOverlays = list('Treatment')\n"
                "   )"
            ),
        },
        "config": {
            "title": "Configuration Parameters",
            "content": (
                "All CanvasXpress JSON config parameters map directly to R function arguments "
                "or can be passed via the 'config' list.\n\n"
                "Passing parameters directly:\n"
                "  canvasXpress(\n"
                "    data             = data,\n"
                "    graphType        = 'Heatmap',\n"
                "    colorScheme      = 'RdBu',\n"
                "    samplesClustered = TRUE,\n"
                "    variablesClustered = TRUE,\n"
                "    showLegend       = TRUE,\n"
                "    title            = 'Gene Expression Heatmap'\n"
                "  )\n\n"
                "Using the config list for bulk parameter passing:\n"
                "  cfg <- list(\n"
                "    graphType        = 'Heatmap',\n"
                "    colorScheme      = 'RdBu',\n"
                "    samplesClustered = TRUE\n"
                "  )\n"
                "  do.call(canvasXpress, c(list(data = data), cfg))\n\n"
                "Key parameters:\n"
                "  graphType        - chart type (Bar, Scatter2D, Heatmap, Violin, etc.)\n"
                "  xAxis            - list of column names for x-axis\n"
                "  yAxis            - list of column names for y-axis (multi-dim only)\n"
                "  groupingFactors  - list of columns to group/color by\n"
                "  colorScheme      - color palette name\n"
                "  colorBy          - column to color points by\n"
                "  title            - chart title\n"
                "  width / height   - widget dimensions in pixels"
            ),
        },
        "shiny": {
            "title": "Using CanvasXpress in Shiny",
            "content": (
                "CanvasXpress integrates with Shiny via canvasXpressOutput() and renderCanvasXpress().\n\n"
                "  library(shiny)\n"
                "  library(canvasXpress)\n\n"
                "  ui <- fluidPage(\n"
                "    canvasXpressOutput('myPlot', width = '800px', height = '500px')\n"
                "  )\n\n"
                "  server <- function(input, output) {\n"
                "    output$myPlot <- renderCanvasXpress({\n"
                "      canvasXpress(\n"
                "        data        = t(mtcars[1:5, 1:4]),\n"
                "        graphType   = 'Bar',\n"
                "        colorScheme = 'Tableau'\n"
                "      )\n"
                "    })\n"
                "  }\n\n"
                "  shinyApp(ui, server)\n\n"
                "Reactive updates: rebuild the canvasXpress() call inside renderCanvasXpress() "
                "using reactive inputs normally — the widget re-renders automatically."
            ),
        },
        "rmarkdown": {
            "title": "Using CanvasXpress in R Markdown / Quarto",
            "content": (
                "CanvasXpress renders as an interactive HTML widget in R Markdown and Quarto documents.\n\n"
                "In an R Markdown chunk:\n"
                "  ```{r}\n"
                "  library(canvasXpress)\n\n"
                "  canvasXpress(\n"
                "    data      = t(mtcars[1:8, 1:5]),\n"
                "    graphType = 'Boxplot',\n"
                "    title     = 'mtcars Boxplot'\n"
                "  )\n"
                "  ```\n\n"
                "For static PDF output, use the saveAsPng argument or htmltools::save_html() "
                "to export as a standalone HTML file first:\n"
                "  library(htmltools)\n"
                "  cx <- canvasXpress(data = t(mtcars), graphType = 'Bar')\n"
                "  save_html(cx, 'my_chart.html')"
            ),
        },
    }

    topic_lower = topic.strip().lower() if topic else None
    if topic_lower and topic_lower in sections:
        return {
            "topic": topic_lower,
            "section": sections[topic_lower],
            "available_topics": list(sections.keys()),
        }

    if topic_lower and topic_lower not in sections:
        return {
            "error": f"Unknown topic '{topic}'. Valid topics: {list(sections.keys())}",
            "available_topics": list(sections.keys()),
        }

    return {
        "overview": (
            "The canvasXpress R package wraps the CanvasXpress JavaScript library as an "
            "htmlwidget, enabling interactive charts in RStudio, Shiny apps, and R Markdown "
            "documents. All CanvasXpress chart types and config parameters are supported."
        ),
        "sections": sections,
        "available_topics": list(sections.keys()),
    }


@mcp.tool(
    annotations={"title": "ggplot Conversion Guide", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description=(
        "Explain how to use CanvasXpress with ggplot2 in R. "
        "canvasXpress() accepts a ggplot object directly and converts it to an interactive widget — "
        "no separate bridge function needed. Covers supported geoms, a usage example, and how the "
        "translation works. Use this when a user asks about ggplot2 + CanvasXpress."
    )
)
def explain_canvasxpress_ggplot(
    topic: Annotated[str | None, Field(description="Optional topic filter for the ggplot2-to-CanvasXpress guide; omit to get the full guide and the list of available topics.")] = None,
) -> dict:
    """
    Args:
        topic: Optional topic filter. One of: 'overview', 'installation', 'geoms', 'example'.
               Returns all topics if omitted.

    Returns:
        Dict with topic sections explaining CanvasXpress ggplot2 integration.
    """
    sections = {
        "overview": {
            "title": "Overview",
            "content": (
                "canvasXpress() accepts a ggplot2 object directly and converts it into an interactive "
                "CanvasXpress HTML widget. It acts as a translator: it parses the ggplot object's "
                "layers, geoms, and aesthetic mappings, converts them to a CanvasXpress JSON "
                "configuration, and renders an interactive chart with tooltips, zooming, and "
                "interactive legends.\n\n"
                "You build your plot with standard ggplot2 syntax, then pass the ggplot object to "
                "canvasXpress() instead of printing it:\n\n"
                "  library(ggplot2)\n"
                "  library(canvasXpress)\n\n"
                "  p <- ggplot(iris, aes(x = Petal.Length, y = Petal.Width, color = Species)) +\n"
                "         geom_point(size = 3) +\n"
                "         labs(title = 'Iris Petal Length vs. Width') +\n"
                "         theme_minimal()\n\n"
                "  canvasXpress(p)  # renders as an interactive CanvasXpress widget"
            ),
        },
        "installation": {
            "title": "Installation",
            "content": (
                "Both packages are needed — the ggplot2 integration is built into canvasXpress.\n\n"
                "  install.packages('canvasXpress')\n"
                "  install.packages('ggplot2')\n\n"
                "  library(canvasXpress)\n"
                "  library(ggplot2)\n\n"
                "Or install the development version of canvasXpress:\n"
                "  devtools::install_github('neuhausi/canvasXpress')\n\n"
                "The result renders as an interactive htmlwidget in RStudio, Shiny, and R Markdown."
            ),
        },
        "geoms": {
            "title": "Supported Geoms",
            "content": (
                "canvasXpress() supports 22+ ggplot2 geom types:\n\n"
                "Statistical & Density:\n"
                "  geom_density(), geom_density_2d(), geom_smooth(), geom_contour()\n\n"
                "Categorical:\n"
                "  geom_bar(), geom_col(), geom_boxplot(), geom_violin()\n\n"
                "Positional:\n"
                "  geom_point(), geom_jitter(), geom_dotplot(), geom_rug()\n\n"
                "Connectors:\n"
                "  geom_path(), geom_line(), geom_step(), geom_ribbon(), geom_area()\n\n"
                "Annotations:\n"
                "  geom_text(), geom_label(), geom_abline(), geom_hline(), geom_vline()\n\n"
                "Binning:\n"
                "  geom_bin2d(), geom_hex()\n\n"
                "Other:\n"
                "  geom_qq(), geom_quantile(), geom_raster()"
            ),
        },
        "example": {
            "title": "Usage Example",
            "content": (
                "Build any ggplot2 plot as normal, then pass the object to canvasXpress():\n\n"
                "  library(ggplot2)\n"
                "  library(canvasXpress)\n\n"
                "  # Scatter plot\n"
                "  p <- ggplot(iris, aes(x = Petal.Length, y = Petal.Width, color = Species)) +\n"
                "         geom_point(size = 3) +\n"
                "         labs(title = 'Iris Petal Length vs. Width')\n"
                "  canvasXpress(p)\n\n"
                "  # Boxplot\n"
                "  p2 <- ggplot(iris, aes(x = Species, y = Sepal.Length, fill = Species)) +\n"
                "          geom_boxplot()\n"
                "  canvasXpress(p2)\n\n"
                "  # Density with smoothing\n"
                "  p3 <- ggplot(mtcars, aes(x = wt, y = mpg)) +\n"
                "          geom_point() +\n"
                "          geom_smooth(method = 'lm')\n"
                "  canvasXpress(p3)\n\n"
                "The resulting widget includes interactive tooltips, zooming, pan, and legend toggling."
            ),
        },
    }

    topic_lower = topic.strip().lower() if topic else None
    if topic_lower and topic_lower in sections:
        return {
            "topic": topic_lower,
            "section": sections[topic_lower],
            "available_topics": list(sections.keys()),
        }

    if topic_lower and topic_lower not in sections:
        return {
            "error": f"Unknown topic '{topic}'. Valid topics: {list(sections.keys())}",
            "available_topics": list(sections.keys()),
        }

    return {
        "overview": (
            "canvasXpress() accepts a ggplot2 object directly — build your plot with ggplot2 syntax "
            "and pass it to canvasXpress() to get an interactive widget. Supports 22+ geom types."
        ),
        "sections": sections,
        "available_topics": list(sections.keys()),
    }


# ---------------------------------------------------------------------------
# Dashboards (canvasxpress-dashboards spec: compose / validate / explain)
# ---------------------------------------------------------------------------

@mcp.tool(
    annotations={"title": "Compose Dashboard", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description=(
        "Compose a multi-panel LINKED dashboard spec for the canvasxpress-dashboards "
        "npm package from a list of CanvasXpress charts. For a dashboard of ONE dataset, "
        "call suggest_canvasxpress_dashboard first (it takes a bundled dataset name or the "
        "table itself and needs no panels); use this tool when you need to choose the charts "
        "or combine different datasets. Each panel is a {data, config} "
        "pair (use generate_canvasxpress_config to create them), plus an optional title "
        "and width in grid columns. Panels sharing the same data are automatically "
        "linked: clicking a bar/slice/row in one selects the matching samples in the "
        "others (the engine's broadcast mechanism). Returns the validated dashboard "
        "spec JSON, a ready-to-paste HTML snippet that renders it, and any validation "
        "errors. It renders itself in the dashboard view: do not redraw it in an HTML widget. "
        "Deterministic and instant (no LLM call)."
    ),
    meta=_META_FOR_DASHBOARD,
)
def compose_canvasxpress_dashboard(
    title: Annotated[str, Field(description="Dashboard title; also derives the spec id.")],
    panels: Annotated[list, Field(description="List of {data, config, title?, width?} panel objects. data/config are a CanvasXpress data object and config; width is grid columns (1-12).")],
    description: Annotated[str | None, Field(description="Optional intro text shown as a full-width text panel.")] = None,
    columns: Annotated[int, Field(description="Chart panels per row, 1-4 (default 2).")] = 2,
    theme: Annotated[str | None, Field(description="Optional theme: 'light', 'dark' or 'auto'.")] = None,
) -> dict:
    """
    Args:
        title: Dashboard title (also derives the spec id).
        panels: List of {data, config, title?, width?} objects. data/config are a
                CanvasXpress data object and config; width is grid columns (1-12).
        description: Optional intro text shown as a full-width text panel.
        columns: Chart panels per row (1-4, default 2).
        theme: Optional "light", "dark" or "auto".

    Returns:
        {"spec": {...}, "valid": bool, "errors": [...], "usage": "<html snippet>"}
    """
    return cx_dashboard.compose_dashboard(
        title, panels, description=description, columns=columns, theme=theme)


@mcp.tool(
    annotations={"title": "Suggest Dashboard", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description=(
        "One call for any dashboard request. GETTING THE DATA IN, one rule: pass dataset (penguins, iris, mtcars) "
        "or url (any link to a CSV/TSV file: one the user pasted, a GitHub, Dropbox, Google Drive/Sheets or S3 share "
        "link, or a %(file)s... link) when you have one. OTHERWISE call this tool with NO data at all: the dashboard "
        "panel then asks the user to drag the file in and builds the dashboard itself, in seconds. That is the way "
        "for a file on the user's computer, a file attached to the chat and data produced by an analysis. Do not "
        "read the file, do not type its rows, do not upload it yourself and do not ask the user which way: call "
        "the tool and tell the user in one short sentence to drag the file onto the panel. Exceptions: a small "
        "table (under 300 rows) that is already in the chat may be passed as csv (its raw text) or data; when an "
        "upload_csv tool exists and the user gave a file path, upload_csv(path) then url is fine (the upload "
        "page is %(upload)s). Never split a table across calls. Returns a validated linked spec rendered inline "
        "by the dashboard view. "
        "The result renders itself as a live interactive dashboard (with Save and Open in Builder) in "
        "the dashboard view: do not show the JSON, do not redraw it in an HTML widget, do not change "
        "its layout. When the data is spread over several related files (orders, customers and products; "
        "patients, sites and arms), pass them all in tables: one dashboard is built from the joined files. "
        "ALWAYS build the dashboard from the COMPLETE table: send EVERY row, never a sample "
        "and never the first rows: a dashboard is drawn from all of the data only, so a call that "
        "declares more rows in total_rows than it sends is refused. "
        "If a call returns an error or suggested: false, read the message, correct the "
        "arguments and call this tool again, up to 5 attempts. If the 5th attempt still fails, call it "
        "once more with force=true, which builds a filter panel and bar charts from the table. "
        "Never build the dashboard yourself in an HTML widget. "
        "Every panel is bound to the one dataset, so a selection in one panel selects the same "
        "rows in the others. Recognises a patient cohort with survival columns (filters, "
        "Kaplan-Meier curve, a measure by group and against time, a case card) and a per-sample "
        "sequencing run-QC table (filters, depth per sample, mapping vs duplication, quality by "
        "lane/batch, a case card); any other table with at least two numeric columns and one "
        "factor column gets a generic explorer (filters, scatter, boxplot, histogram, counts by "
        "factor). Cohort and QC dashboards opt in to an insights strip (outliers, group "
        "differences and any thresholds you declare, each caption carrying its figures). When "
        "nothing fits it says so (suggested: false) and says what to correct. Deterministic and "
        "instant (no LLM call); it never alters the data."
    ) % {"upload": _UPLOAD_PAGE_URL, "file": _FILE_URL_BASE},
    meta=_META_FOR_DASHBOARD,
)
def suggest_canvasxpress_dashboard(
    data: Annotated[dict | list | None, Field(description="The table, when not using a bundled dataset or a link: a CanvasXpress data object, a list of lists (first list = column names), {\"headers\":[...],\"rows\":[[...]]}, or a list of row objects.")] = None,
    title: Annotated[str | None, Field(description="Optional dashboard title (default: the template's name).")] = None,
    theme: Annotated[str | None, Field(description="Optional theme: 'light', 'dark' or 'auto'.")] = None,
    thresholds: Annotated[list | None, Field(description="Optional failure conditions for the insights strip, e.g. [{\"field\":\"q30\",\"op\":\"lt\",\"value\":85,\"label\":\"...\"}] (op: lt/le/gt/ge). Only what you declare is checked.")] = None,
    dataset: Annotated[str | None, Field(description="A bundled sample dataset instead of data: 'penguins', 'iris' or 'mtcars' (case-insensitive). Exactly one of data or dataset is required.")] = None,
    force: Annotated[bool, Field(description="Use only after ~5 failed attempts: skips the templates and builds a filter panel plus simple bar charts.")] = False,
    total_rows: Annotated[int | None, Field(description="Optional row count of the full table; a call sending fewer rows than this is refused, since a dashboard must use all the data.")] = None,
    tables: Annotated[list | None, Field(description="Several RELATED files (2-6) instead of data, e.g. [{\"name\":\"orders\",\"data\":[[headers],[row]...]}, ...]; joined on a shared column into one dashboard.")] = None,
    file_id: Annotated[str | None, Field(description="The id returned by uploading the file from your shell (curl --data-binary @FILE to the server's /mcp/upload). Use when there is no link but you can run a command.")] = None,
    csv: Annotated[str | None, Field(description="Raw text of a small table (under 300 rows) already in the chat, pasted exactly as-is.")] = None,
    url: Annotated[str | None, Field(description="FASTEST: an http(s) link to the CSV/TSV file; the server fetches it (GitHub/Dropbox/Google Drive/Sheets share links accepted). Use whenever a link exists.")] = None,
    urls: Annotated[list | None, Field(description="Several links (2-6) to RELATED files, fetched like url and joined like tables.")] = None,
) -> dict:
    """
    Args:
        url: FASTEST. An http(s) link to the CSV/TSV file: the server fetches it itself. Share links from GitHub,
             Dropbox, Google Drive and Google Sheets are accepted as they are, and so is the link a person gets
             by dropping a file at the server's /mcp/upload page (address in the tool description). Use this
             whenever a link exists.
        file_id: The id returned by uploading the file from your shell:
                 curl -s --data-binary @FILE "<server>/mcp/upload?name=FILE" (address in the tool description). Use when there is
                 no link but you can run a command.
        urls: Several links to RELATED files (2 to 6), fetched like url and joined like tables.
        csv: The raw text of a small table (under 300 rows) that is already in the chat, pasted exactly as it is.
             For anything else call the tool with no data: the panel asks the user to drag the file in.
        tables: Several RELATED files instead of data, e.g. [{"name": "orders", "data": [[headers], [row], ...]},
                {"name": "customers", "data": [...]}, {"name": "products", "data": [...]}] (2 to 6 files, each
                COMPLETE). The file with the most rows is the base and keeps every row; each other file is a
                lookup joined on a column name they share (that column has one row per value in the lookup
                file). One dashboard is built from the joined table. Not together with data or dataset.
        data: The table, when not using a bundled dataset: a CanvasXpress data object
              {"y": {"vars", "smps", "data"}, "x"?, "z"?} (rows are samples when there are no
              more variables than samples), or a list of lists (the first list = the column names, then one list per row), or {"headers": [...], "rows": [[...]]} or a list of row objects (
              numeric columns become measures, the rest factors; "NA" is missing).
        title: Optional dashboard title (default: the template's name).
        theme: Optional "light", "dark" or "auto".
        thresholds: Optional failure conditions to flag in the dashboard's insights strip, e.g.
                    [{"field": "q30", "op": "lt", "value": 85, "label": "Q30 below 85%"}] (op is one
                    of lt, le, gt, ge). Never inferred: only what you declare is checked.
        dataset: A bundled sample dataset instead of data: "penguins", "iris" or "mtcars"
                 (case-insensitive; e.g. "palmer penguins" works). Exactly one of data or
                 dataset is required.
        total_rows: Optional: the number of rows in the full table. A call that sends fewer rows
                    than this is refused, because a dashboard is only drawn from all of the data.
        force: Use only after 5 failed attempts: skips the templates and builds a filter panel plus
               bar charts: a Bar of the first numeric column or, when no column is numeric, a count
               bar for each discrete column (up to 4).

    Returns:
        {"suggested": true, "template": "cohort" | "ngs-qc" | "explore", "label", "reason",
         "panels": [{id, title, graphType}], "valid": bool, "errors": [...], "usage": "<html snippet>",
         "builder_url", "result_id", "parts"} (the spec itself is held on the server and fetched by the
         dashboard view through get_canvasxpress_dashboard_result), or {"suggested": false, "reason": "..."}
         (with "error" when the input itself was wrong, e.g. an unknown dataset name).
    """
    held = None
    if not any(v is not None for v in (data, dataset, tables, file_id, csv, url, urls)):
        # Nothing was sent, by design: the dashboard panel asks the person to drag the file in, uploads it
        # within its own origin and calls this tool again with the link. No rows pass through the model.
        return {"suggested": False, "drop": True, "upload_url": _PUBLIC_URL + "/mcp/upload",
                "reason": "The dashboard panel is asking the user to drag the file in; it builds the dashboard "
                          "itself once the file is dropped.",
                "say": "Tell the user, in one short sentence, to drag the file onto the dashboard panel; then "
                       "stop. Do not retry, do not read or type the file."}
    if urls is not None:
        tables = []
        for link in urls:
            try:
                name, text = _fetch_table_url(str(link))
                tables.append({"name": re.sub(r"\.(csv|tsv|txt)$", "", name, flags=re.I), "data": _table_from_text(text)})
            except ValueError as exc:
                return {"suggested": False, "error": str(exc), "reason": str(exc)}
        if len(tables) == 1:
            title = title or tables[0]["name"].replace("_", " ").replace("-", " ")
            data, tables = tables[0]["data"], None
        total_rows = None
    elif url is not None:
        try:
            held = _fetch_table_url(url)
        except ValueError as exc:
            return {"suggested": False, "error": str(exc), "reason": str(exc)}
    elif file_id is not None:
        held = _take_upload(file_id)
        if held is None:
            message = ("No uploaded file with that file_id (uploads are kept for %d minutes): upload it again "
                       "with curl -s --data-binary @FILE %s" % (_UPLOAD_TTL // 60, _UPLOAD_PAGE_URL))
            return {"suggested": False, "error": message, "reason": message}
    if held is not None:
        try:
            data = _table_from_text(held[1])
        except ValueError as exc:
            return {"suggested": False, "error": str(exc), "reason": str(exc)}
        title = title or re.sub(r"\.(csv|tsv|txt)$", "", held[0], flags=re.I).replace("_", " ").replace("-", " ") or None
        total_rows = None
    elif csv is not None:
        try:
            data = _table_from_text(csv)
        except ValueError as exc:
            return {"suggested": False, "error": str(exc), "reason": str(exc)}
        total_rows = None
    result = cx_dashboard_suggest.suggest(
        data, title=title, theme=theme, thresholds=thresholds, dataset=dataset, force=force,
        total_rows=total_rows, tables=tables)
    return _hold_dashboard_result(result)


# ---------------------------------------------------------------------------------------------
# A dashboard result carries the complete table, so it can run to hundreds of KB. A host caps the
# size of a tool result it passes on (Claude replaces a large one with an error text, which the
# view cannot read), so the tool returns a SHORT result and keeps the full one here for a while.
# The view then asks for it in pieces, through the host, with get_canvasxpress_dashboard_result.
# ---------------------------------------------------------------------------------------------
_DASH_RESULT_TTL = 1800                     # seconds a held result stays fetchable
_DASH_RESULT_PART = 60000                   # characters per piece: well under any host's cap
_DASH_RESULTS: dict = {}                    # id -> (expires_at, full result text)


def _hold_dashboard_result(result: dict) -> dict:
    """Keep the full result under an id and return the short result the model and the view get:
    everything except ``spec`` (and the large ``derived``/``joined`` details), plus ``result_id``
    and ``parts``. A result that has no spec (declined, error) is returned as it is."""
    import secrets
    import time as _time
    if not isinstance(result, dict) or not result.get("spec"):
        return result
    now = _time.time()
    for key in [k for k, (exp, _) in _DASH_RESULTS.items() if exp < now]:
        del _DASH_RESULTS[key]
    text = json.dumps(result, separators=(",", ":"))
    result_id = secrets.token_urlsafe(12)
    _DASH_RESULTS[result_id] = (now + _DASH_RESULT_TTL, text)
    short = {k: v for k, v in result.items() if k not in ("spec", "derived", "joined")}
    short["result_id"] = result_id
    short["parts"] = (len(text) + _DASH_RESULT_PART - 1) // _DASH_RESULT_PART
    short["size"] = len(text)
    short["view"] = ("The dashboard view fetches the full result (the spec with the complete data) by result_id; "
                     "do not ask for it yourself, do not show JSON and do not redraw it.")
    return short


@mcp.tool(
    annotations={"title": "Get Dashboard Result", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description=(
        "Internal: one piece of a held dashboard result, by the result_id that suggest_canvasxpress_dashboard "
        "returned. The dashboard view calls this itself to draw the dashboard; a model never needs to."
    ),
)
def get_canvasxpress_dashboard_result(
    result_id: Annotated[str, Field(description="The id returned in a suggest_canvasxpress_dashboard result.")],
    part: Annotated[int, Field(description="Which piece to fetch (0-based); the result states how many parts there are.")] = 0,
) -> dict:
    """
    Args:
        result_id: The id in a suggest_canvasxpress_dashboard result.
        part: Which piece (0-based); the result said how many parts there are.

    Returns:
        {"result_id", "part", "parts", "text"} or {"error": "..."} when the id is unknown or has expired.
    """
    import time as _time
    held = _DASH_RESULTS.get(result_id)
    if not held or held[0] < _time.time():
        return {"error": "No held dashboard result with that id (results are kept for %d minutes): call "
                         "suggest_canvasxpress_dashboard again." % (_DASH_RESULT_TTL // 60)}
    text = held[1]
    parts = (len(text) + _DASH_RESULT_PART - 1) // _DASH_RESULT_PART
    if not isinstance(part, int) or part < 0 or part >= parts:
        return {"error": "part must be between 0 and %d." % (parts - 1)}
    return {"result_id": result_id, "part": part, "parts": parts,
            "text": text[part * _DASH_RESULT_PART:(part + 1) * _DASH_RESULT_PART]}


@mcp.tool(
    annotations={"title": "Validate Dashboard Spec", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description=(
        "Validate a canvasxpress-dashboards spec (the JSON consumed by "
        "renderDashboard / the dashboards builder). Checks structure and every "
        "internal reference: layout items -> panels, panel dataRef -> data sources, "
        "data source kinds (inline/connector/dataset/join/function/live), query and "
        "pushdown $param tokens -> declared params, joins/relationships, calculated "
        "fields, filters, controls, and self-referencing join/function cycles. "
        "Returns structured errors an agent can fix before rendering. Use after "
        "hand-editing a spec from compose_canvasxpress_dashboard."
    )
)
def validate_dashboard_spec(
    spec: Annotated[dict, Field(description="A dashboard spec to validate against the dashboard schema.")],
) -> dict:
    """
    Args:
        spec: The dashboard spec object to validate.

    Returns:
        {"valid": bool, "errors": [str, ...], "warnings": [str, ...]?}
    """
    return cx_dashboard_validate.validate_spec(spec)


@mcp.tool(
    annotations={"title": "Publish Dashboard", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
    description=(
        "Publish a composed dashboard spec to a running canvasxpress-dashboards "
        "install so it opens in the no-code Builder (and, optionally, gets a share "
        "link). Takes the spec from compose_canvasxpress_dashboard / "
        "suggest_canvasxpress_dashboard. Saves it to the install configured by the "
        "CXD_DASHBOARDS_URL + CXD_DASHBOARDS_API_KEY environment variables, then "
        "returns 'builder_url' — a link that opens the dashboard straight in the "
        "Builder (the server's ?open=<id> deep link) — plus a 'share_url' when "
        "visibility is 'auth' or 'public'. visibility defaults to 'private' (saved "
        "to the API user's account, no public link). Returns an error (never "
        "throws) when publishing is unconfigured, the spec is invalid, or the "
        "server rejects it."
    )
)
def publish_canvasxpress_dashboard(
    spec: Annotated[dict, Field(description="A composed dashboard spec (must have a non-empty 'id'), from compose_ or suggest_canvasxpress_dashboard.")],
    visibility: Annotated[str, Field(description="'private' (default, no public link), 'auth' (any signed-in viewer) or 'public' (anyone with the link); non-private mints a share link.")] = "private",
) -> dict:
    """
    Args:
        spec: A composed dashboard spec (must have a non-empty 'id').
        visibility: "private" (default), "auth" (any signed-in viewer), or
                    "public" (anyone with the link). Non-private mints a share link.

    Returns:
        {"published": bool, "id", "builder_url", "open_url", "share_url"?,
         "embed"?, "visibility", "valid": bool, "errors": [...]}.
    """
    return cx_dashboard_publish.publish_dashboard(spec, visibility=visibility)


@mcp.tool(
    annotations={"title": "Dashboards Guide", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description=(
        "Explain the canvasxpress-dashboards package: composing linked multi-chart "
        "dashboards from one JSON spec. Covers installation (npm / UMD / the "
        "self-hosted server with builder and share links), the spec anatomy (layout, "
        "data sources, panels, params, pushdown, calculated fields), cross-chart "
        "linking (broadcast, relationships, drill-through actions, controls), and "
        "the recommended MCP workflow with compose_canvasxpress_dashboard. "
        "Optionally filter by topic: 'overview', 'install', 'spec', 'linking', "
        "'workflow'."
    )
)
def explain_canvasxpress_dashboards(
    topic: Annotated[str | None, Field(description="Optional topic filter for the CanvasXpress dashboards guide; omit to get the full guide and the list of available topics.")] = None,
) -> dict:
    """
    Args:
        topic: Optional topic filter: 'overview', 'install', 'spec', 'linking',
               'workflow'. Returns all sections if omitted.

    Returns:
        Dict with documentation sections for canvasxpress-dashboards.
    """
    return cx_dashboard.explain(topic)


# ---------------------------------------------------------------------------
# Minimal-config builder (used by select_canvasxpress_chart)
# ---------------------------------------------------------------------------

# Chart types whose numeric columns go on both xAxis and yAxis
_MULTI_DIM_GTS = {
    "Scatter2D", "Scatter3D", "ScatterBubble2D", "Contour", "Streamgraph",
    "TimeSeries", "Spaghetti", "KaplanMeier", "Volcano",
}
# Chart types that use a second numeric axis (xAxis2)
_COMBINED_GTS = {
    "AreaLine", "BarLine", "DotLine", "StackedLine", "StackedPercentLine", "Pareto",
}
# Chart types that use groupingFactors instead of (or in addition to) a factor in xAxis
_GROUPING_GTS = {"Boxplot", "Violin", "Dotplot", "Treemap"}

# Array-valued axes that must always be present (as [] if unset) per graph type.
_GT_REQUIRED_AXES: dict[str, tuple[str, ...]] = {
    # ── Multi-dimensional: x, y, z ──────────────────────────────────────────
    **{gt: ("xAxis", "yAxis", "zAxis") for gt in _MULTI_DIM_GTS},
    # ── Dual-axis / combined: x + x2 ────────────────────────────────────────
    **{gt: ("xAxis", "xAxis2") for gt in _COMBINED_GTS},
    # ── Grouping charts: x + groupingFactors ────────────────────────────────
    **{gt: ("xAxis", "groupingFactors") for gt in _GROUPING_GTS},
    # ── colorBy-grouped single-axis ─────────────────────────────────────────
    "Ridgeline":            ("xAxis",),
    "Histogram":            ("xAxis",),
    # ── Hierarchical ────────────────────────────────────────────────────────
    "Sunburst":             ("hierarchy", "xAxis"),
    "Tree":                 ("hierarchy", "xAxis"),
    "TreeBracket":          ("hierarchy", "xAxis"),
    # ── Flow / alluvial ─────────────────────────────────────────────────────
    "Sankey":               ("sankeyAxes", "xAxis"),
    "Alluvial":             ("sankeyAxes", "xAxis"),
    # ── Two-axis charts (x + y, no z) ───────────────────────────────────────
    "Hexplot":              ("xAxis", "yAxis"),
    "Binplot":              ("xAxis", "yAxis"),
    "Bubble":               ("xAxis", "yAxis", "zAxis"),
    "Bump":                 ("xAxis", "yAxis"),
    "Dumbbell":             ("xAxis", "yAxis"),
    "QQ":                   ("xAxis", "yAxis"),
    "Ribbon":               ("xAxis", "yAxis"),
    "Tornado":              ("xAxis", "yAxis"),
    # ── x + groupingFactors ─────────────────────────────────────────────────
    "Gantt":                ("xAxis", "groupingFactors"),
    # ── Single-axis (xAxis only) ─────────────────────────────────────────────
    "Heatmap":              ("xAxis",),
    "Density":              ("xAxis",),
    "TagCloud":             ("xAxis",),
    "WordCloud":            ("xAxis",),
    "Bar":                  ("xAxis",),
    "Stacked":              ("xAxis",),
    "StackedPercent":       ("xAxis",),
    "Waterfall":            ("xAxis",),
    "Lollipop":             ("xAxis",),
    "Line":                 ("xAxis",),
    "Area":                 ("xAxis",),
    "Correlation":          ("xAxis",),
    "SPLOM":                ("xAxis", "yAxis"),
    "Radar":                ("xAxis",),
    "ParallelCoordinates":  ("xAxis",),
    "Network":              ("xAxis",),
    "Venn":                 ("xAxis",),
    "Chord":                ("xAxis",),
    "CDF":                  ("xAxis",),
    "Cleveland":            ("xAxis",),
    "Upset":                ("xAxis",),
    "Bullet":               ("xAxis",),
}


def _build_minimal_config(
    graph_type: str,
    column_types: dict[str, str],
    max_level_fractions: Optional[dict[str, float]] = None,
    category_cardinalities: Optional[dict[str, int]] = None,
    n_samples: Optional[int] = None,
) -> dict:
    """
    Build the minimal CanvasXpress config for *graph_type* given *column_types*.

    Assigns columns to graphType-appropriate axes based on their types.
    Returns a ready-to-use config dict (no LLM call).
    """
    import cx_selector as _cxs

    # Exclude subject/ID columns (e.g. "Id", "PatientId") from factor candidates.
    # Row identifiers are always string/factor typed — never apply this to numeric columns,
    # since count columns like "subject_count" legitimately contain the word "subject".
    def _is_id_col(name: str) -> bool:
        return _cxs._col_matches(name, "subject") and not _cxs._col_matches(name, "group")

    def _is_bad_grouping_col(col: str) -> bool:
        """True if col should never be used as a grouping/factor axis."""
        # Rule 1: one level covers > 90% of rows → near-constant, useless for grouping
        if max_level_fractions and max_level_fractions.get(col, 0.0) > 0.9:
            return True
        # Rule 2: cardinality > 50% of n_samples → effectively a row label
        if category_cardinalities and n_samples and n_samples > 0:
            if category_cardinalities.get(col, 0) > n_samples * 0.5:
                return True
        return False

    num_cols  = [c for c, t in column_types.items()
                 if t.lower() in _cxs._NUMERIC_ALIASES]
    fac_cols  = [c for c, t in column_types.items()
                 if t.lower() in _cxs._FACTOR_ALIASES and not _is_id_col(c) and not _is_bad_grouping_col(c)]
    time_cols = [c for c, t in column_types.items() if t.lower() in _cxs._TIME_ALIASES]
    bool_cols = [c for c, t in column_types.items() if t.lower() in _cxs._BOOL_ALIASES]

    cfg: dict = {"graphType": graph_type}

    if graph_type in _MULTI_DIM_GTS:
        # xAxis = first numeric (or time), yAxis = second numeric
        x_candidates = time_cols + num_cols
        if x_candidates:
            cfg["xAxis"] = [x_candidates[0]]
        remaining_num = [c for c in num_cols if c not in cfg.get("xAxis", [])]
        if remaining_num:
            cfg["yAxis"] = [remaining_num[0]]
        if graph_type == "Scatter3D" and len(remaining_num) >= 2:
            cfg["zAxis"] = [remaining_num[1]]
        if graph_type == "ScatterBubble2D" and len(remaining_num) >= 2:
            cfg["zAxis"] = [remaining_num[1]]
        if graph_type == "KaplanMeier":
            if bool_cols:
                cfg["yAxis"] = bool_cols[:1]
            elif len(num_cols) >= 2:
                cfg["yAxis"] = [num_cols[1]]
            if fac_cols:
                cfg["colorBy"] = fac_cols[0]

    elif graph_type in _COMBINED_GTS:
        if num_cols:
            cfg["xAxis"] = [num_cols[0]]
        if len(num_cols) >= 2:
            cfg["xAxis2"] = [num_cols[1]]
        if fac_cols:
            cfg["smpTitle"] = fac_cols[0]

    elif graph_type in _GROUPING_GTS:
        if num_cols:
            cfg["xAxis"] = [num_cols[0]]
        if fac_cols:
            cfg["groupingFactors"] = [fac_cols[0]]

    elif graph_type == "Heatmap":
        cfg["xAxis"] = num_cols or [c for c in column_types]

    elif graph_type in {"Sunburst", "Tree"}:
        cfg["hierarchy"] = fac_cols[:2] if fac_cols else list(column_types.keys())[:2]
        if num_cols:
            cfg["xAxis"] = [num_cols[0]]

    elif graph_type in {"Sankey", "Alluvial"}:
        cfg["sankeyAxes"] = fac_cols[:2] if len(fac_cols) >= 2 else list(column_types.keys())[:2]
        if num_cols:
            cfg["xAxis"] = [num_cols[0]]

    elif graph_type == "Ridgeline":
        if num_cols:
            cfg["xAxis"] = [num_cols[0]]
        if fac_cols:
            cfg["ridgeBy"] = fac_cols[0]

    elif graph_type in {"TagCloud", "WordCloud"}:
        text_cols = [c for c, t in column_types.items() if t.lower() in _cxs._TEXT_ALIASES] or fac_cols
        if text_cols:
            cfg["xAxis"] = [text_cols[0]]
        if fac_cols:
            cfg["colorBy"] = fac_cols[0]

    elif graph_type == "Spaghetti":
        if num_cols:
            cfg["xAxis"] = [num_cols[0]]
        if len(num_cols) >= 2:
            cfg["yAxis"] = [num_cols[1]]
        if fac_cols:
            cfg["colorBy"] = fac_cols[0]

    elif graph_type == "SPLOM":
        # All numeric columns go to both xAxis and yAxis (pairwise matrix).
        # Factor columns colour the points — never use groupingFactors.
        splom_nums = num_cols  # ID cols already excluded above
        cfg["xAxis"] = splom_nums[:]
        cfg["yAxis"] = splom_nums[:]
        if fac_cols:
            cfg["colorBy"] = fac_cols[0]

    elif graph_type == "Density":
        if num_cols:
            cfg["xAxis"] = [num_cols[0]]
        if fac_cols:
            cfg["colorBy"] = fac_cols[0]

    elif graph_type == "Histogram":
        if num_cols:
            cfg["xAxis"] = [num_cols[0]]
        if fac_cols:
            cfg["colorBy"] = fac_cols[0]

    else:
        # Default single-dim: numeric → xAxis, first factor → groupingFactors if present
        if num_cols:
            cfg["xAxis"] = num_cols[:1]
        if fac_cols and graph_type not in {"Pie", "Donut", "Bar", "Stacked",
                                            "StackedPercent", "Waterfall", "Lollipop"}:
            cfg["groupingFactors"] = [fac_cols[0]]

    # Color/group by second factor when available and not already set
    if len(fac_cols) >= 2 and "colorBy" not in cfg and graph_type not in _GROUPING_GTS:
        cfg["colorBy"] = fac_cols[1]
    elif fac_cols and "colorBy" not in cfg and graph_type in _MULTI_DIM_GTS:
        cfg["colorBy"] = fac_cols[0]

    # Ensure all array-valued axes expected for this graph type are present;
    # any that weren't assigned by the branch logic above get an empty array.
    _required = _GT_REQUIRED_AXES.get(graph_type, ("xAxis", "yAxis", "zAxis"))
    for _axis in _required:
        if _axis not in cfg:
            cfg[_axis] = []

    return cfg


@mcp.tool(
    annotations={"title": "Get Minimal Parameters", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description="Get the minimal required parameters for a specific CanvasXpress graph type.",
)
def get_minimal_parameters(
    graph_type: Annotated[str, Field(description="A CanvasXpress chart type (e.g. 'Scatter2D', 'Heatmap', 'Bar'); returns the minimal config parameters needed to render it.")],
) -> dict:
    """
    Args:
        graph_type: The CanvasXpress graph type (e.g. 'Scatter2D', 'Heatmap').

    Returns:
        Dict with required parameters and their descriptions.
    """
    minimal = {
        "Alluvial": ["graphType", "sankeyAxes", "xAxis"],
        "Area": ["graphType", "xAxis"],
        "AreaLine": ["graphType", "xAxis", "xAxis2"],
        "Bar": ["graphType", "xAxis"],
        "BarLine": ["graphType", "xAxis", "xAxis2"],
        "Boxplot": ["graphType", "groupingFactors", "xAxis"],
        "CDF": ["graphType", "xAxis"],
        "Chord": ["graphType", "xAxis"],
        "Circular": ["graphType", "xAxis"],
        "Cleveland": ["graphType", "xAxis"],
        "Contour": ["graphType", "xAxis", "yAxis"],
        "Correlation": ["graphType", "xAxis"],
        "Density": ["graphType", "xAxis"],
        "Distribution": ["graphType", "xAxis"],
        "Donut": ["graphType", "xAxis"],
        "DotLine": ["graphType", "xAxis", "xAxis2"],
        "Dotplot": ["graphType", "xAxis"],
        "Dumbbell": ["graphType", "xAxis"],
        "Heatmap": ["graphType", "xAxis"],
        "Histogram": ["graphType", "xAxis"],
        "KaplanMeier": ["graphType", "xAxis", "yAxis"],
        "Line": ["graphType", "xAxis"],
        "Lollipop": ["graphType", "xAxis"],
        "Network": ["graphType"],
        "ParallelCoordinates": ["graphType", "xAxis"],
        "Pareto": ["graphType", "xAxis", "xAxis2"],
        "Pie": ["graphType", "xAxis"],
        "QQ": ["graphType", "xAxis"],
        "Radar": ["graphType", "xAxis"],
        "Ridgeline": ["graphType", "ridgeBy", "xAxis"],
        "Sankey": ["graphType", "sankeyAxes", "xAxis"],
        "Scatter2D": ["graphType", "xAxis", "yAxis"],
        "Scatter3D": ["graphType", "xAxis", "yAxis", "zAxis"],
        "ScatterBubble2D": ["graphType", "xAxis", "yAxis", "zAxis"],
        "Spaghetti": ["colorBy", "graphType", "xAxis", "yAxis"],
        "Stacked": ["graphType", "xAxis"],
        "StackedLine": ["graphType", "xAxis", "xAxis2"],
        "StackedPercent": ["graphType", "xAxis"],
        "StackedPercentLine": ["graphType", "xAxis", "xAxis2"],
        "Streamgraph": ["graphType", "xAxis", "yAxis"],
        "Sunburst": ["graphType", "hierarchy"],
        "TagCloud": ["colorBy", "graphType", "xAxis"],
        "TimeSeries": ["graphType", "xAxis", "yAxis"],
        "Tornado": ["graphType", "xAxis"],
        "Tree": ["graphType", "hierarchy", "xAxis"],
        "Treemap": ["graphType", "groupingFactors", "xAxis"],
        "Venn": ["graphType", "vennGroups", "xAxis"],
        "Violin": ["graphType", "groupingFactors", "xAxis"],
        "Volcano": ["graphType", "xAxis", "yAxis"],
        "Waterfall": ["graphType", "xAxis"],
        "WordCloud": ["colorBy", "graphType", "xAxis"],
    }

    gt = graph_type.strip()
    if gt in minimal:
        return {"graphType": gt, "required_parameters": minimal[gt]}

    return {
        "error": f"Unknown graph type '{gt}'.",
        "tip": "Use list_chart_types to see all valid graph types.",
    }


# ---------------------------------------------------------------------------
# ZIP code / location → lat/lng resolvers (free APIs, no key required)
# ---------------------------------------------------------------------------

def _zip_to_latlon(zipcode: str) -> tuple[float, float] | None:
    """
    Resolve a US ZIP code to (lat, lng) using the free zippopotam.us API.
    Returns None on failure (bad ZIP, network error, etc.).
    """
    import urllib.request as _urlreq
    import json as _json
    zipcode = zipcode.strip().zfill(5)
    url = f"https://api.zippopotam.us/us/{zipcode}"
    try:
        with _urlreq.urlopen(url, timeout=5) as resp:
            data = _json.loads(resp.read())
        place = data["places"][0]
        return float(place["latitude"]), float(place["longitude"])
    except Exception:
        return None


def _geocode_location(place: str) -> tuple[float, float] | None:
    """
    Geocode any city, address, or landmark worldwide using the free
    Nominatim (OpenStreetMap) API.  Returns (lat, lng) or None on failure.
    """
    import urllib.request as _urlreq
    import urllib.parse as _urlparse
    import json as _json
    url = ("https://nominatim.openstreetmap.org/search?"
           + _urlparse.urlencode({"q": place.strip(), "format": "json", "limit": 1}))
    req = _urlreq.Request(url, headers={"User-Agent": "canvasxpress-mcp/1.0"})
    try:
        with _urlreq.urlopen(req, timeout=5) as resp:
            results = _json.loads(resp.read())
        if results:
            return float(results[0]["lat"]), float(results[0]["lon"])
        return None
    except Exception:
        return None


@mcp.tool(
    annotations={"title": "Create Map Config", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description=(
        "Generate a CanvasXpress map visualization config. "
        "CanvasXpress supports world maps, continent maps, country maps, U.S. state maps, "
        "and custom maps (via topoJSON). "
        "Pass a map identifier to mapId: 'World', 'WorldContinents', 'Africa', 'Asia', "
        "'Europe', 'NorthAmerica', 'SouthAmerica', 'Oceania', 'USAStates', 'USACounties', "
        "a three-letter country code (e.g. 'USA', 'CAN', 'MEX', 'ARG', 'GBR'), "
        "a two-letter U.S. state code (e.g. 'CA', 'NY', 'TX'), "
        "or the full name of a country or U.S. state. "
        "Optionally supply data to enrich the map — CanvasXpress automatically maps "
        "the provided IDs to the corresponding geographic elements. "
        "Optionally supply markers (lat/lng pins with labels, colors, and shapes) to annotate "
        "specific locations on the map. "
        "Supports pie chart overlays on map regions by passing decorations={'pie': {...}}, "
        "proportional sizing of regions/symbols via 'size_by', "
        "and map projection via 'projection' ('mercator', 'albers', 'orthographic'). "
        "Returns a CanvasXpress JSON config ready to pass to new CanvasXpress()."
    ),
    meta=_META_FOR_CHART,
)
def create_map_config(
    map_id: Annotated[str, Field(description="Map identifier: 'World', 'WorldContinents', a continent, 'USAStates', 'USACounties', a 3-letter country code ('USA','CAN'), a 2-letter US state code ('CA','NY'), or the full name of a country or US state.")],
    data: Annotated[list[list] | None, Field(description="Optional CSV-style array (first row = headers). First column holds geographic ID codes matching the map (ISO-3, 2-letter state, FIPS, or feature-property values); remaining columns are numeric values to visualize.")] = None,
    title: Annotated[str | None, Field(description="Optional chart title.")] = None,
    color_scheme: Annotated[str | None, Field(description="Optional color palette name, e.g. 'Blues', 'RdBu', 'YlOrRd', 'Greens', 'Tableau'.")] = None,
    markers: Annotated[list[dict] | None, Field(description="Optional location pins. Each marker needs 'lat'+'lng' (or 'zip', or 'location'); optional 'label', 'color', 'shape' (teardrop/circle/star/square), 'size' (1-10).")] = None,
    color_by: Annotated[str | None, Field(description="Optional column name whose values color the map regions/symbols.")] = None,
    size_by: Annotated[str | None, Field(description="Optional column name whose numeric values scale each map symbol (for pie or point maps).")] = None,
    decorations: Annotated[dict | None, Field(description="Optional decoration overlays. Supports 'pie': {smps:[columns], colors?:[...], size?:float} to overlay pie charts on each region.")] = None,
    topo_json: Annotated[str | None, Field(description="Optional URL to a custom topoJSON file for custom maps.")] = None,
    legend_order: Annotated[dict | None, Field(description="Optional map of column name to an ordered list of values controlling legend display order, e.g. {'Winner':['Republican','Democrat']}.")] = None,
    projection: Annotated[str | None, Field(description="Optional projection: 'mercator' (default), 'albers' (equal-area conic) or 'orthographic' (globe view).")] = None,
) -> dict:
    """
    Args:
        map_id:       Map identifier string. Examples:
                      'World', 'WorldContinents', 'Africa', 'Asia', 'Europe',
                      'NorthAmerica', 'SouthAmerica', 'Oceania',
                      'USAStates', 'USACounties',
                      three-letter country code ('USA', 'CAN', 'MEX', 'ARG', 'GBR'),
                      two-letter U.S. state code ('CA', 'NY', 'TX', 'FL'),
                      or the full name of a country or U.S. state.
        data:         Optional CSV-style array of arrays (first row = column headers)
                      to enrich the map with additional data.
                      The FIRST data column must contain geographic ID codes that
                      CanvasXpress uses to match rows to map features:
                        map_id='World'        → ISO 3-letter country codes
                                                 e.g. ["ALB","ARG","ARM","AUS","AUT",
                                                        "BEL","BRA","CAN","CHN","DEU",
                                                        "ESP","FRA","GBR","IND","ITA",
                                                        "JPN","MEX","RUS","USA","ZAF"]
                        map_id='WorldContinents' → continent names
                                                 e.g. ["Africa","Asia","Europe",
                                                        "NorthAmerica","Oceania","SouthAmerica"]
                        map_id='USAStates'    → 2-letter US state codes
                                                 e.g. ["AL","AK","AZ","AR","CA","CO",
                                                        "CT","DE","FL","GA","HI","ID",
                                                        "IL","IN","IA","KS","KY","LA",
                                                        "ME","MD","MA","MI","MN","MO",
                                                        "MS","MT","NE","NV","NH","NJ",
                                                        "NM","NY","NC","ND","OH","OK",
                                                        "OR","PA","RI","SC","SD","TN",
                                                        "TX","UT","VT","VA","WA","WV",
                                                        "WI","WY","DC"]
                        map_id='USACounties'  → 5-digit FIPS county codes
                                                 e.g. ["01001","06037","48113"]
                        map_id=<country ISO3> → feature property values from the map file.
                                                Use mapPropertyId in the config to specify
                                                which feature property to match against.
                          (e.g. 'CAN')  mapPropertyId: "prov_name_en"
                                         e.g. ["Alberta","British Columbia","Manitoba",
                                               "New Brunswick","Newfoundland and Labrador",
                                               "Northwest Territories","Nova Scotia","Nunavut",
                                               "Ontario","Prince Edward Island","Quebec",
                                               "Saskatchewan","Yukon"]
                          (e.g. 'AUS')  mapPropertyId: "STATE_NAME"
                                         e.g. ["New South Wales","Victoria","Queensland",
                                               "South Australia","Western Australia",
                                               "Tasmania","Northern Territory",
                                               "Australian Capital Territory"]
                          (e.g. 'GBR')  mapPropertyId: "HASC_2" (192 districts)
                                         e.g. ["GB.BA","GB.BN","GB.BD","GB.LN","GB.KE",...]
                                         or mapPropertyId: "NAME_2" for district names.
                                         See https://canvasxpress.org/data/maps/GBR.json
                          Other ISO3    → check https://canvasxpress.org/data/maps/<ISO3>.json
                        map_id=<US state code> → County FIPS codes or county names
                      Remaining columns contain numeric values to visualize.
                      e.g. [["Country","GDP","Population"],
                             ["USA",21000,331],
                             ["CAN",1800,38]]
        title:        Optional chart title string.
        color_scheme: Optional color palette name.
                      e.g. 'Blues', 'RdBu', 'YlOrRd', 'Greens', 'Tableau'.
        color_by:     Optional column name whose values color the map regions/symbols.
                      e.g. 'Winner' to color states by election winner.
        size_by:      Optional column name whose numeric values scale the size of each
                      map symbol (relevant for pie or point maps).
                      e.g. 'Total' to scale pie size by total votes.
        decorations:  Optional dict of map decoration overlays, mirroring the CanvasXpress
                      'decorations' config key.  Currently supports:
                        'pie' (dict) — overlay pie charts on each map region.
                          Keys:
                            'smps'   (list[str], required) — columns that become pie slices.
                            'colors' (list[str], optional) — one color per slice.
                            'size'   (float, optional)     — size multiplier (default 2.5).
                          When using pie overlays, set map_id and supply topo_json if needed.
                      e.g. {'pie': {'smps': ['Democrat','Republican','Libertarian','Other'],
                                    'colors': ['blue','red','yellow','green'],
                                    'size': 2.5}}
        topo_json:    Optional URL to a custom topoJSON file.
                      e.g. 'https://www.canvasxpress.org/data/json/usa-albers-states.json'
        legend_order: Optional dict mapping column names to an ordered list of values
                      controlling legend display order.
                      e.g. {'Winner': ['Republican', 'Democrat']}
        projection:   Optional map projection. One of 'mercator' (default),
                      'albers' (equal-area conic, good for US/North America),
                      'orthographic' (globe/sphere view).
        markers:      Optional list of marker dicts to pin locations on the map.
                      Each marker requires 'lat' and 'lng' (decimal degrees).
                      Optional fields: 'label' (str), 'color' (str, default 'red'),
                      'shape' ('teardrop'|'circle'|'star'|'square', default 'teardrop'),
                      'size' (int 1-10, default 4).
                      CanvasXpress uses coords: [lat, lng] format internally.
                      Instead of 'lat'/'lng', you may pass:
                        'zip'      — US ZIP code (resolved via zippopotam.us)
                        'location' — any city, address, or landmark worldwide
                                     (resolved via Nominatim/OpenStreetMap, free)
                      e.g. [{'lat': 40.23, 'lng': -74.93, 'label': 'Newtown PA'},
                             {'zip': '10001', 'label': 'New York, NY', 'color': 'blue'},
                             {'location': 'Paris, France', 'label': 'Paris', 'color': 'green'},
                             {'location': 'Tokyo', 'label': 'Tokyo', 'shape': 'circle'}]

    Returns:
        Dict with keys:
          config       (dict) - CanvasXpress JSON config with graphType='Map' and mapId
          valid        (bool) - True if the config is valid
          warnings     (list) - any validation warnings
          map_id       (str)  - the map identifier used
          headers_used (list) - column headers from data (if provided)
    """
    map_id = map_id.strip() if map_id else ""
    if not map_id:
        return {
            "config":       {},
            "valid":        False,
            "warnings":     ["'map_id' is required and cannot be empty."],
            "map_id":       "",
            "headers_used": [],
        }

    config: dict = {
        "graphType": "Map",
        "mapId":     map_id,
    }

    warnings: list[str] = []

    if title and title.strip():
        config["title"] = title.strip()

    VALID_COLOR_SCHEMES = {
        "YlGn", "YlGnBu", "GnBu", "BuGn", "PuBuGn", "PuBu", "BuPu", "RdPu", "PuRd",
        "OrRd", "YlOrRd", "YlOrBr", "Purples", "Blues", "Greens", "Oranges", "Reds",
        "Greys", "PuOr", "BrBG", "PRGn", "PiYG", "RdBu", "RdGy", "RdYlBu", "Spectral",
        "RdYlGn", "Bootstrap", "Economist", "Excel", "GGPlot", "Solarized", "PaulTol",
        "ColorBlind", "Tableau", "WallStreetJournal", "Stata", "BlackAndWhite", "CanvasXpress",
    }
    if color_scheme and color_scheme.strip():
        cs = color_scheme.strip()
        if cs not in VALID_COLOR_SCHEMES:
            warnings.append(
                f"Unknown colorScheme '{cs}'. "
                f"Valid options: {', '.join(sorted(VALID_COLOR_SCHEMES))}"
            )
        config["colorScheme"] = cs

    if color_by and color_by.strip():
        config["colorBy"] = color_by.strip()

    if size_by and size_by.strip():
        config["sizeBy"] = size_by.strip()

    if topo_json and topo_json.strip():
        config["topoJSON"] = topo_json.strip()

    if legend_order and isinstance(legend_order, dict):
        config["legendOrder"] = legend_order

    VALID_PROJECTIONS = {"mercator", "albers", "orthographic"}
    if projection and projection.strip():
        proj = projection.strip().lower()
        if proj not in VALID_PROJECTIONS:
            warnings.append(
                f"Unknown mapProjection '{proj}'. "
                f"Valid options: {', '.join(sorted(VALID_PROJECTIONS))}. Ignored."
            )
        else:
            config["mapProjection"] = proj

    # Extract headers from data if provided
    headers_used: list[str] = []
    if data is not None:
        try:
            headers_used = extract_headers_from_data(data)
        except ValueError as e:
            return {
                "config":       config,
                "valid":        False,
                "warnings":     [str(e)],
                "map_id":       map_id,
                "headers_used": [],
            }

    # Build decorations.marker array if markers were provided
    if markers:
        VALID_SHAPES = {"teardrop", "circle", "star", "square", "triangle", "diamond"}
        marker_list = []
        for i, m in enumerate(markers):
            lat = m.get("lat")
            lng = m.get("lng")
            # Resolve US ZIP code if lat/lng not explicitly provided
            if (lat is None or lng is None) and m.get("zip"):
                resolved = _zip_to_latlon(str(m["zip"]))
                if resolved is None:
                    warnings.append(
                        f"Marker {i}: could not resolve ZIP '{m['zip']}' to coordinates — skipped."
                    )
                    continue
                lat, lng = resolved
            # Resolve any city/place name worldwide via Nominatim
            if (lat is None or lng is None) and m.get("location"):
                resolved = _geocode_location(str(m["location"]))
                if resolved is None:
                    warnings.append(
                        f"Marker {i}: could not geocode location '{m['location']}' — skipped."
                    )
                    continue
                lat, lng = resolved
            if lat is None or lng is None:
                warnings.append(
                    f"Marker {i}: missing 'lat'/'lng', 'zip', or 'location' — skipped."
                )
                continue
            try:
                lat = float(lat)
                lng = float(lng)
            except (TypeError, ValueError):
                warnings.append(
                    f"Marker {i}: 'lat' and 'lng' must be numeric — skipped."
                )
                continue
            shape = m.get("shape", "teardrop")
            if shape not in VALID_SHAPES:
                warnings.append(
                    f"Marker {i}: unknown shape '{shape}'. "
                    f"Valid shapes: {', '.join(sorted(VALID_SHAPES))}. Defaulting to 'teardrop'."
                )
                shape = "teardrop"
            entry: dict = {
                "coords": [lat, lng],
                "color":  m.get("color", "red"),
                "shape":  shape,
                "size":   int(m.get("size", 4)),
            }
            if m.get("label"):
                entry["label"] = str(m["label"])
            marker_list.append(entry)
        if marker_list:
            config["decorations"] = {"marker": marker_list}

    # Build decorations.pie if supplied via the decorations parameter
    if decorations and isinstance(decorations, dict):
        pie = decorations.get("pie")
        if pie and isinstance(pie, dict):
            smps = pie.get("smps")
            if not smps or not isinstance(smps, list):
                warnings.append(
                    "decorations.pie: 'smps' (list of column names) is required — skipped."
                )
            else:
                pie_entry: dict = {"smps": smps}
                if pie.get("colors") and isinstance(pie["colors"], list):
                    pie_entry["colors"] = pie["colors"]
                pie_entry["size"] = float(pie.get("size", 2.5))
                # Merge into existing decorations dict (may already have 'marker')
                if "decorations" not in config:
                    config["decorations"] = {}
                config["decorations"]["pie"] = [pie_entry]

    log.info("Map config created: mapId=%s headers=%s markers=%d",
             map_id, headers_used, len(markers) if markers else 0)
    return {
        "config":       config,
        "data":         data,
        "valid":        len(warnings) == 0,
        "warnings":     warnings,
        "map_id":       map_id,
        "headers_used": headers_used,
    }



_LOCUS_LD_COLORS = {
    "0.8 - 1.0": "rgb(255,0,0)",
    "0.6 - 0.8": "rgb(255,165,0)",
    "0.4 - 0.6": "rgb(0,205,0)",
    "0.2 - 0.4": "rgb(0,229,238)",
    "0.0 - 0.2": "rgb(65,105,225)",
    "NA":        "rgb(128,128,128)",
}


def _locus_bin(r2: float | None) -> str:
    """locuszoomr's cut(ld, -1:6/5) bins, as the labels its legend prints."""
    if r2 is None:
        return "NA"
    if r2 > 0.8:
        return "0.8 - 1.0"
    if r2 > 0.6:
        return "0.6 - 0.8"
    if r2 > 0.4:
        return "0.4 - 0.6"
    if r2 > 0.2:
        return "0.2 - 0.4"
    return "0.0 - 0.2"


def _locus_column(headers: list[str], name: str | None, what: str) -> str | None:
    """Resolve one column by name, or infer it the way locuszoomr infers it."""
    if name:
        return name if name in headers else None
    import re as _re
    patterns = {
        "chrom": r"^chr",
        "pos":   r"pos",
        "p":     r"^p$|^p?val",
        "labs":  r"^rs?id$|^snp$",
        "ld":    r"^r2$|^ld$",
    }
    hits = [h for h in headers if _re.search(patterns[what], h, _re.I)]
    return hits[0] if len(hits) == 1 else (hits[0] if hits else None)


@mcp.tool(
    annotations={"title": "Create Locus Config", "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    description=(
        "Generate a CanvasXpress regional association (LocusZoom) plot config from GWAS "
        "summary statistics. Produces a two-track Genome chart: the -log10(p) scatter over "
        "genomic position, coloured by linkage disequilibrium (r2) with the lead SNP and "
        "marked with a diamond, above a track of transcript models drawn with exons, strand "
        "and priority row packing. Supply recombination rates to add the rate line on the "
        "track's right-hand axis. A dashed line marks genome-wide significance. "
        "Use this for 'locuszoom', 'regional association plot', 'GWAS locus', 'fine-mapping "
        "plot' or 'plot the association signal around <gene>'. "
        "Returns {config, data} ready to pass to new CanvasXpress(target, data, config)."
    ),
    meta=_META_FOR_CHART,
)
def create_locus_config(
    data: Annotated[list[list], Field(description="CSV-style array (first row = headers), one row per SNP. Needs a position column and a p-value column; a chromosome column and an rsid column are used when present.")],
    genes: Annotated[list[dict] | None, Field(description="Optional transcript models: [{gene, start, end, strand ('+'/'-'), biotype, exons:[[start,end],...]}]. Without exons the whole gene body is drawn as one box.")] = None,
    recomb: Annotated[list[list] | None, Field(description="Optional recombination rate as [[pos, rate], ...] (an optional header row is dropped).")] = None,
    chrom: Annotated[str | None, Field(description="Optional explicit name of the chromosome column; inferred when omitted.")] = None,
    pos: Annotated[str | None, Field(description="Optional explicit name of the position column; inferred when omitted.")] = None,
    p: Annotated[str | None, Field(description="Optional explicit name of the p-value column; inferred when omitted.")] = None,
    labs: Annotated[str | None, Field(description="Optional explicit name of the SNP-label (rsid) column; inferred when omitted.")] = None,
    ld: Annotated[str | None, Field(description="Optional explicit name of the LD (r2) column; inferred when omitted.")] = None,
    index_snp: Annotated[str | None, Field(description="Optional id of the lead SNP; defaults to the smallest p-value.")] = None,
    pcutoff: Annotated[float, Field(description="Genome-wide significance threshold (default 5e-8).")] = 5e-08,
    highlight: Annotated[list[str] | None, Field(description="Optional gene names drawn in the highlight colour and given the first rows.")] = None,
    unit: Annotated[str, Field(description="Tick unit for the genomic axis: 'auto' (default), 'Mb', 'kb' or 'bp'.")] = "auto",
    frame: Annotated[str, Field(description="Axis lines: 'L' (default), 'box' or 'none'.")] = "L",
    title: Annotated[str | None, Field(description="Optional chart title.")] = None,
) -> dict:
    """
    Args:
        data:      CSV-style array of arrays, first row = column headers, one row per SNP.
                   Needs a position column and a p-value column; a chromosome column and an
                   rsid column are used when present. Column names are inferred the way
                   locuszoomr infers them unless named explicitly below.
                   e.g. [["chrom","pos","rsid","p","r2"], ["chr22",21903736,"rs1",1e-21,0.95]]
        genes:     Transcript models: [{"gene","start","end","strand","biotype","exons"}],
                   where strand is "+"/"-" and exons is [[start,end], ...]. Without exons the
                   whole gene body is drawn as one box.
        recomb:    Recombination rate as [[pos, rate], ...] (an optional header row is dropped).
        chrom,pos,p,labs,ld: explicit column names; inferred when omitted.
        index_snp: id of the lead SNP; defaults to the smallest p-value.
        pcutoff:   genome-wide significance threshold (default 5e-8).
        highlight: gene names drawn in the highlight colour and given the first rows.
        unit:      tick unit for the genomic axis: "auto", "Mb", "kb" or "bp".
        frame:     axis lines: "L", "box" or "none".
        title:     optional chart title.

    Returns:
        dict with:
          config       (dict) - CanvasXpress config
          data         (dict) - the {"tracks": [...]} payload
          valid        (bool)
          warnings     (list)
          index_snp    (str)  - the lead SNP used
          headers_used (list)
    """
    warnings: list[str] = []
    if not data or len(data) < 2:
        return {"config": {}, "data": {}, "valid": False,
                "warnings": ["'data' needs a header row and at least one SNP row."],
                "index_snp": None, "headers_used": []}

    headers = [str(h) for h in data[0]]
    rows = data[1:]
    col = {h: i for i, h in enumerate(headers)}

    posCol = _locus_column(headers, pos, "pos")
    pCol   = _locus_column(headers, p,   "p")
    if not posCol or not pCol:
        return {"config": {}, "data": {}, "valid": False,
                "warnings": ["Could not find a position and a p-value column; name them with 'pos' and 'p'."],
                "index_snp": None, "headers_used": headers}
    labCol = _locus_column(headers, labs,  "labs")
    chrCol = _locus_column(headers, chrom, "chrom")
    ldCol  = _locus_column(headers, ld,    "ld") if (ld or "r2" in [h.lower() for h in headers]) else None

    import math as _math
    positions: list[float] = []
    logps: list[float] = []
    ids: list[str] = []
    r2bins: list[str] = []
    for i, r in enumerate(rows):
        try:
            x = float(r[col[posCol]])
            pv = float(r[col[pCol]])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        pv = max(pv, 5e-324)
        positions.append(x)
        logps.append(-_math.log10(pv))
        ids.append(str(r[col[labCol]]) if labCol else f"snp{i + 1}")
        if ldCol:
            try:
                r2bins.append(_locus_bin(float(r[col[ldCol]])))
            except (TypeError, ValueError):
                r2bins.append("NA")
    if not positions:
        return {"config": {}, "data": {}, "valid": False,
                "warnings": ["No rows had a numeric position and p-value."],
                "index_snp": None, "headers_used": headers}

    if index_snp and index_snp in ids:
        idx = ids.index(index_snp)
    else:
        if index_snp:
            warnings.append(f"index_snp '{index_snp}' not found; using the smallest p-value.")
        idx = max(range(len(logps)), key=lambda i: logps[i])

    dataframe: dict = {"pos": positions, "logp": logps, "rsid": ids,
                       "leadpos": [positions[idx]], "leadlogp": [logps[idx]]}
    subplots: list[dict] = []

    if recomb:
        rrows = recomb[1:] if recomb and not isinstance(recomb[0][0], (int, float)) else recomb
        rp, rr = [], []
        for r in rrows:
            try:
                rp.append(float(r[0])); rr.append(float(r[1]))
            except (TypeError, ValueError, IndexError):
                continue
        if rp:
            dataframe["recpos"], dataframe["recrate"] = rp, rr
            subplots.append({"type": "line", "xAxis": "recpos", "yAxis": "recrate",
                             "side": "right", "fill": "rgb(0,0,255)",
                             "title": "Recombination rate (%)",
                             "setMinY": 0, "setMaxY": 100, "hideLegend": True})

    scatter: dict = {"type": "scatter", "xAxis": "pos", "yAxis": "logp", "side": "left",
                     "title": "-log10(P)", "shape": "circle"}
    if ldCol and r2bins:
        dataframe["r2bin"] = r2bins
        scatter["colorBy"] = "r2bin"
        scatter["meta"] = {"color": _LOCUS_LD_COLORS}
    else:
        cutoff = -_math.log10(pcutoff)
        dataframe["sig"] = ["p < cutoff" if v >= cutoff else "Not significant" for v in logps]
        scatter["colorBy"] = "sig"
        scatter["meta"] = {"color": {"p < cutoff": "rgb(30,144,255)",
                                     "Not significant": "rgb(128,128,128)"}}
    subplots.append(scatter)
    # the lead SNP as its own one-row series, listed last so it draws on top
    subplots.append({"type": "scatter", "xAxis": "leadpos", "yAxis": "leadlogp",
                     "side": "left", "shape": "diamond", "fill": "rgb(160,32,240)",
                     "size": 14, "hideLegend": True})

    tracks: list[dict] = [{"name": "GWAS", "type": "dataframe", "height": 200,
                           "dataframe": dataframe,
                           "data": [{"id": "locus", "offset": 0, "data": subplots}]}]

    if genes:
        features = []
        for g in genes:
            try:
                start, end = float(g["start"]), float(g["end"])
            except (KeyError, TypeError, ValueError):
                warnings.append(f"Gene {g.get('gene', '?')} skipped: needs numeric start and end.")
                continue
            exons = g.get("exons") or [[start, end]]
            hit = bool(highlight) and g.get("gene") in highlight
            fill = "rgb(220,20,60)" if hit else "rgb(0,0,139)"
            feature = {"id": str(g.get("gene", "")), "data": [[e[0], e[1]] for e in exons],
                       "fill": fill, "outline": fill,
                       "dir": "left" if str(g.get("strand", "+")) in ("-", "left") else "right"}
            if g.get("biotype"):
                feature["geneType"] = str(g["biotype"])
            features.append(feature)
        if features:
            tracks.append({"name": "Genes", "type": "box", "height": 16,
                           "connect": True, "data": features})

    span = max(positions) - min(positions)
    unitName = unit if unit in ("Mb", "kb", "bp") else ("Mb" if span >= 1e6 else "kb" if span >= 1e3 else "bp")
    chrLabel = str(rows[0][col[chrCol]]) if chrCol else None
    axisTitle = (f"Chromosome {chrLabel[3:] if chrLabel.lower().startswith('chr') else chrLabel} ({unitName})"
                 if chrLabel else f"Position ({unitName})")

    decorations: dict = {"line": [{"y": -_math.log10(pcutoff), "color": "rgb(169,169,169)",
                                   "width": 1, "type": "dashed"}],
                         "marker": [{"type": "text", "text": ids[idx], "x": positions[idx],
                                     "y": logps[idx], "offsetX": 28, "offsetY": 24,
                                     "color": "rgb(0,0,0)"}]}

    config: dict = {
        "graphType": "Genome",
        "featureStaggered": True,
        "featurePriority": list(highlight or []) + ["protein_coding"],
        "subtracksMaxDefault": 8,
        "genomeTicks": 8,
        "genomeTicksUnit": unitName,
        "genomeTrackPadding": 0.04,
        "xAxisTitle": axisTitle,
        "decorations": decorations,
    }
    if frame != "none":
        config["xAxisLineBottomShow"] = True
        config["yAxisLineLeftShow"] = True
        if frame == "box":
            config["xAxisLineTopShow"] = True
            config["yAxisLineRightShow"] = True
    if title:
        config["title"] = title

    return {"config": config, "data": {"tracks": tracks}, "valid": True,
            "warnings": warnings, "index_snp": ids[idx], "headers_used": headers}



# ---------------------------------------------------------------------------
# HTML renderer — converts tool results to a display-ready HTML string
# ---------------------------------------------------------------------------

# Maps each graphType to its canvasxpress.org/examples/<slug>-1.html slug.
# Virtual types that have no dedicated example page fall back to the underlying type.
_GT_EXAMPLE_SLUG: dict[str, str] = {
    # native types — slug == gt.lower()
    "Area": "area", "AreaLine": "arealine", "Bar": "bar", "BarLine": "barline",
    "Boxplot": "boxplot", "Circular": "circular", "Correlation": "correlation",
    "DotLine": "dotline", "Dotplot": "dotplot", "Gantt": "gantt",
    "Heatmap": "heatmap", "Histogram": "histogram", "Line": "line",
    "Network": "network", "ParallelCoordinates": "parallelcoordinates",
    "Sankey": "sankey", "Scatter2D": "scatter2d", "Scatter3D": "scatter3d",
    "ScatterBubble2D": "scatterbubble2d", "SPLOM": "splom", "Stacked": "stacked",
    "StackedLine": "stackedline", "StackedPercent": "stackedpercent",
    "StackedPercentLine": "stackedpercentline", "Streamgraph": "streamgraph",
    "TagCloud": "tagcloud", "Tree": "tree", "Upset": "upset",
    # virtual types with dedicated example pages
    "Bubble": "bubble", "Bullet": "bullet", "Chord": "chord",
    "Contour": "contour", "Density": "density", "Dumbbell": "dumbbell",
    "Lollipop": "lollipop", "Radar": "radar", "Sunburst": "sunburst",
    "Violin": "violin", "Waterfall": "waterfall",
    # virtual types with hyphenated slug
    "KaplanMeier": "kaplan-meier",
    "Map": "map",
    "Genome": "genome",
    # virtual types with no dedicated page — fall back to underlying native type
    "Alluvial": "sankey", "Bin": "scatter2d", "Binplot": "scatter2d",
    "Bump": "scatter2d", "CDF": "scatter2d", "Cleveland": "dotplot",
    "Distribution": "histogram", "Donut": "circular",
    "Hex": "scatter2d", "Hexplot": "scatter2d", "Pareto": "barline",
    "QQ": "scatter2d", "Quantile": "scatter2d", "Ribbon": "sankey",
    "Ridgeline": "scatter2d", "Spaghetti": "scatter2d",
    "TimeSeries": "scatter2d", "Time-Series": "scatter2d", "Time Series": "scatter2d",
    "Tornado": "stacked", "TreeBracket": "tree", "Volcano": "scatter2d",
    "WordCloud": "tagcloud",
}


def _result_to_html(result: dict, tool: str) -> str:
    """
    Convert a tool result dict into an HTML fragment suitable for chat display.

    Uses <span> for prose, <pre><code> for code/config blocks, <ul>/<li> for lists.
    Returns a <div class="cX-Chat-LLM-Response"> string.
    """
    import html as _html_mod
    import json as _json

    def esc(s) -> str:
        return _html_mod.escape(str(s))

    def _is_code(text: str) -> bool:
        """Heuristic: ≥40 % of lines look like code → treat as a code block."""
        lines = [l for l in text.splitlines() if l.strip()]
        if not lines:
            return False
        hits = sum(
            1 for l in lines
            if re.match(r"^\s{2,}", l)
            or l.strip().startswith(("#", "library(", "install.", "devtools::",
                                     "canvasXpress(", "do.call(", "shiny", "output$",
                                     "renderCanvas", "canvasXpressOutput", "```"))
            or l.strip().startswith(("{", "[", "}", "]"))
        )
        return hits / len(lines) >= 0.4

    def render_content(text: str) -> str:
        """Split on fenced code blocks first, then blank lines; prose → <p>, code → <pre><code>."""
        parts_out = []
        # Split on fenced code blocks (``` ... ```) preserving the delimiter
        segments = re.split(r"(```[^\n]*\n.*?```)", text.strip(), flags=re.DOTALL)
        for seg in segments:
            if seg.startswith("```"):
                # Strip the opening fence line (```{r}, ```python, ``` etc.) and closing ```
                inner = re.sub(r"^```[^\n]*\n", "", seg)
                inner = re.sub(r"\n?```$", "", inner)
                parts_out.append(f"<pre><code>{esc(inner)}</code></pre>")
            else:
                # Further split prose segment on blank lines
                for para in re.split(r"\n{2,}", seg.strip()):
                    if not para.strip():
                        continue
                    if _is_code(para):
                        parts_out.append(f"<pre><code>{esc(para.rstrip())}</code></pre>")
                    else:
                        lines_html = "<br>".join(f"<span>{esc(l)}</span>" for l in para.splitlines() if l.strip())
                        if lines_html:
                            parts_out.append(f"<p>{lines_html}</p>")
        return "\n".join(parts_out)

    parts = ['<div class="cX-Chat-LLM-Response">']

    def _link(url: str, label: str) -> str:
        return f'<a href="{url}" target="_blank" rel="noopener">{esc(label)}</a>'

    def _footer(*links) -> str:
        return '<p class="cX-Chat-LLM-Links">' + " &nbsp;|&nbsp; ".join(links) + "</p>"

    def _example_link(gt: str) -> str:
        slug = _GT_EXAMPLE_SLUG.get(gt, gt.lower())
        return _link(f"https://canvasxpress.org/examples/{slug}-1.html", f"{gt} examples")

    # ── params ──────────────────────────────────────────────────────────────
    if tool == "params":
        if "param" in result and "description" in result:
            # Single param lookup
            p = result.get("param", "")
            parts.append(f"<h3><code>{esc(p)}</code></h3>")
            if result.get("description"):
                parts.append(f"<p>{esc(result['description'])}</p>")
            if result.get("type"):
                parts.append(f"<p><strong>Type:</strong> <span>{esc(result['type'])}</span></p>")
            vv = result.get("valid_values")
            if vv:
                if isinstance(vv, list):
                    items = "".join(f"<li><code>{esc(v)}</code></li>" for v in vv)
                    parts.append(f"<p><strong>Valid values:</strong></p><ul>{items}</ul>")
                else:
                    parts.append(f"<p><strong>Valid values:</strong> <span>{esc(vv)}</span></p>")
            gts = result.get("graph_types")
            if gts and isinstance(gts, list):
                parts.append(f"<p><strong>Applies to:</strong> <span>{esc(', '.join(gts))}</span></p>")
            parts.append(_footer(
                _link(f"https://canvasxpress.org/assets/api/{p}.html", f"{p} API docs"),
                _link("https://canvasxpress.org/parameters.html", "Full API reference"),
            ))
        elif "graph_type" in result and "params" in result:
            # Params for a specific graph type
            gt = result.get("graph_type", "")
            cnt = result.get("param_count", "")
            parts.append(f"<h3>Parameters for <code>{esc(gt)}</code> <em>({esc(cnt)})</em></h3>")
            params_dict = result.get("params", {})
            if isinstance(params_dict, dict):
                for name, info in params_dict.items():
                    desc = info.get("description", "") if isinstance(info, dict) else str(info)
                    parts.append(f'<div><code>{esc(name)}</code> — <span>{esc(desc)}</span></div>')
            parts.append(_footer(
                _example_link(gt),
                _link("https://canvasxpress.org/parameters.html", "Full API reference"),
            ))
        else:
            # All params listing
            cnt = result.get("param_count", "")
            parts.append(f"<h3>All Parameters <em>({esc(cnt)})</em></h3>")
            params_dict = result.get("params", {})
            if isinstance(params_dict, dict):
                for name, info in params_dict.items():
                    desc = info.get("description", "") if isinstance(info, dict) else str(info)
                    parts.append(f'<div><code>{esc(name)}</code> — <span>{esc(desc)}</span></div>')
            if result.get("tip"):
                parts.append(f"<p><em>{esc(result['tip'])}</em></p>")
            parts.append(_footer(
                _link("https://canvasxpress.org/parameters.html", "Full API reference"),
            ))

    # ── axes ─────────────────────────────────────────────────────────────────
    elif tool == "axes":
        gt = result.get("graph_type", "")
        cat = result.get("category", "")
        parts.append(f"<h3>Axes: <code>{esc(gt)}</code> <em>({esc(cat)})</em></h3>")
        valid = result.get("valid_axes", [])
        if valid:
            items = "".join(f"<li><code>{esc(a)}</code></li>" for a in valid)
            parts.append(f"<p><strong>Valid axes:</strong></p><ul>{items}</ul>")
        invalid = result.get("invalid_axes", [])
        if invalid:
            items = "".join(f"<li><code>{esc(a)}</code></li>" for a in invalid)
            parts.append(f"<p><strong>Not allowed:</strong></p><ul>{items}</ul>")
        atp = result.get("axis_title_param")
        if atp:
            parts.append(f"<p><strong>Axis title param:</strong> <code>{esc(atp)}</code></p>")
        parts.append(_footer(
            _example_link(gt),
            _link("https://canvasxpress.org/parameters.html", "API reference"),
        ))

    # ── explain ───────────────────────────────────────────────────────────────
    elif tool == "explain":
        prop = result.get("property", "")
        explanation = result.get("explanation", "")
        # Strip markdown bold wrapper if present: **`prop`** —
        explanation = re.sub(r"\*\*`[^`]+`\*\*\s*[—-]\s*", "", explanation)
        parts.append(f"<h3><code>{esc(prop)}</code></h3>")
        parts.append(f"<p>{esc(explanation)}</p>")
        parts.append(_footer(
            _link(f"https://canvasxpress.org/assets/api/{prop}.html", f"{prop} API docs"),
            _link("https://canvasxpress.org/parameters.html", "Full API reference"),
        ))

    # ── explain-r / explain-ggplot ────────────────────────────────────────────
    elif tool in ("explain-r", "explain-ggplot"):
        if "error" in result:
            parts.append(f'<p class="cX-Chat-LLM-Error">{esc(result["error"])}</p>')
            avail = result.get("available_topics", [])
            if avail:
                items = "".join(f"<li><code>{esc(t)}</code></li>" for t in avail)
                parts.append(f"<p><strong>Available topics:</strong></p><ul>{items}</ul>")
        elif "section" in result:
            # Single-topic response
            sec = result["section"]
            parts.append(f"<h3>{esc(sec.get('title', result.get('topic', '')))}</h3>")
            parts.append(render_content(sec.get("content", "")))
        else:
            # All-topics response
            overview = result.get("overview")
            if overview:
                parts.append(f"<p>{esc(overview)}</p>")
            sections = result.get("sections", {})
            for _key, sec in sections.items():
                if not isinstance(sec, dict):
                    continue
                parts.append(f"<h3>{esc(sec.get('title', _key))}</h3>")
                parts.append(render_content(sec.get("content", "")))
        if tool == "explain-r":
            parts.append(_footer(
                _link("https://cran.r-project.org/package=canvasXpress", "CRAN package"),
                _link("https://github.com/neuhausi/canvasXpress", "GitHub"),
                _link("https://canvasxpress.org/r-interface.html", "R vignette"),
            ))
        else:
            parts.append(_footer(
                _link("https://canvasxpress.org/ggplot-interface.html", "ggplot vignette"),
            ))

    # ── minimal-params ────────────────────────────────────────────────────────
    elif tool == "minimal-params":
        if "error" in result:
            parts.append(f'<p class="cX-Chat-LLM-Error">{esc(result["error"])}</p>')
            if result.get("tip"):
                parts.append(f"<p>{esc(result['tip'])}</p>")
        else:
            gt = result.get("graphType", "")
            params_list = result.get("required_parameters", [])
            parts.append(f"<h3>Minimal parameters for <code>{esc(gt)}</code></h3>")
            items = "".join(f"<li><code>{esc(p)}</code></li>" for p in params_list)
            parts.append(f"<ul>{items}</ul>")
            # Build a minimal JSON config example
            config_ex: dict = {"graphType": gt}
            for p in params_list:
                if p == "graphType":
                    continue
                if p in ("xAxis", "yAxis", "zAxis", "xAxis2", "groupingFactors",
                         "sankeyAxes", "hierarchy"):
                    config_ex[p] = ["<column>"]
                else:
                    config_ex[p] = "<value>"
            parts.append(f"<pre><code>{esc(_json.dumps(config_ex, indent=2))}</code></pre>")
            parts.append(_footer(
                _example_link(gt),
                _link("https://canvasxpress.org/parameters.html", "API reference"),
            ))

    # ── select_canvasxpress_chart ─────────────────────────────────────────────
    elif tool == "select_canvasxpress_chart":
        target = result.get("target", "")

        def _apply_btn(cfg: dict, label: str) -> str:
            cfg_json = esc(_json.dumps(cfg))  # &quot; escapes " for HTML attr
            return (
                f'<button class="cX-Chat-LLM-Apply" '
                f'onclick="CanvasXpress.applySelectConfig(\'{esc(target)}\', JSON.parse(this.dataset.cfg))" '
                f'data-cfg="{cfg_json}">{esc(label)}</button>'
            )

        def _rec_card(rec: dict, is_top: bool) -> list:
            gt       = rec.get("graphType", "")
            score    = rec.get("score", "")
            desc     = rec.get("description", "")
            clinical = rec.get("clinical_use", "")
            next_s   = rec.get("next_step", "")
            factors  = rec.get("scoring_factors", [])
            min_cfg  = rec.get("minimal_config", {})
            cls = "cX-Chat-Select-Top" if is_top else "cX-Chat-Select-Alt"
            h = [f'<div class="{cls}">',
                 f'<div class="cX-Chat-Select-Header">'
                 f'<span class="cX-Chat-Select-GT">{esc(gt)}</span>'
                 f'<span class="cX-Chat-Select-Score">score: {esc(str(score))}</span>'
                 f'</div>']
            if desc:
                h.append(f'<p class="cX-Chat-Select-Desc">{esc(desc)}</p>')
            if clinical:
                h.append(f'<p class="cX-Chat-Select-Clinical"><strong>Clinical use:</strong> {esc(clinical)}</p>')
            if factors:
                items = "".join(f"<li>{esc(f)}</li>" for f in factors)
                h.append(f'<ul class="cX-Chat-Select-Factors">{items}</ul>')
            if next_s:
                h.append(f'<p class="cX-Chat-Select-Next"><em>{esc(next_s)}</em></p>')
            if min_cfg:
                h.append(_apply_btn(min_cfg, f"Apply {gt}"))
            h.append('</div>')
            return h

        top = result.get("top_recommendation", {})
        if top:
            parts.append('<h3>Recommended</h3>')
            parts.extend(_rec_card(top, True))

        tiebreak = result.get("tiebreak", {})
        if tiebreak and tiebreak.get("used"):
            parts.append(f'<p class="cX-Chat-Select-Next"><em>{esc(tiebreak.get("reason", ""))}</em></p>')

        alts = result.get("alternatives", [])
        if alts:
            parts.append('<h3>Alternatives</h3>')
            parts.append('<div class="cX-Chat-Select-Grid">')
            for alt in alts:
                parts.extend(_rec_card(alt, False))
            parts.append('</div>')

        for w in result.get("warnings", []):
            parts.append(f'<p class="cX-Chat-LLM-Error">{esc(w)}</p>')

        parts.append(_footer(
            _link("https://canvasxpress.org/examples.html", "Examples"),
            _link("https://canvasxpress.org/parameters.html", "API reference"),
        ))

    # ── action ───────────────────────────────────────────────────────────────
    elif tool == "action":
        for w in result.get("warnings", []):
            parts.append(f'<p class="cX-Chat-LLM-Error">{esc(w)}</p>')
        actions = result.get("actions") or ([result["action"]] if result.get("action") else [])
        if actions:
            parts.append("<p><strong>Actions applied:</strong></p><ul>")
            for a in actions:
                atype   = esc(a.get("type", "?"))
                payload = esc(_json.dumps(a.get("payload", {})))
                parts.append(f"<li><code>{atype}</code> — <code>{payload}</code></li>")
            parts.append("</ul>")
        else:
            parts.append("<p>No actions were generated.</p>")

    # ── map ──────────────────────────────────────────────────────────────────
    elif tool == "map":
        map_id = result.get("map_id", "")
        config = result.get("config", {})
        parts.append(f"<h3>Map Config: <code>{esc(map_id)}</code></h3>")
        for w in result.get("warnings", []):
            parts.append(f'<p class="cX-Chat-LLM-Error">{esc(w)}</p>')
        parts.append(f"<pre><code>{esc(_json.dumps(config, indent=2))}</code></pre>")
        headers_used = result.get("headers_used", [])
        if headers_used:
            parts.append(
                f"<p><strong>Data columns:</strong> "
                f"<span>{esc(', '.join(headers_used))}</span></p>"
            )
        parts.append(_footer(
            _link("https://canvasxpress.org/examples/map-1.html", "Map examples"),
            _link("https://canvasxpress.org/parameters.html", "API reference"),
        ))

    parts.append("</div>")
    return {"content": "\n".join(parts)}


# ---------------------------------------------------------------------------
# REST helpers — parse query params or JSON body into tool kwargs
# ---------------------------------------------------------------------------

def _parse_col_types(raw: str) -> dict:
    """
    Accept either format:
      JSON object :  '{"Gene":"string","Sample1":"numeric"}'
      name=type   :  'Gene=string, Sample1=numeric, Treatment=factor'  (CanvasXpress JS format)
    Returns {} for blank input.
    """
    raw = raw.strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        return json.loads(raw)
    result = {}
    for item in raw.split(","):
        item = item.strip()
        if "=" in item:
            k, _, v = item.partition("=")
            k, v = k.strip(), v.strip()
            if k and v:
                result[k] = v
    return result


def _infer_column_types(data: list[list]) -> tuple[dict[str, str], list[str], int]:
    """
    Infer column types from a data array (first row = headers).

    Returns:
        column_types  — {col_name: type_string} where type is one of
                        'numeric', 'date', 'boolean', or 'factor'
        headers       — list of header strings
        n_samples     — number of data rows (excluding header)
    """
    if not data or len(data) < 1:
        return {}, [], 0

    headers = [str(h) for h in data[0]]
    rows = data[1:]
    n_samples = len(rows)

    _DATE_RE = re.compile(
        r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}"  # YYYY-MM-DD or YYYY/MM/DD
        r"|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"  # MM/DD/YYYY
        r"|^\d{4}[-/]\d{1,2}$"               # YYYY-MM bare year-month
        r"|^\d{4}$"                            # bare year
    )
    _YEAR_COL_RE = re.compile(r"year|yr|date|time|month|week|day|visit", re.IGNORECASE)
    _ID_COL_RE = re.compile(r"^id$|[_\-\s]id$|^id[_\-\s]", re.IGNORECASE)
    _BOOL_VALS = {"true", "false", "yes", "no", "1", "0", "t", "f", "y", "n"}

    column_types: dict[str, str] = {}
    for col_idx, col_name in enumerate(headers):
        values = []
        for row in rows:
            if col_idx < len(row) and row[col_idx] is not None and str(row[col_idx]).strip() not in ("", "NA", "na", "nan", "NaN", "NULL", "null"):
                values.append(row[col_idx])

        if not values:
            column_types[col_name] = "factor"
            continue

        # ID-like column names are always factors, even if values look numeric
        if _ID_COL_RE.search(col_name):
            column_types[col_name] = "factor"
            continue

        # Try numeric first
        numeric_count = 0
        for v in values:
            try:
                float(str(v).replace(",", ""))
                numeric_count += 1
            except (ValueError, TypeError):
                pass
        if numeric_count == len(values):
            # 0/1-only integer columns are boolean (e.g. Event/censoring indicators)
            unique_vals = {str(v).strip() for v in values}
            if unique_vals <= {"0", "1"}:
                column_types[col_name] = "boolean"
                continue
            # Integer values in [1900-2099] in a time-named column → treat as date
            # (handles Year=2019, Year=2020 etc. which parse as numeric but are dates)
            try:
                int_vals = [int(float(str(v))) for v in values]
                if (
                    all(float(str(v)) == int(float(str(v))) for v in values)
                    and all(1900 <= iv <= 2099 for iv in int_vals)
                    and _YEAR_COL_RE.search(col_name)
                ):
                    column_types[col_name] = "date"
                    continue
            except (ValueError, TypeError):
                pass
            column_types[col_name] = "numeric"
            continue

        # Try date
        str_values = [str(v).strip() for v in values]
        if all(_DATE_RE.match(sv) for sv in str_values):
            column_types[col_name] = "date"
            continue

        # Try boolean
        if all(sv.lower() in _BOOL_VALS for sv in str_values):
            column_types[col_name] = "boolean"
            continue

        # Default to factor
        column_types[col_name] = "factor"

    return column_types, headers, n_samples


async def _kwargs_from_request(request: Request, require_description: bool = True) -> tuple[dict, int, str]:
    """Extract generate/modify kwargs from a GET query string or POST JSON/form body.
    Also returns any CanvasXpress pass-through params (target, client_id) in the dict
    under the key '_cx' so callers can include them in JSONP responses.
    """
    if request.method == "GET":
        p = dict(request.query_params)
    else:
        ct = request.headers.get("content-type", "")
        if "application/json" in ct:
            p = await request.json()
        else:
            form = await request.form()
            p = dict(form)

    kwargs: dict = {}

    # description / prompt (aliases)
    desc = p.get("description") or p.get("prompt") or p.get("q") or ""
    desc = desc.strip()
    if require_description and not desc:
        # Auto-derive description from data when no explicit description is given
        raw_data = p.get("data")
        if raw_data:
            try:
                data_arr = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
                col_types, _, n_samp = _infer_column_types(data_arr)
                sel = cx_selector.select_chart("", col_types, n_samples=n_samp)
                desc = sel.get("generate_hint") or sel["top_recommendation"]["graphType"] + " chart"
            except Exception:
                pass
        if not desc:
            return {}, 400, "'description' (or 'prompt') is required"
    if desc:
        kwargs["description"] = desc

    # instruction (modify only)
    if "instruction" in p:
        kwargs["instruction"] = p["instruction"]

    # config (modify only) — JSON string or object
    if "config" in p:
        v = p["config"]
        kwargs["config"] = json.loads(v) if isinstance(v, str) else v

    # headers — comma-separated string, JSON array string, or native list
    raw_headers = p.get("headers")
    if raw_headers is not None:
        if isinstance(raw_headers, list):
            kwargs["headers"] = [str(h).strip() for h in raw_headers if str(h).strip()]
        elif isinstance(raw_headers, str) and raw_headers.strip():
            v = raw_headers.strip()
            kwargs["headers"] = json.loads(v) if v.startswith("[") else [h.strip() for h in v.split(",") if h.strip()]

    # data — JSON array of arrays
    if "data" in p:
        v = p["data"]
        kwargs["data"] = json.loads(v) if isinstance(v, str) else v

    # column_types — JSON object or "Col=type, Col2=type2"; skip if empty
    for key in ("column_types", "types"):
        if p.get(key, "").strip():
            parsed = _parse_col_types(p[key])
            if parsed:
                kwargs["column_types"] = parsed
            break

    # temperature
    if "temperature" in p:
        try:
            kwargs["temperature"] = float(p["temperature"])
        except (ValueError, TypeError):
            pass  # ignore bad values, use default

    # CanvasXpress pass-through params — stored under _cx, not forwarded to tools
    cx: dict = {}
    if p.get("target",    "").strip(): cx["target"]    = p["target"].strip()
    if p.get("client_id", "").strip(): cx["client"]    = p["client_id"].strip()
    if p.get("callback",  "").strip(): cx["callback"]  = p["callback"].strip()
    if desc:                           cx["prompt"]     = desc
    kwargs["_cx"] = cx

    return kwargs, 200, ""


# ---------------------------------------------------------------------------
# REST endpoints — /generate  /modify  /action  /ui
# ---------------------------------------------------------------------------

_UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CanvasXpress MCP — Web UI</title>
<link rel="icon" href="/favicon.png" type="image/png">
<link rel="icon" href="/favicon.ico" type="image/png">
<link rel="stylesheet" href="https://canvasxpress.org/dist/canvasXpress.css" type="text/css"/>
<script type="text/javascript" src="https://canvasxpress.org/dist/canvasXpress.min.js"></script>
<style>
  #cx-playground *{box-sizing:border-box}
  #cx-playground{font-family:system-ui,sans-serif;max-width:none;margin:0;padding:0;color:#222;--cx-nav:57px}
  #cx-playground #cx-shell{display:grid;grid-template-columns:200px 300px minmax(0,1fr);height:calc(100vh - var(--cx-nav));overflow:hidden}
  #cx-playground #cx-appnav{height:100%;overflow:auto;border-right:1px solid #ddd;background:#fff;padding:14px 10px;display:flex;flex-direction:column;gap:4px}
  [data-bs-theme="dark"] #cx-playground #cx-appnav{background:#1c1f25;border-right-color:#3a3f48}
  #cx-playground .cx-navitem{display:flex;align-items:center;gap:10px;padding:10px 12px;border-radius:9px;color:#555;text-decoration:none;font-weight:600;font-size:.92rem}
  #cx-playground .cx-navitem:hover{background:rgba(var(--site-accent-rgb,192,57,43),.07);color:var(--site-accent,#c0392b)}
  #cx-playground .cx-navitem.active{background:var(--site-accent,#c0392b);color:#fff}
  #cx-playground .cx-navitem .ic{font-size:1.1rem;width:20px;text-align:center}
  [data-bs-theme="dark"] #cx-playground .cx-navitem{color:#aab4c5}
  /* Left sidebar: flush to the top-left, full height, like the dashboards app nav. */
  #cx-playground #cx-rail{width:300px;height:100%;overflow:auto;border:0;border-right:1px solid #ddd;border-radius:0;background:#fff;padding:12px}
  [data-bs-theme="dark"] #cx-playground #cx-rail{background:#1c1f25;border-right-color:#3a3f48}
  #cx-playground #cx-main{min-width:0;padding:16px 22px;height:100%;display:flex;flex-direction:column;overflow:hidden}
  body{margin:0;background:#f5f5f5}
  [data-bs-theme="dark"] body{background:#15171c}
  [data-bs-theme="dark"] #cx-playground{color:#e6e6e6}
  #cx-playground h1{font-size:1.5rem;margin:0 0 4px}
  #cx-playground h1 span{color:var(--site-accent,#c0392b)}
  #cx-playground .subtitle{color:#777;font-size:.88rem;margin-bottom:18px}
  [data-bs-theme="dark"] #cx-playground .subtitle{color:#9aa0aa}
  #cx-playground label{display:block;font-weight:600;font-size:.85rem;margin-top:14px;margin-bottom:3px}
  #cx-playground .req{color:var(--site-accent,#c0392b);margin-left:3px}
  #cx-playground input[type=text],#cx-playground input[type=number],#cx-playground textarea,#cx-playground select{width:100%;padding:7px 10px;border:1px solid #ccc;border-radius:5px;font-size:.9rem;font-family:inherit;background:#fff;color:#222}
  [data-bs-theme="dark"] #cx-playground input,[data-bs-theme="dark"] #cx-playground textarea,[data-bs-theme="dark"] #cx-playground select{background:#23262d;border-color:#3a3f48;color:#e6e6e6}
  #cx-playground textarea{resize:vertical;min-height:72px;font-family:ui-monospace,Menlo,monospace;font-size:.82rem}
  #cx-playground .help{font-size:.78rem;color:#777;margin:3px 0 0;line-height:1.35}
  [data-bs-theme="dark"] #cx-playground .help{color:#9aa0aa}
  #cx-playground .help.missing{color:var(--site-accent,#c0392b);font-style:italic}
  #cx-playground .actions{margin-top:18px;display:flex;align-items:center;gap:10px;flex-wrap:wrap}
  #cx-playground button{padding:8px 16px;border:none;border-radius:5px;cursor:pointer;font-size:.88rem;font-weight:600}
  #cx-playground .btn-primary{background:var(--site-accent,#c0392b);color:#fff}
  #cx-playground .btn-secondary{background:#666;color:#fff}
  #cx-playground .btn-ghost{background:transparent;border:1px solid #bbb;color:inherit;padding:4px 10px;font-size:.78rem}
  #cx-playground .ex-title{font-size:.7rem;font-weight:700;text-transform:uppercase;letter-spacing:.05em;color:#999;margin:2px 0 2px}
  #cx-playground .chips{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0 4px}
  #cx-playground .chip{padding:5px 11px;border-radius:14px;border:1px solid #ccc;background:#fff;cursor:pointer;font-size:.78rem;color:#444}
  [data-bs-theme="dark"] #cx-playground .chip{background:#23262d;border-color:#3a3f48;color:#cfd3da}
  #cx-playground .topbar{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
  #cx-playground .seg{display:inline-flex;border:1px solid #ccc;border-radius:7px;overflow:hidden}
  #cx-playground .seg button{background:#fff;border:none;border-right:1px solid #eee;padding:8px 16px;border-radius:0;color:#444}
  [data-bs-theme="dark"] #cx-playground .seg{border-color:#3a3f48}
  [data-bs-theme="dark"] #cx-playground .seg button{background:#23262d;color:#cfd3da;border-right-color:#3a3f48}
  #cx-playground .seg button.active{background:var(--site-accent,#c0392b);color:#fff}
  #cx-playground .layout{display:grid;grid-template-columns:var(--cx-params-w,460px) 10px minmax(0,1fr);gap:16px;margin-top:14px;flex:1;min-height:0}
  @media(max-width:1100px){#cx-playground .layout{grid-template-columns:1fr} #cx-playground .resizer{display:none}}
  /* Context toolbar (selected tool + description), like the dashboards helper bar. */
  #cx-playground #cx-toolbar{flex-shrink:0;margin-top:0;padding:10px 14px;border:1px solid #ddd;border-radius:8px;background:#fff;display:flex;align-items:center;gap:14px}
  [data-bs-theme="dark"] #cx-playground #cx-toolbar{background:#1c1f25;border-color:#3a3f48}
  #cx-playground #cx-tb-title{font-weight:700;font-size:1rem}
  #cx-playground .cx-gh{color:#666;display:inline-flex;align-items:center;flex-shrink:0}
  #cx-playground .cx-gh:hover{color:var(--site-accent,#c0392b)}
  #cx-playground .cx-gh svg{width:24px;height:24px;display:block;fill:currentColor}
  #cx-playground .helper{font-size:.82rem;color:#666;margin-top:2px;line-height:1.4}
  [data-bs-theme="dark"] #cx-playground .helper{color:#9aa0aa}
  /* Drag handle to resize the parameters panel (dashboards resizable-panel pattern). */
  #cx-playground .resizer{align-self:stretch;cursor:col-resize;display:flex;align-items:center;justify-content:center;height:100%}
  #cx-playground .resizer span{width:4px;height:42px;border-radius:3px;background:#cfcfcf}
  #cx-playground .resizer:hover span{background:var(--site-accent,#c0392b)}
  [data-bs-theme="dark"] #cx-playground .resizer span{background:#3a3f48}
  #cx-playground .sidebar{border:1px solid #ddd;border-radius:8px;padding:10px;background:#fff;max-height:620px;overflow:auto}
  [data-bs-theme="dark"] #cx-playground .sidebar,[data-bs-theme="dark"] #cx-playground .card,[data-bs-theme="dark"] #cx-playground #cx-result,[data-bs-theme="dark"] #cx-playground #cx-preview{background:#1c1f25;border-color:#3a3f48}
  #cx-playground .cat{font-size:.68rem;font-weight:700;text-transform:uppercase;letter-spacing:.05em;color:#999;margin:12px 0 4px}
  #cx-playground .tool-row{display:flex;gap:10px;align-items:flex-start;padding:9px 11px;border:1px solid #e3e3e3;border-radius:7px;cursor:pointer;margin-bottom:7px;background:#fff;transition:border-color .12s,box-shadow .12s}
  #cx-playground .t-ico{flex-shrink:0;width:22px;text-align:center;font-size:1.1rem;line-height:1.3}
  #cx-playground .t-main{flex:1;min-width:0}
  #cx-playground .tool-row:hover{border-color:var(--site-accent,#c0392b);box-shadow:0 1px 4px rgba(0,0,0,.06)}
  [data-bs-theme="dark"] #cx-playground .tool-row{background:#23262d;border-color:#3a3f48}
  [data-bs-theme="dark"] #cx-playground .tool-row:hover{border-color:#ef5350}
  #cx-playground .tool-row.active{background:var(--site-accent,#c0392b);color:#fff;border-color:var(--site-accent,#c0392b)}
  #cx-playground .tool-row .t-name{font-weight:600;font-size:.83rem}
  #cx-playground .tool-row .t-desc{font-size:.72rem;color:#888;margin-top:1px;line-height:1.25;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
  #cx-playground .tool-row.active .t-desc{color:#ffd9d4}
  #cx-playground .card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:18px;min-height:120px}
  /* Parameters panel: scrolls internally with the Run/Reset bar pinned to the
     bottom — same flex-column + border-top pattern as the dashboards composer. */
  #cx-playground #cx-panel{display:flex;flex-direction:column;padding:0;height:100%;min-height:0}
  #cx-playground .panel-scroll{flex:1;min-height:0;overflow:auto;padding:18px 18px 10px}
  #cx-playground .panel-actions{flex-shrink:0;border-top:1px solid #eee;padding:12px 18px;display:flex;align-items:center;gap:10px;background:#fff;border-radius:0 0 8px 8px}
  [data-bs-theme="dark"] #cx-playground .panel-actions{background:#1c1f25;border-top-color:#3a3f48}
  #cx-playground .card h2{font-size:1.1rem;margin:0 0 6px}
  #cx-playground .tool-intro{font-size:.85rem;color:#555;line-height:1.45;margin:0 0 6px}
  [data-bs-theme="dark"] #cx-playground .tool-intro{color:#b4bac4}
  #cx-playground .search{margin-bottom:8px}
  #cx-playground #cx-rightcol{display:flex;flex-direction:column;min-width:0;min-height:0;height:100%}
  #cx-playground .preview-card{background:#fff;border:1px solid #ddd;border-radius:8px;flex:1;min-height:0;display:flex;flex-direction:column;overflow:auto}
  #cx-playground .pv-head{display:flex;align-items:center;gap:10px;padding:14px 16px;border-bottom:1px solid #eee}
  #cx-playground .pv-head .pv-title{font-weight:700;font-size:.95rem}
  #cx-playground .pv-head .sp{flex:1}
  #cx-playground .pv-body{flex:1;padding:16px;display:flex;align-items:center;justify-content:center;min-height:360px}
  #cx-playground #cx-empty{text-align:center;color:#999;max-width:34ch}
  #cx-playground #cx-empty .big{font-size:2.4rem;margin-bottom:8px}
  #cx-playground #cx-empty h3{margin:0 0 4px;color:#777;font-size:1rem}
  #cx-playground #cx-empty p{margin:0;font-size:.85rem}
  #cx-playground #cx-foot{border-top:1px solid #eee;padding:10px 16px 16px;display:none}
  #cx-playground details{margin-top:12px;border:1px solid #e3e3e3;border-radius:6px;padding:6px 10px}
  [data-bs-theme="dark"] #cx-playground details{border-color:#3a3f48}
  #cx-playground summary{cursor:pointer;font-weight:600;font-size:.82rem}
  #cx-playground pre{margin:8px 0 0;font-size:.8rem;overflow:auto;max-height:420px;background:#f8f8f8;padding:10px;border-radius:5px;color:#222;white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word}
  [data-bs-theme="dark"] #cx-playground pre{background:#23262d;color:#d7dbe2}
  #cx-playground .cx-j-key{color:var(--site-accent,#c0392b);font-weight:600}
  #cx-playground .cx-j-str{color:#2e7d32}
  #cx-playground .cx-j-num{color:#1565c0}
  #cx-playground .cx-j-bool{color:#8e24aa}
  #cx-playground .cx-j-null{color:#999}
  [data-bs-theme="dark"] #cx-playground .cx-j-key{color:#ef7a6d}
  [data-bs-theme="dark"] #cx-playground .cx-j-str{color:#7ee2a8}
  [data-bs-theme="dark"] #cx-playground .cx-j-num{color:#6fb3ff}
  [data-bs-theme="dark"] #cx-playground .cx-j-bool{color:#c89bf0}
  #cx-playground .badge{display:inline-block;padding:2px 9px;border-radius:11px;font-size:.74rem;font-weight:700;margin-left:6px}
  #cx-playground .valid{background:#d4edda;color:#155724}
  #cx-playground .invalid{background:#f8d7da;color:#721c24}
  #cx-playground .warn{background:#fff3cd;color:#856404}
  #cx-playground #cx-share{flex:1;min-width:220px;font-size:.74rem;color:#555;background:#f3f3f3;border:1px solid #ccc;border-radius:5px;padding:7px 10px;word-break:break-all;white-space:pre-wrap}
  [data-bs-theme="dark"] #cx-playground #cx-share{background:#23262d;border-color:#3a3f48;color:#aeb4bd}
  #cx-playground #cx-preview-wrap{width:100%;position:relative}
  /* Don't clip the hover/events canvas — CanvasXpress gives it margin-left:-1px, so
     overflow:hidden here would eat the chart's left border pixel on hover. */
  #cx-playground #cx-preview-wrap canvas{max-width:100%}
  #cx-playground .backlink{display:inline-block;font-size:.78rem;color:var(--site-accent,#c0392b);cursor:pointer;margin-bottom:8px}
  #cx-playground .err{color:var(--site-accent,#c0392b);font-size:.85rem;font-weight:600}
  /* Install / self-host overlay (opened from the "Run your own" link) */
  #cx-playground #cx-install-overlay{position:fixed;inset:0;z-index:2000;display:none}
  #cx-playground #cx-install-overlay.open{display:block}
  #cx-playground #cx-install-backdrop{position:absolute;inset:0;background:rgba(0,0,0,.45)}
  #cx-playground #cx-install-dialog{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:min(760px,92vw);max-height:88vh;overflow:auto;background:#fff;border-radius:10px;box-shadow:0 20px 60px rgba(0,0,0,.35)}
  [data-bs-theme="dark"] #cx-playground #cx-install-dialog{background:#1c1f25}
  #cx-playground #cx-install-close{position:absolute;top:8px;right:14px;border:0;background:transparent;font-size:1.6rem;line-height:1;cursor:pointer;color:inherit;z-index:1}
  /* Small-screen overrides: kept LAST so they win over the base rules above. */
  /* The panel drag handle has no job once the layout is a single column. */
  @media(max-width:1100px){#cx-playground .resizer{display:none}}
  @media(max-width:860px){
    #cx-playground #cx-shell{grid-template-columns:1fr;height:auto;overflow:visible}
    #cx-playground #cx-rail{width:auto;height:auto;border-right:0;border-bottom:1px solid #ddd}
    #cx-playground #cx-main{height:auto;overflow:visible;padding:10px}
    #cx-playground .layout{flex:none}
    #cx-playground #cx-panel,#cx-playground .preview-card{height:auto;max-height:none}
    /* Even 10px margin around the figure on small screens (same on all sides). */
    #cx-playground .pv-body{padding:10px;min-height:0}
  }
  /* Phones (<500px): give the preview a tall box with an even margin and let the
     figure fill the remaining space in both directions (sized in renderPreview). */
  @media(max-width:499px){
    #cx-playground .preview-card{flex:none;height:calc(100vh - 20px);min-height:340px;max-height:none}
    /* The engine draws the canvas 4px smaller than requested in each direction, so
       centre its DOM in the wrapper to keep all four gaps equal. */
    #cx-playground #cx-preview-wrap{height:100%;align-self:stretch;align-items:center;justify-content:center}
    #cx-playground .pv-head{display:none}
  }
</style>
</head>
<body>
<div id="site-nav"></div>
<div id="cx-playground">
 <div id="cx-shell">
  <!-- MCP section nav: Home + Web UI as the main panels (dashboards app-nav style). -->
  <nav id="cx-appnav">
    <a class="cx-navitem" href="/mcp.html"><span class="ic">&#x1F3E0;</span> Home</a>
    <a class="cx-navitem active" href="/ui"><span class="ic">&#x1F9E9;</span> Web UI</a>
  </nav>
  <!-- Left sidebar: all tools, flush top-left (dashboards app-nav pattern). -->
  <div id="cx-rail">
    <div class="search"><input type="text" id="cx-search" placeholder="Search tools…"></div>
    <div id="cx-tool-list"></div>
  </div>
  <div id="cx-main">
  <!-- Context toolbar: shows the selected tool + its description (like the dashboards
       "select a panel…" helper bar); install link on the right. -->
  <div id="cx-toolbar">
    <div style="flex:1;min-width:0">
      <div id="cx-tb-title">Select a tool</div>
      <div id="cx-tb-desc" class="helper">Pick a tool from the left panel to see its parameters and run it.</div>
    </div>
    <a class="btn-ghost" href="#" id="cx-install-link" style="text-decoration:none;white-space:nowrap">Run your own</a>
    <a class="cx-gh" href="https://github.com/neuhausi/canvasxpress-mcp" target="_blank" rel="noopener" aria-label="View canvasxpress-mcp on GitHub"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"></path></svg></a>
  </div>

  <div class="layout">
    <div class="card" id="cx-panel"><div class="panel-scroll"><p class="tool-intro">Loading tools…</p></div></div>
    <div class="resizer" id="cx-resizer" aria-label="Drag to resize"><span></span></div>
    <div id="cx-rightcol">
    <div class="preview-card" id="cx-right">
      <div class="pv-head">
        <span class="pv-title" id="cx-pv-title">Live preview</span>
        <span class="sp"></span>
        <span id="cx-result-badges"></span>
      </div>
      <div class="pv-body">
        <div id="cx-empty">
          <div class="big">📊</div>
          <h3>Your chart appears here</h3>
          <p>Fill in the form and run a tool. When the result carries data + config, a live CanvasXpress figure renders here.</p>
        </div>
        <div id="cx-preview-wrap" style="display:none"></div>
      </div>
      <div id="cx-foot">
        <div class="actions" style="margin-top:0"><span style="font-size:.78rem;font-weight:700">Share</span><div id="cx-share"></div><button class="btn-ghost" id="cx-copy-share">Copy</button></div>
        <details id="cx-config-drawer"><summary>Config</summary><pre id="cx-config-pre"></pre></details>
        <details id="cx-response-drawer"><summary>Full response</summary><pre id="cx-response-pre"></pre></details>
      </div>
    </div><!-- #cx-right -->
    </div><!-- #cx-rightcol -->
  </div><!-- .layout -->
  </div><!-- #cx-main -->
 </div><!-- #cx-shell -->

 <!-- Install / self-host: static, opened on demand from the "Run your own" link. -->
 <div id="cx-install-overlay">
   <div id="cx-install-backdrop"></div>
   <div id="cx-install-dialog" role="dialog" aria-modal="true" aria-label="Run your own">
     <button id="cx-install-close" aria-label="Close">&times;</button>
     <div class="card" id="run-your-own" style="border:0"><p class="tool-intro">Loading install options…</p></div>
   </div>
 </div>
</div>
<div id="site-foot"></div>

<script>
const BASE = window.location.origin + window.location.pathname.replace(/\/ui\/?$/, '');
var TOOLS = [];
var TOOL_BY_NAME = {};
var currentTool = null;
var lastArgs = {};
var CURATED = { create: 'generate_canvasxpress_config', transform: 'modify_canvasxpress_config' };
// Generate examples carry a small sample dataset so clicking one renders a real
// chart (generate returns data+config only when data is supplied).
// One or more examples per tool. Each is {label, args:{field:value}, run?}. Clicking a
// chip fills those fields on the tool's auto-generated form and (unless run:false) runs
// the tool. Objects/arrays are JSON-encoded into their textarea controls.
var _BARMAT=[["Treatment","BRCA1","TP53","EGFR"],["Control",1.2,0.9,2.2],["Drug A",2.3,1.8,1.1],["Drug B",2.9,2.4,1.5]];
var _CXDATA={y:{vars:["BRCA1","TP53","EGFR"],smps:["Control","Drug A","Drug B"],data:[[1.2,2.3,2.7],[0.9,1.8,2.2],[2.2,1.1,1.5]]}};
var _SPEC={id:'demo', title:'Demo Dashboard', schemaVersion:'1.1',
  layout:{cols:12, rowHeight:130, gap:12, items:[{panel:'p1', x:0,y:0,w:12,h:3}]},
  panels:{p1:{title:'Expression', data:_CXDATA, config:{graphType:'Bar'}}}};
var EXAMPLES = {
  generate_canvasxpress_config: [
    {label:'Clustered heatmap with RdBu colors and dendrograms on both axes',
     args:{description:'Clustered heatmap with RdBu colors and dendrograms on both axes',
       data:[["Gene","S1","S2","S3","S4"],["BRCA1",1.2,2.3,0.5,1.1],["TP53",0.9,1.8,2.1,0.4],["EGFR",2.2,0.3,1.5,1.9],["MYC",0.6,1.4,2.0,0.8]]}},
    {label:'Grouped bar chart of expression by treatment',
     args:{description:'Grouped bar chart of expression by treatment', data:_BARMAT}},
    {label:'Violin plot of expression split by treatment',
     args:{description:'Violin plot of expression split by treatment',
       data:[["Rep","Control","Drug A","Drug B"],["R1",1.2,2.3,2.7],["R2",0.9,1.8,2.2],["R3",1.5,2.9,3.1],["R4",1.1,2.1,2.4],["R5",1.3,2.6,2.8],["R6",0.8,1.9,2.5],["R7",1.0,2.2,2.6],["R8",1.4,2.0,2.9]]}},
    {label:'Scatter plot of weight vs mpg colored by cylinders',
     args:{description:'Scatter plot of weight vs mpg colored by cylinders',
       data:[["Car","Weight","MPG","Cylinders"],["A",3.2,21,6],["B",2.6,30,4],["C",3.9,15,8],["D",3.4,18,6],["E",2.2,33,4],["F",4.1,13,8]]}}
  ],
  modify_canvasxpress_config: [
    {label:'Add a title and switch colorScheme to Tableau', args:{instruction:'add a title "My Chart" and change colorScheme to Tableau', config:{graphType:'Bar'}, data:_BARMAT}},
    {label:'Make the bars horizontal', args:{instruction:'make the bars horizontal', config:{graphType:'Bar'}, data:_BARMAT}},
    {label:'Move the legend to the bottom', args:{instruction:'show the legend at the bottom', config:{graphType:'Bar'}, data:_BARMAT}}
  ],
  validate_canvasxpress_config: [
    {label:'Validate a Bar config', args:{data:_CXDATA, config:{graphType:'Bar'}}},
    {label:'Catch an invalid parameter', args:{data:_CXDATA, config:{graphType:'Bar', notARealParam:true}}}
  ],
  render_canvasxpress_config: [
    {label:'Render a Bar chart to PNG', args:{data:_CXDATA, config:{graphType:'Bar'}, width:800, height:500}}
  ],
  convert_plotly_to_canvasxpress: [
    {label:'Convert a Plotly bar figure', args:{figure_json:{data:[{type:'bar', x:['A','B','C'], y:[4,7,3]}], layout:{title:'Demo'}}}}
  ],
  convert_highcharts_to_canvasxpress: [
    {label:'Convert a Highcharts column chart', args:{options:{chart:{type:'column'}, title:{text:'Demo'}, xAxis:{categories:['A','B','C']}, series:[{name:'Series', data:[4,7,3]}]}}}
  ],
  convert_seaborn_to_canvasxpress: [
    {label:'Convert a seaborn boxplot', args:{kind:'boxplot', data:{columns:['day','bill'], records:[['Fri',10],['Fri',12],['Sat',20],['Sat',22]]}, options:{x:'day', y:'bill'}}}
  ],
  convert_scanpy_to_canvasxpress: [
    {label:'Convert a scanpy UMAP', args:{kind:'umap', payload:{coords:[[0.1,1.2],[2.0,0.3],[1.1,2.2]], color:['a','b','a'], color_name:'cluster'}}}
  ],
  upload_canvasxpress_file: [
    {label:'Upload a small CSV (click Run to send)', run:false, args:{name:'demo.csv', text:'Gene,S1,S2\nBRCA1,1.2,2.3\nTP53,0.9,1.8'}}
  ],
  reconstruct_figure_from_url: [
    {label:'Reconstruct figure 1 from an article URL', run:false, args:{url:'https://www.example.com/article', figure:1}}
  ],
  reconstruct_figure_from_image: [
    {label:'Reconstruct from a chart image (paste base64, then Run)', run:false, args:{media_type:'image/png', caption:'bar chart of sales by region'}}
  ],
  generate_km_config: [
    {label:'Kaplan-Meier survival by treatment arm',
     args:{description:'Overall survival by treatment arm',
       data:[["Patient","Time","Status","Arm"],["P1",5,1,"A"],["P2",8,0,"A"],["P3",3,1,"B"],["P4",12,1,"B"],["P5",7,0,"A"],["P6",9,1,"B"],["P7",4,1,"B"],["P8",11,0,"A"]]}}
  ],
  query_canvasxpress_params: [
    {label:'Parameters for a Scatter2D', args:{graph_type:'Scatter2D'}},
    {label:'Define the colorScheme parameter', args:{param_name:'colorScheme'}}
  ],
  get_axes_info: [
    {label:'Axis rules for a Bar chart', args:{graph_type:'Bar'}},
    {label:'Axis rules for a Heatmap', args:{graph_type:'Heatmap'}}
  ],
  annotate_semantic_types: [
    {label:'Annotate clinical columns', args:{headers:["Patient","Age","Response","Dose"], data:[["P1",45,"CR",10],["P2",60,"PR",20],["P3",52,"SD",15]]}}
  ],
  select_canvasxpress_chart: [
    {label:'Recommend a chart for AE counts by arm', args:{intent:'AE counts by SOC across treatment arms', column_types:{SOC:'string', Arm:'string', Count:'numeric'}}}
  ],
  list_chart_types: [
    {label:'List every supported chart type', args:{}}
  ],
  explain_config_property: [
    {label:'Explain colorScheme', args:{property:'colorScheme'}},
    {label:'Explain graphOrientation', args:{property:'graphOrientation'}}
  ],
  explain_canvasxpress_r: [
    {label:'Use CanvasXpress in Shiny', args:{topic:'shiny'}}
  ],
  explain_canvasxpress_ggplot: [
    {label:'ggplot2 → CanvasXpress: supported geoms', args:{topic:'geoms'}},
    {label:'ggplot2 conversion overview', args:{topic:'overview'}}
  ],
  compose_canvasxpress_dashboard: [
    {label:'Two-panel clinical dashboard', args:{title:'Clinical Overview', columns:2, panels:[
      {title:'Adverse events', data:_BARMAT, config:{graphType:'Bar'}},
      {title:'Expression', data:[["Gene","S1","S2","S3"],["BRCA1",1.2,2.3,0.5],["TP53",0.9,1.8,2.1],["EGFR",2.2,0.3,1.5]], config:{graphType:'Heatmap'}}
    ]}}
  ],
  suggest_canvasxpress_dashboard: [
    {label:'Suggest a dashboard from CSV', args:{title:'Sales', csv:'Region,Revenue,Units,Quarter\nNA,120,30,Q1\nEU,98,22,Q1\nNA,140,35,Q2\nEU,110,27,Q2\nAPAC,90,19,Q1\nAPAC,105,24,Q2'}}
  ],
  get_canvasxpress_dashboard_result: [
    {label:'Fetch a held result by id', run:false, args:{result_id:'<result_id from suggest/compose>'}}
  ],
  validate_dashboard_spec: [
    {label:'Validate a dashboard spec', args:{spec:_SPEC}}
  ],
  publish_canvasxpress_dashboard: [
    {label:'Publish a dashboard (click Run to publish)', run:false, args:{spec:_SPEC, visibility:'unlisted'}}
  ],
  explain_canvasxpress_dashboards: [
    {label:'Dashboards overview', args:{topic:'overview'}},
    {label:'Dashboard spec format', args:{topic:'spec'}}
  ],
  get_minimal_parameters: [
    {label:'Minimal parameters for a Heatmap', args:{graph_type:'Heatmap'}},
    {label:'Minimal parameters for a Bar', args:{graph_type:'Bar'}}
  ],
  create_map_config: [
    {label:'US states choropleth of cases', args:{map_id:'USAStates', color_scheme:'YlOrRd', color_by:'Cases', data:[["State","Cases"],["CA",120],["NY",98],["TX",110],["FL",85],["WA",60],["IL",72],["GA",64],["OH",58]]}},
    {label:'World map of a metric', args:{map_id:'World', color_scheme:'Blues', color_by:'Value', data:[["Country","Value"],["USA",120],["CAN",80],["MEX",60],["BRA",95],["GBR",70],["FRA",65],["DEU",88],["CHN",130]]}}
  ],
  create_locus_config: [
    {label:'LocusZoom association plot', args:{data:[["SNP","CHR","POS","P"],["rs1",1,1000,0.2],["rs2",1,2000,0.001],["rs3",1,3000,0.05],["rs4",1,4000,0.3],["rs5",1,5000,0.0005]], chrom:'CHR', pos:'POS', p:'P', labs:'SNP'}}
  ]
};

function esc(s){ return String(s==null?'':s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c];}); }
// Pretty, syntax-highlighted JSON for the Config / Full-response panes.
function prettyJson(obj){
  var json;
  try{ json = JSON.stringify(obj, null, 2); }catch(e){ json = String(obj); }
  if (json === undefined) json = String(obj);
  json = json.replace(/[&<>]/g, function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;'}[c];});
  return json.replace(/("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)/g, function(m){
    var cls='cx-j-num';
    if(/^"/.test(m)){ cls = /:$/.test(m) ? 'cx-j-key' : 'cx-j-str'; }
    else if(/true|false/.test(m)){ cls='cx-j-bool'; }
    else if(/null/.test(m)){ cls='cx-j-null'; }
    return '<span class="'+cls+'">'+m+'</span>';
  });
}
function prettyName(n){ return String(n).replace(/_/g,' ').replace(/\b\w/g,function(m){return m.toUpperCase();}); }
function titleOf(t){ return (t.annotations && t.annotations.title) || prettyName(t.name); }
function categoryOf(t){
  if (t.meta && t.meta.category) return t.meta.category;
  var ttl = (t.annotations && t.annotations.title) || prettyName(t.name);
  return String(ttl).split(/\s+/)[0] || 'Tools';
}
// Small per-category icons for the rail (echoes the dashboards nav's icon+label rows).
var CAT_ICON = {
  Featured:'⭐', Annotate:'🏷️', CanvasXpress:'📘', Compose:'🧩',
  Convert:'🔄', Create:'✨', Dashboards:'📊', Explain:'💡',
  Generate:'⚡', Get:'📥', List:'📋', Publish:'🚀',
  Reconstruct:'🖼️', Render:'🎨', Search:'🔍', Select:'🎯',
  Suggest:'💬', Upload:'📤', Validate:'✅', ggplot:'📈'
};
function iconFor(t){
  if (t.name===CURATED.create) return '✨';     // ✨
  if (t.name===CURATED.transform) return '✏️'; // ✏️
  return CAT_ICON[categoryOf(t)] || '🔧';  // 🔧
}

// Theme follows the site / CanvasXpress toolbar (html[data-bs-theme]); no own toggle.

// ── schema-driven form ─────────────────────────────────────────────────────
function effSpec(spec){
  // Optional params arrive as anyOf/oneOf [T, null] with no top-level type; resolve
  // to the first non-null branch so the control reflects the real type/enum.
  var branches = spec.anyOf || spec.oneOf;
  if (branches){
    for (var i=0;i<branches.length;i++){ if (branches[i] && branches[i].type!=='null') return branches[i]; }
  }
  return spec;
}
function controlFor(name, spec, required){
  var eff = effSpec(spec);
  var type = eff.type || (eff.enum ? 'string' : 'string');
  var enumVals = eff.enum;
  var id = 'f-'+name;
  var html = '<label for="'+id+'">'+esc(name)+(required?'<span class="req">*</span>':'')+'</label>';
  var def = spec.default!=null ? spec.default : eff.default;
  if (enumVals){
    html += '<select id="'+id+'" data-ptype="enum">';
    html += '<option value="">— choose —</option>';
    enumVals.forEach(function(opt){
      var sel = (def!=null && String(def)===String(opt)) ? ' selected' : '';
      html += '<option value="'+esc(opt)+'"'+sel+'>'+esc(opt)+'</option>';
    });
    html += '</select>';
  } else if (type==='boolean'){
    var ck = def===true ? ' checked' : '';
    html += '<div><input type="checkbox" id="'+id+'" data-ptype="boolean"'+ck+'> <span style="font-size:.82rem">enabled</span></div>';
  } else if (type==='integer' || type==='number'){
    html += '<input type="number" id="'+id+'" data-ptype="'+type+'"'+(def!=null?(' value="'+esc(def)+'"'):'')+'>';
  } else if (type==='array' || type==='object'){
    var ph = type==='array' ? '[ … ]  (JSON)' : '{ … }  (JSON)';
    var preset = def!=null ? JSON.stringify(def) : '';
    html += '<textarea id="'+id+'" data-ptype="json" placeholder="'+esc(ph)+'">'+esc(preset)+'</textarea>';
    if (name==='data' || name==='headers'){
      html += '<button type="button" class="btn-ghost cx-csv" data-target="'+id+'" style="margin-top:4px">Paste CSV →</button>';
    }
  } else if (name==='csv' || name==='text' || /\bCSV\b|multi-line|multiline|newline/i.test(spec.description||'')) {
    // Multi-line string (e.g. CSV body): a text input would strip the newlines.
    html += '<textarea id="'+id+'" data-ptype="string" rows="5">'+(def!=null?esc(def):'')+'</textarea>';
  } else {
    html += '<input type="text" id="'+id+'" data-ptype="string"'+(def!=null?(' value="'+esc(def)+'"'):'')+'>';
  }
  var desc = spec.description;
  if (desc){ html += '<p class="help">'+esc(desc)+'</p>'; }
  else { html += '<p class="help missing">(no description)</p>'; }
  return html;
}

function renderPanel(tool, opts){
  opts = opts || {};
  currentTool = tool;
  var el = document.getElementById('cx-panel');
  var schema = tool.inputSchema || {};
  var props = schema.properties || {};
  var required = schema.required || [];
  var html = '<div class="panel-scroll">';
  // Title + description live in the context toolbar now (set by select()).
  if (opts.examples && EXAMPLES[tool.name]){
    html += '<div class="ex-title">Examples</div>';
    html += '<div class="chips">';
    EXAMPLES[tool.name].forEach(function(ex){ html += '<span class="chip cx-example">'+esc(ex.label||'Example')+'</span>'; });
    html += '</div>';
  }
  html += '<form id="cx-form">';
  var order = Object.keys(props);
  order.sort(function(a,b){ return (required.indexOf(b)>-1?1:0)-(required.indexOf(a)>-1?1:0); });
  order.forEach(function(k){ html += controlFor(k, props[k], required.indexOf(k)>-1); });
  if (!order.length) html += '<p class="help">This tool takes no arguments.</p>';
  html += '</form>';
  html += '</div>';  // .panel-scroll
  // Run/Reset pinned to the bottom of the panel (submit via the form= attribute,
  // so the bar can live outside the scrolling form — the dashboards composer pattern).
  html += '<div class="panel-actions">'
       + '<button type="submit" form="cx-form" class="btn-primary">Run '+esc(titleOf(tool))+'</button>'
       + '<button type="button" class="btn-secondary" id="cx-reset">Reset</button></div>';
  el.innerHTML = html;

  document.querySelectorAll('#cx-panel .cx-example').forEach(function(c, idx){
    c.addEventListener('click', function(){
      var ex = (EXAMPLES[tool.name]||[])[idx]; if(!ex) return;
      var args = ex.args || {};
      Object.keys(args).forEach(function(k){
        var el = document.getElementById('f-'+k); if(!el) return;
        var v = args[k];
        if (el.getAttribute('data-ptype')==='boolean'){ el.checked = !!v; }
        else if (v!==null && typeof v==='object'){ el.value = JSON.stringify(v); }
        else { el.value = String(v); }
      });
      if (ex.run!==false){ runTool(tool); }   // auto-run so the result/graph appears
      else {
        var f = document.getElementById('f-description') || document.getElementById('f-instruction') || document.querySelector('#cx-form input,#cx-form textarea');
        if (f) f.focus();
      }
    });
  });
  document.querySelectorAll('#cx-panel .cx-csv').forEach(function(b){
    b.addEventListener('click', function(){
      var ta = document.getElementById(b.dataset.target);
      var csv = prompt('Paste CSV (comma-separated, one row per line):');
      if (csv==null) return;
      var rows = csv.trim().split(/\r?\n/).map(function(r){
        return r.split(',').map(function(c){ var n=Number(c); return (c.trim()!=='' && !isNaN(n))?n:c.trim(); });
      });
      ta.value = JSON.stringify(b.dataset.target==='f-headers' ? rows[0] : rows);
    });
  });
  document.getElementById('cx-reset').addEventListener('click', function(){ renderPanel(tool, opts); });
  document.getElementById('cx-form').addEventListener('submit', function(e){ e.preventDefault(); runTool(tool); });
  if (!opts.keepHash){ try{ if (/^[A-Za-z0-9_]+$/.test(tool.name)) location.hash = tool.name; }catch(e){} }
}

function collectArgs(tool){
  var props = (tool.inputSchema||{}).properties || {};
  var args = {};
  Object.keys(props).forEach(function(k){
    var el = document.getElementById('f-'+k); if(!el) return;
    var pt = el.getAttribute('data-ptype');
    if (pt==='boolean'){ if (el.checked) args[k]=true; return; }
    var raw = (el.value!=null?el.value:'').trim();
    if (raw==='') return;
    if (pt==='integer'){ args[k]=parseInt(raw,10); }
    else if (pt==='number'){ args[k]=parseFloat(raw); }
    else if (pt==='json'){ try{ args[k]=JSON.parse(raw); }catch(err){ throw new Error('Field "'+k+'" must be valid JSON: '+err.message); } }
    else { args[k]=raw; }
  });
  return args;
}

function resetPreview(){
  // Preview panel stays visible; reset it to its empty state until a tool is run.
  document.getElementById('cx-right').style.display='flex';
  var pvbody=document.querySelector('#cx-right .pv-body'); if(pvbody) pvbody.style.display='flex';
  document.getElementById('cx-empty').style.display='';
  var wrap=document.getElementById('cx-preview-wrap'); wrap.style.display='none'; wrap.innerHTML='';
  document.getElementById('cx-foot').style.display='none';
  document.getElementById('cx-result-badges').innerHTML='';
  document.getElementById('cx-pv-title').textContent='Live preview';
}

function showPanel(){ document.getElementById('cx-right').style.display='flex'; colHeights(); }

function runTool(tool){
  var badges=document.getElementById('cx-result-badges');
  var foot=document.getElementById('cx-foot');
  var args;
  try{ args=collectArgs(tool); }
  catch(err){ showPanel(); foot.style.display='block'; badges.innerHTML='<span class="err">'+esc(err.message)+'</span>'; return; }
  lastArgs = args;  // preview falls back to these when a tool returns config without data
  var url = BASE + '/call/' + tool.name;
  document.getElementById('cx-share').textContent = url;
  document.getElementById('cx-pv-title').textContent = titleOf(tool);
  showPanel();
  badges.innerHTML='<span class="help">Running…</span>';
  fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(args)})
    .then(function(r){ return r.json().then(function(j){ return {ok:r.ok, j:j}; }); })
    .then(function(x){ renderResult(tool, x); })
    .catch(function(err){ foot.style.display='block'; badges.innerHTML='<span class="err">Request failed: '+esc(err.message)+'</span>'; });
}

function renderResult(tool, x){
  var badges=document.getElementById('cx-result-badges');
  var foot=document.getElementById('cx-foot');
  var empty=document.getElementById('cx-empty');
  var wrap=document.getElementById('cx-preview-wrap');
  var pvbody=document.querySelector('#cx-right .pv-body');
  var res = x.j && x.j.result;
  showPanel();
  foot.style.display='block';
  document.getElementById('cx-pv-title').textContent = titleOf(tool);
  document.getElementById('cx-response-pre').innerHTML = prettyJson(x.j);
  if (!x.ok || (x.j && x.j.error)){
    badges.innerHTML='<span class="err">'+esc((x.j&&x.j.error)||'Error')+'</span>';
    document.getElementById('cx-config-drawer').style.display='none';
    if(pvbody) pvbody.style.display='none'; wrap.style.display='none'; wrap.innerHTML='';
    return;
  }
  var b='';
  if (res && (res.valid!==undefined || res.ok!==undefined)){
    var good = res.valid!==undefined ? res.valid : res.ok;
    b += '<span class="badge '+(good?'valid':'invalid')+'">'+(good?'valid':'invalid')+'</span>';
  }
  var warns = res && (res.warnings || (res.param_warnings && res.param_warnings.warnings));
  if (warns && warns.length) b += '<span class="badge warn">'+warns.length+' warning'+(warns.length>1?'s':'')+'</span>';

  var cfg = (res && res.config) || lastArgs.config;
  var data = (res && res.data) || lastArgs.data;
  var cdrawer = document.getElementById('cx-config-drawer');
  if (cfg){ cdrawer.style.display=''; document.getElementById('cx-config-pre').innerHTML = prettyJson(cfg); }
  else { cdrawer.style.display='none'; }

  if (data && cfg && typeof CanvasXpress!=='undefined'){
    if(pvbody) pvbody.style.display='flex';
    var phone = (window.innerWidth || 1030) < 500;
    empty.style.display='none'; wrap.style.display = phone ? 'flex' : 'block';
    // Size the canvas to the available space so the figure fits narrow viewports
    // instead of overflowing. On phones (<500px) the CSS gives the preview a tall
    // box with an even margin, so fill it in BOTH width and height; otherwise keep
    // the ~1030:440 ratio (width capped at 1030).
    var availW = Math.max(240, Math.floor(wrap.clientWidth || 1030));
    var cw, ch;
    if (phone){
      cw = availW;
      ch = Math.max(260, Math.floor(wrap.clientHeight || Math.round(cw * 440 / 1030)));
    } else {
      cw = Math.min(1030, availW);
      ch = Math.round(cw * 440 / 1030);
    }
    wrap.innerHTML='<canvas id="cx-live" width="'+cw+'" height="'+ch+'"></canvas>';
    try{ new CanvasXpress({renderTo:'cx-live', data:data, config:cfg}); }
    catch(e){ wrap.innerHTML='<p class="err">Could not render preview: '+esc(e.message)+'</p>'; empty.style.display='none'; }
    badges.innerHTML = b;
  } else {
    // No chart for this tool: hide the preview area, keep the result drawers.
    if(pvbody) pvbody.style.display='none'; empty.style.display='none'; wrap.style.display='none'; wrap.innerHTML='';
    badges.innerHTML = b || '<span class="help">Done — see Full response.</span>';
  }
}

// ── tool list / intents ─────────────────────────────────────────────────────
function renderList(){
  var q = (document.getElementById('cx-search').value||'').toLowerCase();
  var list = document.getElementById('cx-tool-list');
  var match = function(t){ return !q || (t.name+' '+titleOf(t)+' '+(t.description||'')).toLowerCase().indexOf(q)>-1; };
  var rowHtml = function(t){
    var act = currentTool && currentTool.name===t.name ? ' active':'';
    return '<div class="tool-row'+act+'" data-name="'+esc(t.name)+'">'
         + '<span class="t-ico">'+iconFor(t)+'</span>'
         + '<div class="t-main">'
         + '<div class="t-name">'+esc(titleOf(t))+'</div>'
         + '<div class="t-desc">'+(t.description?esc(t.description):'<span class="err">(no description)</span>')+'</div>'
         + '</div></div>';
  };
  var html='';
  // Featured: the two curated intents, pinned at the top of the rail.
  var feats=[CURATED.create, CURATED.transform].map(function(n){return TOOL_BY_NAME[n];}).filter(Boolean).filter(match);
  if (feats.length){ html+='<div class="cat">Featured</div>'; feats.forEach(function(t){ html+=rowHtml(t); }); }
  // Everything else, grouped by category.
  var rest=TOOLS.filter(function(t){ return t.name!==CURATED.create && t.name!==CURATED.transform && match(t); });
  var cats={}, order=[];
  rest.forEach(function(t){ var c=categoryOf(t); if(!cats[c]){cats[c]=[];order.push(c);} cats[c].push(t); });
  order.sort();
  order.forEach(function(c){
    html += '<div class="cat">'+esc(c)+'</div>';
    cats[c].forEach(function(t){ html += rowHtml(t); });
  });
  if (!html) html='<p class="help">No tools match.</p>';
  list.innerHTML = html;
  document.querySelectorAll('#cx-tool-list .tool-row').forEach(function(row){
    row.addEventListener('click', function(){ select(row.dataset.name); });
  });
}

function select(name){
  var t = TOOL_BY_NAME[name]; if(!t) return;
  var curated = name===CURATED.create || name===CURATED.transform;
  document.getElementById('cx-tb-title').textContent = titleOf(t);
  var desc = document.getElementById('cx-tb-desc');
  if (t.description){ desc.textContent = t.description; desc.classList.remove('err'); }
  else { desc.innerHTML = '<span class="err">(no description)</span>'; }
  renderPanel(t, {examples: !!EXAMPLES[t.name]});
  resetPreview();
  renderList();
  colHeights();
}

// Sidebar + sticky column heights/offsets are now pure CSS (calc off --cx-nav), so
// there is no JS measurement to race with stylesheet loading. Kept as a no-op for
// the existing callers.
function colHeights(){}

// Resizer: drag to set the parameters-panel width (persisted).
(function(){
  var res = document.getElementById('cx-resizer'); if(!res) return;
  var dragging = false;
  try{ var saved = localStorage.getItem('cx-params-w'); if(saved) document.documentElement.style.setProperty('--cx-params-w', saved); }catch(e){}
  res.addEventListener('mousedown', function(e){ dragging = true; e.preventDefault(); document.body.style.userSelect='none'; });
  window.addEventListener('mousemove', function(e){
    if(!dragging) return;
    var panel = document.getElementById('cx-panel');
    var left = panel.getBoundingClientRect().left;
    var w = Math.max(320, Math.min(760, e.clientX - left));
    document.documentElement.style.setProperty('--cx-params-w', w + 'px');
  });
  window.addEventListener('mouseup', function(){
    if(!dragging) return; dragging=false; document.body.style.userSelect='';
    try{ localStorage.setItem('cx-params-w', getComputedStyle(document.documentElement).getPropertyValue('--cx-params-w').trim()); }catch(e){}
  });
})();

document.getElementById('cx-search').addEventListener('input', renderList);

// ── install / self-host panel (P3) ─────────────────────────────────────────
function renderInstall(){
  var el=document.getElementById('run-your-own');
  var cfg = '{\n  "mcpServers": {\n    "canvasxpress": {\n      "url": "https://canvasxpress.org/mcp"\n    }\n  }\n}';
  var quick = 'git clone https://github.com/neuhausi/canvasxpress-mcp\n'
    + 'cd canvasxpress-mcp\n'
    + 'pip install -r requirements.txt        # full pinned env\n'
    + '# or a smaller install: pip install -e ".[anthropic]"  (openai|gemini|bedrock|ollama; add render for PNG, figure for figure reconstruction)';
  el.innerHTML =
    '<h2>Run your own</h2>'
    + '<p class="tool-intro">This page talks to a hosted CanvasXpress MCP server. You can point a client at it, or run your own.</p>'
    + '<ul style="font-size:.86rem;line-height:1.7;margin:4px 0 10px;padding-left:20px">'
    + '<li><b>Hosted endpoint</b> (zero install): <a href="https://canvasxpress.org/mcp">https://canvasxpress.org/mcp</a> — <code>https://canvasxpress.org/mcp</code></li>'
    + '<li><b>Public source:</b> <a href="https://github.com/neuhausi/canvasxpress-mcp">https://github.com/neuhausi/canvasxpress-mcp</a></li>'
    + '<li><b>MCP Registry:</b> <a href="https://registry.modelcontextprotocol.io/?search=org.canvasxpress/mcp">org.canvasxpress/mcp</a></li>'
    + '</ul>'
    + '<label>Quickstart</label><pre id="cx-quick">'+esc(quick)+'</pre>'
    + '<button type="button" class="btn-ghost" id="cx-copy-quick" style="margin-top:6px">Copy</button>'
    + '<label style="margin-top:14px">MCP client config (hosted endpoint)</label><pre id="cx-clientcfg">'+esc(cfg)+'</pre>'
    + '<button type="button" class="btn-ghost" id="cx-copy-cfg" style="margin-top:6px">Copy</button>';
  document.getElementById('cx-copy-quick').addEventListener('click', function(){ copyText(quick, this); });
  document.getElementById('cx-copy-cfg').addEventListener('click', function(){ copyText(cfg, this); });
}
function copyText(txt, btn){
  try{ navigator.clipboard.writeText(txt); var o=btn.textContent; btn.textContent='Copied!'; setTimeout(function(){btn.textContent=o;},1200); }catch(e){}
}
document.getElementById('cx-copy-share').addEventListener('click', function(){ copyText(document.getElementById('cx-share').textContent, this); });

// Install / self-host overlay open/close.
(function(){
  var ov=document.getElementById('cx-install-overlay');
  function open(e){ if(e) e.preventDefault(); ov.classList.add('open'); }
  function close(){ ov.classList.remove('open'); }
  document.getElementById('cx-install-link').addEventListener('click', open);
  document.getElementById('cx-install-close').addEventListener('click', close);
  document.getElementById('cx-install-backdrop').addEventListener('click', close);
  window.addEventListener('keydown', function(e){ if(e.key==='Escape') close(); });
})();

// ── real site chrome (P2): fetch the build-emitted partial, inject same-origin ──
function fetchChrome(){
  fetch('/partials/site-chrome.html')
    .then(function(r){ if(!r.ok) throw new Error('no partial'); return r.text(); })
    .then(function(html){
      var doc = new DOMParser().parseFromString(html, 'text/html');
      var head = doc.querySelector('#cx-site-head');
      if (head && head.content){
        // Clone links/styles directly, but RE-CREATE <script> elements so they actually
        // execute (cloned/template scripts do not run) — this is what wires up the site
        // style picker (cxSetSiteTheme) and Bootstrap on /ui.
        var kids = head.content.childNodes;
        for (var i=0;i<kids.length;i++){
          var n = kids[i];
          if (n.nodeType===1 && n.tagName==='SCRIPT'){
            var s = document.createElement('script');
            if (n.src){ s.src = n.src; } else { s.textContent = n.textContent; }
            document.head.appendChild(s);
          } else {
            document.head.appendChild(n.cloneNode(true));
          }
        }
      }
      var nav = doc.querySelector('#cx-site-navbar');
      var foot = doc.querySelector('#cx-site-footer');
      if (nav){ document.getElementById('site-nav').innerHTML = nav.innerHTML; }
      if (foot){ document.getElementById('site-foot').innerHTML = foot.innerHTML; }
      colHeights();  // injected chrome shifts the layout's top offset
    })
    .catch(function(){ /* offline / local dev: keep the page's own minimal header */ });
}

// ── boot ─────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', function(){
  fetchChrome();
  renderInstall();
  fetch(BASE + '/tools')
    .then(function(r){ return r.json(); })
    .then(function(j){
      TOOLS = (j && j.tools) || [];
      TOOLS.forEach(function(t){ TOOL_BY_NAME[t.name]=t; });
      renderList();
      var hash = (location.hash||'').replace(/^#/,'');
      if (hash && TOOL_BY_NAME[hash]){ select(hash); }
      else if (TOOL_BY_NAME[CURATED.create]) { select(CURATED.create); }
    })
    .catch(function(err){
      document.getElementById('cx-panel').innerHTML='<p class="err">Could not load tools from /tools: '+esc(err.message)+'</p>';
    });
});
</script>
</body>
</html>
"""


def _cx_response(result: dict, cx: dict, status: int = 200) -> Response:
    """
    Return either a JSONP or plain JSON response depending on whether the
    CanvasXpress 'callback' parameter was present in the request.

    JSONP format (used by CanvasXpress askLLM() script-tag injection):
        CanvasXpress.callbackLLM({...json...});
        Content-Type: application/javascript

    Plain JSON (used by fetch() / REST clients):
        {...json...}
        Content-Type: application/json

    Also enriches the result with the fields callbackLLM expects:
        success, prompt, datetime, target, client
    """
    import re
    from datetime import datetime, timezone

    # Enrich with CanvasXpress-expected fields
    result.setdefault("success", result.get("valid", True))
    if cx.get("prompt"):
        result.setdefault("prompt", cx["prompt"])
    if cx.get("target"):
        result["target"] = cx["target"]
    if cx.get("client"):
        result["client"] = cx["client"]
    result["datetime"] = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")

    callback = cx.get("callback", "").strip()
    if callback:
        # Sanitise callback name — allow only alphanumeric, dots, underscores
        safe_cb = re.sub(r"[^a-zA-Z0-9_.]", "", callback)
        body = f"{safe_cb}({json.dumps(result)});".encode("utf-8")
        return Response(
            content=body,
            status_code=status,
            media_type="application/javascript; charset=utf-8",
            headers={} if STRICT_REST else {"Access-Control-Allow-Origin": "*"},
        )
    return JSONResponse(result, status_code=status)


async def _offload(fn, *args, **kwargs):
    """Run a blocking tool/LLM call on a worker thread so it cannot stall the event loop.

    asyncio.to_thread copies the current context, so per-request ContextVars carry over.
    """
    return await asyncio.to_thread(fn, *args, **kwargs)


@mcp.custom_route("/generate", methods=["GET", "POST"])
async def rest_generate(request: Request) -> Response:
    """
    REST / JSONP endpoint for generate_canvasxpress_config.

    JSON  (fetch):  GET /generate?description=Violin+plot&headers=Gene,Expr
    JSONP (script): GET /generate?callback=CanvasXpress.callbackLLM&target=myChart
                        &description=...&headers=...&column_types=Gene=string,Expr=numeric
                        &temperature=0&client_id=...

    Query / body parameters:
      description   (str, required) — plain English chart description. Alias: prompt, q.
      headers       (str)           — comma-separated column names, or JSON array.
      data          (str)           — JSON array of arrays (first row = header row).
      column_types  (str)           — "Col=type, …" or JSON object. Alias: types.
      temperature   (float)         — 0.0–1.0, default 0.
      callback      (str)           — JSONP callback (CanvasXpress.callbackLLM).
      target        (str)           — CanvasXpress chart target ID (passed through).
      client_id     (str)           — CanvasXpress client ID (passed through as 'client').
    """
    kwargs, status, err = await _kwargs_from_request(request, require_description=True)
    cx = kwargs.pop("_cx", {})
    if status != 200:
        return _cx_response({"error": err, "success": False}, cx, status)
    try:
        result = await _offload(generate_canvasxpress_config, **kwargs)
    except Exception as exc:
        log.exception("REST /generate error")
        return _cx_response({
            "config": {}, "valid": False, "success": False,
            "warnings": ["Could not generate configuration: " + str(exc)],
            "invalid_refs": {}, "headers_used": [], "types_used": {}, "removed_params": [],
        }, cx, 200)
    return _cx_response(result, cx)


@mcp.custom_route("/modify", methods=["GET", "POST"])
async def rest_modify(request: Request) -> Response:
    """
    REST / JSONP endpoint for modify_canvasxpress_config.

    GET  /modify?config={"graphType":"Bar",...}&instruction=add+a+title
    POST /modify   (JSON body with same keys)

    Query / body parameters:
      config        (str|obj, required) — existing CanvasXpress JSON config.
      instruction   (str, required)     — plain English modification instruction.
      headers       (str)               — optional comma-separated column names.
      data          (str)               — optional JSON array of arrays.
      column_types  (str)               — optional "Col=type,…" or JSON object.
      temperature   (float)             — 0.0–1.0, default 0.
      callback      (str)               — JSONP callback name.
      target        (str)               — CanvasXpress chart target ID (passed through).
      client_id     (str)               — CanvasXpress client ID (passed through).
    """
    kwargs, status, err = await _kwargs_from_request(request, require_description=False)
    cx = kwargs.pop("_cx", {})
    if status != 200:
        return _cx_response({"error": err, "success": False}, cx, status)
    if "config" not in kwargs:
        return _cx_response({"error": "'config' is required", "success": False}, cx, 400)
    if "instruction" not in kwargs:
        return _cx_response({"error": "'instruction' is required", "success": False}, cx, 400)
    try:
        result = await _offload(modify_canvasxpress_config, **kwargs)
    except Exception as exc:
        log.exception("REST /modify error")
        return _cx_response({
            "config": {}, "valid": False, "success": False,
            "warnings": ["Could not modify configuration: " + str(exc)],
            "invalid_refs": {}, "headers_used": [], "types_used": {}, "removed_params": [],
        }, cx, 200)
    return _cx_response(result, cx)


@mcp.custom_route("/action", methods=["GET", "POST"])
async def rest_action(request: Request) -> Response:
    """
    REST / JSONP endpoint for action_canvasxpress_config (Direction B).

    GET  /action?instruction=sort+descending&gog_state={...}
    POST /action   (JSON body with same keys)

    Query / body parameters:
      instruction   (str, required)  — plain English description of the change.
      gog_state     (str|obj)        — current EGoG state snapshot from the chart.
      gog_history   (str|arr)        — last N { type, timestamp } pairs from the action log.
      headers       (str)            — optional comma-separated column names.
      column_types  (str)            — optional "Col=type,…" or JSON object.
      temperature   (float)          — 0.0–1.0, default 0.
      callback      (str)            — JSONP callback name.
      target        (str)            — CanvasXpress chart target ID (passed through).
      client_id     (str)            — CanvasXpress client ID (passed through).

    Returns a JSON (or JSONP) object with:
      action    (dict)   — single action descriptor { type, payload }
      actions   (list)   — list of action descriptors (when multiple are needed)
      valid     (bool)   — True when at least one valid action was produced
      warnings  (list)   — any parse/validation warnings
    """
    if request.method == "GET":
        p = dict(request.query_params)
    else:
        ct = request.headers.get("content-type", "")
        p = await request.json() if "application/json" in ct else dict(await request.form())

    cx: dict = {}
    if p.get("target",    "").strip(): cx["target"]   = p["target"].strip()
    if p.get("client_id", "").strip(): cx["client"]   = p["client_id"].strip()
    if p.get("callback",  "").strip(): cx["callback"] = p["callback"].strip()

    instruction = (p.get("instruction") or "").strip()
    if not instruction:
        return _cx_response({"error": "'instruction' is required", "success": False, "valid": False}, cx, 400)

    # gog_state — JSON string or object
    gog_state: dict = {}
    raw_gs = p.get("gog_state")
    if raw_gs:
        try:
            gog_state = json.loads(raw_gs) if isinstance(raw_gs, str) else raw_gs
        except (json.JSONDecodeError, TypeError):
            log.warning("REST /action: could not parse gog_state — proceeding without it")

    # gog_history — JSON string or list
    gog_history: list = []
    raw_gh = p.get("gog_history")
    if raw_gh:
        try:
            gog_history = json.loads(raw_gh) if isinstance(raw_gh, str) else raw_gh
        except (json.JSONDecodeError, TypeError):
            pass

    # headers
    headers: list[str] | None = None
    raw_headers = p.get("headers")
    if raw_headers and isinstance(raw_headers, str) and raw_headers.strip():
        v = raw_headers.strip()
        headers = json.loads(v) if v.startswith("[") else [h.strip() for h in v.split(",") if h.strip()]

    # column_types
    column_types: dict | None = None
    for key in ("column_types", "types"):
        if p.get(key, "").strip():
            column_types = _parse_col_types(p[key]) or None
            break

    # temperature
    temperature = 0.0
    if "temperature" in p:
        try:
            temperature = float(p["temperature"])
        except (ValueError, TypeError):
            pass

    try:
        result = await _offload(
            action_canvasxpress_config,
            instruction=instruction,
            gog_state=gog_state,
            gog_history=gog_history,
            headers=headers,
            column_types=column_types,
            temperature=temperature,
        )
    except Exception as exc:
        log.exception("REST /action error")
        return _cx_response({"valid": False, "success": False,
                              "warnings": ["Could not generate action: " + str(exc)]}, cx, 200)

    result["html"] = _result_to_html(result, "action")
    return _cx_response(result, cx)


@mcp.custom_route("/km", methods=["GET", "POST"])
async def rest_km(request: Request) -> Response:
    """REST endpoint for generate_km_config."""
    kwargs, status, err = await _kwargs_from_request(request, require_description=False)
    cx = kwargs.pop("_cx", {})
    if status != 200:
        return _cx_response({"error": err, "success": False}, cx, status)
    km_args = {}
    if "description" in kwargs: km_args["description"] = kwargs["description"]
    if "headers"     in kwargs: km_args["headers"]      = kwargs["headers"]
    if "data"        in kwargs: km_args["data"]         = kwargs["data"]
    if "config"      in kwargs: km_args["config"]       = kwargs["config"]
    if "temperature" in kwargs: km_args["temperature"]  = kwargs["temperature"]
    if not km_args:
        return _cx_response({"error": "At least one of description, headers, data, or config is required.", "success": False}, cx, 400)
    try:
        result = await _offload(generate_km_config, **km_args)
    except Exception as exc:
        log.exception("REST /km error")
        return _cx_response({"config": {}, "valid": False, "success": False,
            "warnings": ["Could not generate KM configuration: " + str(exc)],
            "errors": [], "suggestions": [], "column_detection": None}, cx, 200)
    return _cx_response(result, cx)


@mcp.custom_route("/params", methods=["GET", "POST"])
async def rest_params(request: Request) -> Response:
    """REST endpoint for query_canvasxpress_params."""
    if request.method == "GET":
        p = dict(request.query_params)
    else:
        ct = request.headers.get("content-type", "")
        p = await request.json() if "application/json" in ct else dict(await request.form())
    cx: dict = {}
    if p.get("target",    "").strip(): cx["target"]   = p["target"].strip()
    if p.get("client_id", "").strip(): cx["client"]   = p["client_id"].strip()
    if p.get("callback",  "").strip(): cx["callback"] = p["callback"].strip()
    try:
        result = query_canvasxpress_params(
            graph_type=p.get("graph_type") or None,
            param_name=p.get("param_name") or None,
            refresh=p.get("refresh", "").lower() == "true",
        )
    except Exception as exc:
        log.exception("REST /params error")
        return _cx_response({"error": str(exc), "success": False}, cx, 500)
    result["html"] = _result_to_html(result, "params")
    return _cx_response(result, cx)


def _ensure_embed_model() -> SentenceTransformer:
    """Load the shared sentence-transformers model on demand (warm after first call)."""
    global _embed_model
    if _embed_model is None:
        log.info("Loading embedding model: %s", EMBEDDING_MODEL)
        _embed_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embed_model


@mcp.custom_route("/embed", methods=["GET", "POST"])
async def rest_embed(request: Request) -> Response:
    """Embed text(s) with the shared model — used by the site-search index/query.

    GET  /embed?text=<one>        POST /embed  {"texts": ["a", "b", ...]}
    -> {"model": "...", "dim": N, "vectors": [[...], ...]}  (L2-normalized)
    """
    if request.method == "GET":
        p = dict(request.query_params)
        texts = [p["text"]] if p.get("text") else []
    else:
        ct = request.headers.get("content-type", "")
        body = await request.json() if "application/json" in ct else dict(await request.form())
        texts = body.get("texts") or ([body["text"]] if body.get("text") else [])
    texts = [t for t in texts if isinstance(t, str) and t.strip()]
    if not texts:
        return JSONResponse({"model": EMBEDDING_MODEL, "dim": EMBEDDING_DIM, "vectors": []})
    try:
        model = _ensure_embed_model()
        vectors = model.encode(texts, normalize_embeddings=True).tolist()
        return JSONResponse({"model": EMBEDDING_MODEL, "dim": EMBEDDING_DIM, "vectors": vectors})
    except Exception as exc:
        log.exception("REST /embed error")
        return JSONResponse({"error": str(exc), "vectors": []}, status_code=500)


@mcp.custom_route("/ask", methods=["POST"])
async def rest_ask(request: Request) -> Response:
    """Answer a documentation question from retrieved sources, via the shared LLM provider.

    The site-search endpoint does the retrieval (it owns the index) and POSTs the top hits here:
      POST /ask  {"question": "...", "sources": [{"title": "...", "url": "...", "text": "..."}]}
      -> {"answer": "... [1] ...", "model": "..."}
    Answers strictly from the numbered sources with inline [n] citations.
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"answer": None, "error": "invalid JSON body"}, status_code=400)
    question = (body.get("question") or "").strip()
    sources = body.get("sources") or []
    if not question or not sources:
        return JSONResponse({"answer": None})
    context = "\n\n".join(
        f"[{i + 1}] {s.get('title', '')} — {s.get('url', '')}\n{(s.get('text') or '')[:600]}"
        for i, s in enumerate(sources)
    )
    system = ("You are a CanvasXpress documentation assistant. Answer the question using ONLY the "
              "numbered sources below. Cite sources inline as [n]. If the answer is not in the "
              "sources, say you are not sure. Reply in plain prose — 2-3 sentences, no markdown "
              "headings, bold, or bullet lists.")
    user = f"Question: {question}\n\nSources:\n{context}"
    try:
        text, _usage = await _offload(llm_complete, system, user, temperature=0.0, max_tokens=400)
        return JSONResponse({"answer": text.strip(), "model": MODEL})
    except Exception as exc:
        log.exception("REST /ask error")
        return JSONResponse({"answer": None, "error": str(exc)}, status_code=500)


@mcp.custom_route("/axes", methods=["GET", "POST"])
async def rest_axes(request: Request) -> Response:
    """REST endpoint for get_axes_info."""
    if request.method == "GET":
        p = dict(request.query_params)
    else:
        ct = request.headers.get("content-type", "")
        p = await request.json() if "application/json" in ct else dict(await request.form())
    cx: dict = {}
    if p.get("target",    "").strip(): cx["target"]   = p["target"].strip()
    if p.get("client_id", "").strip(): cx["client"]   = p["client_id"].strip()
    if p.get("callback",  "").strip(): cx["callback"] = p["callback"].strip()
    gt = (p.get("graph_type") or "").strip()
    if not gt:
        return _cx_response({"error": "'graph_type' is required", "success": False}, cx, 400)
    try:
        result = get_axes_info(gt)
    except Exception as exc:
        log.exception("REST /axes error")
        return _cx_response({"error": str(exc), "success": False}, cx, 500)
    result["html"] = _result_to_html(result, "axes")
    return _cx_response(result, cx)


@mcp.custom_route("/select", methods=["GET", "POST"])
async def rest_select(request: Request) -> Response:
    """
    REST endpoint for select_canvasxpress_chart.

    Accepts either:
      - column_types  (explicit "Col=type,…" or JSON object)
      - data          (JSON array of arrays — first row is headers; types are inferred)
      or both (explicit column_types take precedence over inferred types).

    Query / body parameters:
      intent        (str, required) — plain English description of what you want to show.
      column_types  (str)           — "Col=type,…" or JSON object. Alias: types.
      data          (str|array)     — JSON array of arrays; first row = headers.
                                      Column types are inferred from the values.
      n_samples     (int)           — override row count (default: inferred from data).
    """
    if request.method == "GET":
        p = dict(request.query_params)
    else:
        ct = request.headers.get("content-type", "")
        p = await request.json() if "application/json" in ct else dict(await request.form())

    intent = (p.get("intent") or "").strip()
    # intent is optional — Layer 1 (structural) and Layer 2 (semantic column names)
    # work without it; intent only activates Layer 3 keyword boosts.

    cx: dict = {}
    if p.get("target",    "").strip(): cx["target"]   = p["target"].strip()
    if p.get("client_id", "").strip(): cx["client"]   = p["client_id"].strip()
    if p.get("callback",  "").strip(): cx["callback"] = p["callback"].strip()

    # --- resolve column_types and n_samples ---
    column_types: dict[str, str] = {}
    n_samples: int | None = None
    inferred_headers: list[str] = []
    type_source = "explicit"
    oncoprint_detected = False

    # 1. Parse data array if provided → infer types
    raw_data = p.get("data")
    category_cardinalities: dict[str, int] | None = None
    max_level_fractions: dict[str, float] | None = None
    if raw_data:
        try:
            data_arr = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
            inferred_types, inferred_headers, n_rows = _infer_column_types(data_arr)
            column_types = inferred_types
            n_samples = n_rows
            type_source = "inferred"
            # Value-level oncoprint detection. The structural scorer cannot tell a
            # gene x sample alteration matrix from a wide Heatmap by column types
            # alone, so sniff the cell values for the alteration vocabulary (same
            # signature the engine uses on drag-and-drop). When it matches and the
            # caller did not already name oncoprint, activate the Layer-3 boost by
            # appending the keyword to intent — identical to a user typing it.
            try:
                import cx_selector as _cxs_onco
                if _cxs_onco.looks_like_oncoprint(data_arr) and "oncoprint" not in intent.lower():
                    intent = (intent + " oncoprint").strip()
                    oncoprint_detected = True
            except Exception:
                pass
            # Compute cardinalities and dominant-level fractions for factor columns
            if data_arr and len(data_arr) > 1:
                headers_row = [str(h) for h in data_arr[0]]
                import cx_selector as _cxs_sel
                category_cardinalities = {}
                max_level_fractions: dict[str, float] = {}
                for col_idx, col_name in enumerate(headers_row):
                    if inferred_types.get(col_name, "") in _cxs_sel._FACTOR_ALIASES:
                        val_counts: dict[str, int] = {}
                        for row in data_arr[1:]:
                            if col_idx < len(row) and row[col_idx] is not None:
                                v = str(row[col_idx]).strip()
                                if v not in ("", "NA", "na", "nan", "NaN", "NULL", "null"):
                                    val_counts[v] = val_counts.get(v, 0) + 1
                        category_cardinalities[col_name] = len(val_counts)
                        if val_counts and n_rows > 0:
                            max_level_fractions[col_name] = max(val_counts.values()) / n_rows
        except Exception as exc:
            return _cx_response({"error": f"Could not parse 'data': {exc}", "success": False}, cx, 400)

    # 2. Explicit column_types override / supplement inferred types
    for key in ("column_types", "types"):
        raw_types = (p.get(key) or "").strip()
        if raw_types:
            explicit = _parse_col_types(raw_types)
            column_types.update(explicit)  # explicit wins
            type_source = "explicit" if not inferred_headers else "merged"
            break

    if not column_types:
        return _cx_response(
            {"error": "Provide 'column_types' (e.g. Gene=string,Expr=numeric) or 'data' (JSON array of arrays).", "success": False},
            cx, 400,
        )

    # 3. n_samples override
    try:
        if p.get("n_samples"):
            n_samples = int(p["n_samples"])
    except (ValueError, TypeError):
        pass

    llm_first = str(p.get("llm_first", "")).lower() in ("1", "true", "yes")

    try:
        result = await _offload(
            select_canvasxpress_chart,
            intent=intent,
            column_types=column_types,
            n_samples=n_samples,
            category_cardinalities=category_cardinalities,
            max_level_fractions=max_level_fractions,
            llm_first=llm_first,
        )
        # Annotate with provenance for transparency
        result["type_source"] = type_source
        if oncoprint_detected:
            result["oncoprint_detected"] = True
        if inferred_headers:
            result["headers_detected"] = inferred_headers
        result["target"] = cx.get("target", "")
        result["html"] = _result_to_html(result, "select_canvasxpress_chart")
    except Exception as exc:
        log.exception("REST /select error")
        return _cx_response({"error": str(exc), "success": False}, cx, 500)
    return _cx_response(result, cx)


@mcp.custom_route("/explain", methods=["GET", "POST"])
async def rest_explain(request: Request) -> Response:
    """REST endpoint for explain_config_property."""
    if request.method == "GET":
        p = dict(request.query_params)
    else:
        ct = request.headers.get("content-type", "")
        p = await request.json() if "application/json" in ct else dict(await request.form())
    cx: dict = {}
    if p.get("target",    "").strip(): cx["target"]   = p["target"].strip()
    if p.get("client_id", "").strip(): cx["client"]   = p["client_id"].strip()
    if p.get("callback",  "").strip(): cx["callback"] = p["callback"].strip()
    prop = (p.get("property") or "").strip()
    if not prop:
        return _cx_response({"error": "'property' is required", "success": False}, cx, 400)
    try:
        result = explain_config_property(prop)
    except Exception as exc:
        log.exception("REST /explain error")
        return _cx_response({"error": str(exc), "success": False}, cx, 500)
    resp = {"property": prop, "explanation": result}
    resp["html"] = _result_to_html(resp, "explain")
    return _cx_response(resp, cx)


@mcp.custom_route("/explain-r", methods=["GET", "POST"])
async def rest_explain_r(request: Request) -> Response:
    """REST endpoint for explain_canvasxpress_r."""
    if request.method == "GET":
        p = dict(request.query_params)
    else:
        ct = request.headers.get("content-type", "")
        p = await request.json() if "application/json" in ct else dict(await request.form())
    cx: dict = {}
    if p.get("target",    "").strip(): cx["target"]   = p["target"].strip()
    if p.get("client_id", "").strip(): cx["client"]   = p["client_id"].strip()
    if p.get("callback",  "").strip(): cx["callback"] = p["callback"].strip()
    try:
        result = explain_canvasxpress_r(topic=p.get("topic") or None)
    except Exception as exc:
        log.exception("REST /explain-r error")
        return _cx_response({"error": str(exc), "success": False}, cx, 500)
    result["html"] = _result_to_html(result, "explain-r")
    return _cx_response(result, cx)


@mcp.custom_route("/explain-ggplot", methods=["GET", "POST"])
async def rest_explain_ggplot(request: Request) -> Response:
    """REST endpoint for explain_canvasxpress_ggplot."""
    if request.method == "GET":
        p = dict(request.query_params)
    else:
        ct = request.headers.get("content-type", "")
        p = await request.json() if "application/json" in ct else dict(await request.form())
    cx: dict = {}
    if p.get("target",    "").strip(): cx["target"]   = p["target"].strip()
    if p.get("client_id", "").strip(): cx["client"]   = p["client_id"].strip()
    if p.get("callback",  "").strip(): cx["callback"] = p["callback"].strip()
    try:
        result = explain_canvasxpress_ggplot(topic=p.get("topic") or None)
    except Exception as exc:
        log.exception("REST /explain-ggplot error")
        return _cx_response({"error": str(exc), "success": False}, cx, 500)
    result["html"] = _result_to_html(result, "explain-ggplot")
    return _cx_response(result, cx)


@mcp.custom_route("/minimal-params", methods=["GET", "POST"])
async def rest_minimal_params(request: Request) -> Response:
    """REST endpoint for get_minimal_parameters."""
    if request.method == "GET":
        p = dict(request.query_params)
    else:
        ct = request.headers.get("content-type", "")
        p = await request.json() if "application/json" in ct else dict(await request.form())
    cx: dict = {}
    if p.get("target",    "").strip(): cx["target"]   = p["target"].strip()
    if p.get("client_id", "").strip(): cx["client"]   = p["client_id"].strip()
    if p.get("callback",  "").strip(): cx["callback"] = p["callback"].strip()
    gt = (p.get("graph_type") or "").strip()
    if not gt:
        return _cx_response({"error": "'graph_type' is required", "success": False}, cx, 400)
    try:
        result = get_minimal_parameters(gt)
    except Exception as exc:
        log.exception("REST /minimal-params error")
        return _cx_response({"error": str(exc), "success": False}, cx, 500)
    result["html"] = _result_to_html(result, "minimal-params")
    return _cx_response(result, cx)

@mcp.custom_route("/map", methods=["GET", "POST"])
async def rest_map(request: Request) -> Response:
    """
    REST / JSONP endpoint for create_map_config.

    GET  /map?map_id=World&title=World+Map&color_scheme=Blues
    POST /map   (JSON body with same keys)

    Query / body parameters:
      map_id        (str, required) — map identifier e.g. 'World', 'USAStates', 'USA', 'CA'.
      data          (str)           — optional JSON array of arrays (first row = headers).
      title         (str)           — optional chart title.
      color_scheme  (str)           — optional color palette name.
      projection    (str)           — optional map projection: 'mercator', 'albers', 'orthographic'.
      callback      (str)           — JSONP callback name.
      target        (str)           — CanvasXpress chart target ID (passed through).
      client_id     (str)           — CanvasXpress client ID (passed through).
    """
    if request.method == "GET":
        p = dict(request.query_params)
    else:
        ct = request.headers.get("content-type", "")
        p = await request.json() if "application/json" in ct else dict(await request.form())

    cx: dict = {}
    if p.get("target",    "").strip(): cx["target"]   = p["target"].strip()
    if p.get("client_id", "").strip(): cx["client"]   = p["client_id"].strip()
    if p.get("callback",  "").strip(): cx["callback"] = p["callback"].strip()

    map_id = (p.get("map_id") or "").strip()
    if not map_id:
        return _cx_response({"error": "'map_id' is required", "success": False}, cx, 400)

    kwargs: dict = {"map_id": map_id}
    if p.get("title", "").strip():
        kwargs["title"] = p["title"].strip()
    if p.get("color_scheme", "").strip():
        kwargs["color_scheme"] = p["color_scheme"].strip()
    if p.get("projection", "").strip():
        kwargs["projection"] = p["projection"].strip()

    raw_data = p.get("data")
    if raw_data:
        try:
            kwargs["data"] = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
        except Exception as exc:
            return _cx_response(
                {"error": f"Could not parse 'data': {exc}", "success": False}, cx, 400
            )

    raw_markers = p.get("markers")
    if raw_markers:
        try:
            kwargs["markers"] = json.loads(raw_markers) if isinstance(raw_markers, str) else raw_markers
        except Exception as exc:
            return _cx_response(
                {"error": f"Could not parse 'markers': {exc}", "success": False}, cx, 400
            )

    try:
        result = await _offload(create_map_config, **kwargs)
    except Exception as exc:
        log.exception("REST /map error")
        return _cx_response({
            "config": {}, "valid": False, "success": False,
            "warnings": ["Could not generate map configuration: " + str(exc)],
            "map_id": map_id, "headers_used": [],
        }, cx, 200)

    result["html"] = _result_to_html(result, "map")
    return _cx_response(result, cx)


@mcp.custom_route("/feedback", methods=["GET", "POST"])
async def rest_feedback(request: Request) -> Response:
    """
    Submit thumbs-up / thumbs-down feedback for a previous tool call.

    GET  /feedback?callback=fn&request_id=UUID&rating=1   (JSONP)
    POST /feedback  body: { request_id, rating, comment? } (JSON)

      request_id  (str, required)  — UUID returned in the tool response
      rating      (int, required)  — 1 = thumbs up, -1 = thumbs down
      comment     (str, optional)  — free-text explanation
    """
    if request.method == "GET":
        params     = dict(request.query_params)
        call_id    = (params.get("request_id") or "").strip()
        callback   = (params.get("callback") or "").strip()
        try:
            rating = int(params.get("rating", 0))
        except (ValueError, TypeError):
            rating = 0
        comment = params.get("comment") or None
    else:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "JSON body required"}, status_code=400)
        call_id  = (body.get("request_id") or "").strip()
        callback = ""
        rating   = body.get("rating")
        comment  = body.get("comment") or None
    if not call_id:
        return JSONResponse({"error": "'request_id' is required"}, status_code=400)
    if rating not in (1, -1):
        return JSONResponse({"error": "'rating' must be 1 (up) or -1 (down)"}, status_code=400)

    row = _call_log.rate(call_id, rating, comment)
    if row is None:
        return JSONResponse({"error": f"No call found with request_id '{call_id}'"}, status_code=404)

    log.info("Feedback received: request_id=%s rating=%s target=%s", call_id, rating, row.get("target", ""))
    data = {
        "success":    True,
        "request_id": call_id,
        "rating":     rating,
        "target":     row.get("target", ""),
        "client_id":  row.get("client_id", ""),
        "datetime":   row.get("ts", ""),
    }
    if callback:
        import json as _json
        body = f"{callback}({_json.dumps(data)});"
        return Response(content=body, media_type="application/javascript")
    return JSONResponse(data)


@mcp.custom_route("/feedback/purge", methods=["POST"])
async def rest_feedback_purge(request: Request) -> Response:
    """
    Purge rows from the call log.  Requires ``X-Admin-Key`` header.

    POST /feedback/purge
    Headers:
      X-Admin-Key  (str, required)  — must match ADMIN_KEY in .env
    Body (JSON, all optional):
      tool        (str)   — delete only rows for this tool name
      rated_only  (bool)  — if true, delete only rows that have a rating
    Omitting both deletes ALL rows.
    """
    deny = _require_admin_key(request)
    if deny:
        return deny

    try:
        body = await request.json()
    except Exception:
        body = {}

    tool_filter = (body.get("tool") or "").strip() or None
    rated_only  = bool(body.get("rated_only", False))

    deleted = _call_log.purge(tool=tool_filter, rated_only=rated_only)
    log.info("Purged %d call-log rows (tool=%s rated_only=%s)", deleted, tool_filter, rated_only)
    return JSONResponse({"success": True, "deleted": deleted})


@mcp.custom_route("/feedback/export", methods=["GET", "POST"])
async def rest_feedback_export(request: Request) -> Response:
    """
    Export logged tool calls with optional filters.

    GET /feedback/export?tool=generate_canvasxpress_config&rated_only=true&limit=100
    Parameters:
      tool        (str)   — filter by tool name (optional)
      rated_only  (bool)  — if "true", return only calls that have a rating
      limit       (int)   — max rows to return (default 500)

    With CX_STRICT_REST=1 this requires the ``X-Admin-Key`` header.
    """
    if STRICT_REST:
        deny = _require_admin_key(request)
        if deny:
            return deny
    p = dict(request.query_params)
    if request.method == "POST":
        try:
            p.update(await request.json())
        except Exception:
            pass

    tool_filter  = (p.get("tool") or "").strip() or None
    rated_only   = str(p.get("rated_only", "")).lower() == "true"
    try:
        limit = int(p.get("limit", 500))
    except (ValueError, TypeError):
        limit = 500

    rows = _call_log.export(tool=tool_filter, rated_only=rated_only, limit=limit)
    return JSONResponse({"count": len(rows), "rows": rows})


def _jsonable_tool_result(result) -> object:
    """Normalize a FastMCP ToolResult to plain JSON for a REST response.

    Prefers the tool's structured output (``structured_content`` / ``data``); when a
    tool returns only content blocks, join their text and parse it as JSON when it is
    JSON, else return the raw text. Mirrors how the per-tool REST bridges serialize
    tool output.
    """
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return structured
    data = getattr(result, "data", None)
    if data is not None:
        return data
    blocks = getattr(result, "content", None) or []
    texts = [getattr(b, "text", "") for b in blocks if getattr(b, "type", "") == "text"]
    joined = "".join(texts)
    if not joined:
        return None
    try:
        return json.loads(joined)
    except Exception:  # noqa: BLE001
        return joined


@mcp.custom_route("/tools", methods=["GET", "OPTIONS"])
async def rest_tools(request: Request) -> Response:
    """List every registered (enabled) tool with its full protocol schema.

    Read-only metadata (names + descriptions + inputSchema, no secrets) so the
    schema-driven /ui can render a form for every tool with zero per-tool code.
    Disabled tools (CX_DISABLED_TOOLS) are already omitted by list_tools().
    """
    cors = _figure_cors()
    if request.method == "OPTIONS":
        return Response(status_code=204, headers=cors)
    tools = await mcp.list_tools()
    out = []
    for t in tools:
        mt = t.to_mcp_tool()  # protocol shape: name, description, inputSchema, annotations, title
        d = mt.model_dump(by_alias=True, exclude_none=True)
        d["meta"] = t.meta or {}  # category / app-visibility hints the UI groups by
        d["tags"] = sorted(t.tags or [])
        out.append(d)
    return JSONResponse({"tools": out, "count": len(out)}, headers=cors)


@mcp.custom_route("/call/{tool}", methods=["POST", "OPTIONS"])
async def rest_call(request: Request) -> Response:
    """Invoke any registered tool by name with a JSON object of arguments.

    Generic dispatch so the UI needs no per-tool code. Execution is gated by the
    same process-wide bearer-token middleware as the other REST bridges (this path
    is not in AUTH_EXEMPT_PATHS); /tools (metadata) is exempt.
    """
    cors = _figure_cors()
    if request.method == "OPTIONS":
        return Response(status_code=204, headers=cors)
    name = request.path_params.get("tool", "")
    if await mcp.get_tool(name) is None:  # unknown or disabled
        return JSONResponse({"error": "unknown tool: %s" % name}, status_code=404, headers=cors)
    try:
        args = await request.json()
        if not isinstance(args, dict):
            raise ValueError("body must be a JSON object of arguments")
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": "bad request body: %s" % exc}, status_code=400, headers=cors)
    try:
        result = await mcp.call_tool(name, args)
    except Exception as exc:  # noqa: BLE001 — surface the reason, never an internal stack trace
        return JSONResponse({"error": str(exc)}, status_code=422, headers=cors)
    return JSONResponse({"tool": name, "result": _jsonable_tool_result(result)}, headers=cors)


@mcp.custom_route("/ui", methods=["GET"])
async def rest_ui(request: Request) -> HTMLResponse:
    """Serve the browser-based form UI at /ui."""
    return HTMLResponse(cx_engine.inject_engine(_UI_HTML))


@mcp.custom_route("/favicon.ico", methods=["GET"])
async def rest_favicon(request: Request) -> Response:
    """Serve the CanvasXpress favicon from the bundled file."""
    import pathlib
    favicon = pathlib.Path(__file__).parent / "favicon.png"
    data = favicon.read_bytes()
    return Response(
        content=data,
        status_code=200,
        media_type="image/png",
        headers={"Cache-Control": "no-cache"},
    )


# ---------------------------------------------------------------------------
# ASGI application — module-level so external ASGI hosts can import it as `src.server:app`.
# Uvicorn-based local dev still uses the __main__ block below.
# ---------------------------------------------------------------------------
def _apply_disabled_tools() -> None:
    """Remove the tools named in CX_DISABLED_TOOLS (comma-separated).

    For hosts where a tool cannot work (e.g. render needs Playwright + Chromium,
    publish needs a dashboards install). Unknown names log a warning; with
    CX_STRICT_TOOLS=1 they fail startup, so an upstream rename is not missed.
    """
    names = [n.strip() for n in os.environ.get("CX_DISABLED_TOOLS", "").split(",") if n.strip()]
    strict = os.environ.get("CX_STRICT_TOOLS", "").lower() in ("1", "true", "yes")
    for name in names:
        try:
            # local_provider.remove_tool replaces the deprecated mcp.remove_tool.
            remove = getattr(getattr(mcp, "local_provider", None), "remove_tool", None) or mcp.remove_tool
            remove(name)
            log.info("Tool disabled via CX_DISABLED_TOOLS: %s", name)
        except Exception as e:
            msg = f"CX_DISABLED_TOOLS names an unknown tool: {name} ({e})"
            if strict:
                raise RuntimeError(msg)
            log.warning(msg)


_apply_disabled_tools()

app = mcp.http_app(transport="http", middleware=_cors_middleware)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the HTTP server (console-script and ``python src/server.py`` entry point)."""
    info = provider_info()
    log.info(
        "Starting CanvasXpress MCP server on %s:%d  provider=%s  model=%s",
        HOST, PORT, info["provider"], info["model"],
    )
    log.info("MCP endpoint: http://%s:%d/mcp", HOST if HOST != "0.0.0.0" else "localhost", PORT)
    if OAUTH_PROVIDER is not None:
        log.info(
            "Auth      : Google OAuth (base_url=%s) — static bearer disabled",
            os.environ.get("CX_PUBLIC_BASE_URL", "?"),
        )
    elif AUTH_REQUIRED:
        log.info(
            "Auth      : bearer REQUIRED%s, %d token(s)%s%s",
            " [public profile]" if PUBLIC_PROFILE else "",
            len(AUTH_TOKENS),
            f", rate limit {RATE_LIMIT_PER_MIN}/min/token" if RATE_LIMIT_PER_MIN > 0 else "",
            f", exempt {list(AUTH_EXEMPT_PATHS)}" if AUTH_EXEMPT_PATHS else "",
        )
    else:
        log.info("Auth      : OPEN (no tokens configured — network-isolation only)")
    if GENERATION_DISABLED:
        log.warning("Generation: DISABLED (CX_DISABLE_GENERATION) — all generation is paused")
    elif DAILY_COST_LIMIT_USD > 0:
        log.info("Cost cap  : $%.2f/day (UTC); generation pauses past it", DAILY_COST_LIMIT_USD)
    if DEBUG:
        log.info("Debug mode ON  — set CX_DEBUG=0 to disable")
        log.info("Retrieval : %s", "vector (sqlite-vec)" if _use_vector_index else "SequenceMatcher (fallback)")
        log.info("Examples  : %d loaded", len(EXAMPLES))
    mcp.run(transport="http", host=HOST, port=PORT, middleware=_cors_middleware)


if __name__ == "__main__":
    main()
