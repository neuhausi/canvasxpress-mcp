#!/usr/bin/env python3
"""
llm_providers.py
================
Unified LLM provider abstraction for the CanvasXpress MCP server.

Supports seven providers, selected via the LLM_PROVIDER environment variable:

  anthropic  — Direct Anthropic API (default)
  bedrock    — Anthropic models via Amazon Bedrock
  gateway    — Corporate AI gateway that exposes both OpenAI and Anthropic
               endpoints (auto-routes by model name)
  ollama     — Locally hosted models via Ollama
  openai     — Direct OpenAI API (api.openai.com)
  openai_corporate — OpenAI-compatible API via a corporate/custom gateway
  gemini     — Google Gemini API

Each provider exposes a single function:

    complete(system: str, user: str, model: str, temperature: float,
             max_tokens: int) -> str

which returns the raw text content of the model's response.

────────────────────────────────────────────────────────────────────────────
Provider configuration (environment variables)
────────────────────────────────────────────────────────────────────────────

ANTHROPIC  (LLM_PROVIDER=anthropic, default)
  ANTHROPIC_API_KEY   — required
  LLM_MODEL           — default: claude-sonnet-4-20250514

BEDROCK    (LLM_PROVIDER=bedrock)
  AWS_ACCESS_KEY_ID   — or use an IAM role / AWS SSO profile
  AWS_SECRET_ACCESS_KEY
  AWS_SESSION_TOKEN   — if using temporary credentials
  AWS_REGION          — default: us-east-1
  LLM_MODEL           — Bedrock model ID, default:
                          anthropic.claude-sonnet-4-5-20251001-v1:0
                        Other supported IDs:
                          anthropic.claude-opus-4-5-20251001-v1:0
                          anthropic.claude-haiku-4-5-20251001-v1:0

OLLAMA     (LLM_PROVIDER=ollama)
  OLLAMA_BASE_URL     — default: http://localhost:11434
  LLM_MODEL           — default: llama3.2
                        Any model pulled via `ollama pull <model>`

OPENAI     (LLM_PROVIDER=openai)
  OPENAI_API_KEY      — required (your OpenAI API key)
  LLM_MODEL           — default: gpt-4o
  OPENAI_ORG          — optional organisation ID

GATEWAY    (LLM_PROVIDER=gateway)
  GATEWAY_URL         — required, base URL of the corporate AI gateway
                        (e.g. https://my-gateway.company.com)
                        Claude models auto-route to {GATEWAY_URL}/anthropic,
                        everything else to {GATEWAY_URL}/openai/v1.
  GATEWAY_API_KEY     — required (your gateway token)
                        Falls back to AZURE_OPENAI_KEY if not set.
  LLM_MODEL           — default: gpt-4o
                        Use any model name the gateway supports:
                          gpt-4o-mini, gpt-4o, gpt-5.4, claude-sonnet-4-20250514, etc.

OPENAI_CORPORATE  (LLM_PROVIDER=openai_corporate)
  OPENAI_API_KEY      — required (use your gateway key / token)
  OPENAI_BASE_URL     — required, your corporate gateway URL
  LLM_MODEL           — default: gpt-4o
  OPENAI_ORG          — optional organisation ID

GEMINI     (LLM_PROVIDER=gemini)
  GEMINI_API_KEY      — required (Google AI Studio key)
  LLM_MODEL           — default: gemini-2.0-flash
                        Other options: gemini-2.5-flash, gemini-2.5-pro,
                          gemini-2.0-pro

────────────────────────────────────────────────────────────────────────────
Quick start
────────────────────────────────────────────────────────────────────────────

# Anthropic (default — no change from existing behaviour)
export ANTHROPIC_API_KEY="sk-ant-..."
python src/server.py

# Amazon Bedrock
export LLM_PROVIDER=bedrock
export AWS_REGION=us-east-1
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
python src/server.py

# Bedrock with a specific model
export LLM_PROVIDER=bedrock
export LLM_MODEL=anthropic.claude-opus-4-5-20251001-v1:0
python src/server.py

# Ollama (local)
export LLM_PROVIDER=ollama
export LLM_MODEL=llama3.2
python src/server.py

# OpenAI (direct)
export LLM_PROVIDER=openai
export OPENAI_API_KEY="sk-..."
export LLM_MODEL=gpt-4o
python src/server.py

# Corporate AI gateway (auto-routes Claude vs GPT models)
export LLM_PROVIDER=gateway
export GATEWAY_URL="https://my-gateway.company.com"
export GATEWAY_API_KEY="your-gateway-token"
export LLM_MODEL=gpt-4o-mini
python src/server.py

# Corporate AI gateway with Claude
export LLM_PROVIDER=gateway
export GATEWAY_URL="https://my-gateway.company.com"
export GATEWAY_API_KEY="your-gateway-token"
export LLM_MODEL=claude-sonnet-4-20250514
python src/server.py

# OpenAI via corporate gateway (legacy — prefer 'gateway' for new setups)
export LLM_PROVIDER=openai_corporate
export OPENAI_API_KEY="your-gateway-token"
export OPENAI_BASE_URL="https://api.your-company.com/openai/v1"
export LLM_MODEL=gpt-4o
python src/server.py

# Gemini
export LLM_PROVIDER=gemini
export GEMINI_API_KEY="AIza..."
export LLM_MODEL=gemini-2.0-flash
python src/server.py
"""

import contextvars
import hashlib
import json
import logging
import os
import time
from typing import Any

log = logging.getLogger("cx-mcp.providers")

# ---------------------------------------------------------------------------
# Per-request LLM call trace
#
# complete() is the single chokepoint every tool goes through to reach a model,
# so this is the one place that can see, for every call, exactly what was sent
# (system prompt + suffix + user prompt), how long it took and what it cost in
# tokens. The server's logging middleware opens a trace per HTTP request with
# begin_llm_trace(), each complete() appends one record, and end_llm_trace()
# hands the list back to be stored with the call log. A ContextVar (not a module
# global) keeps concurrent requests from seeing each other's calls; the list is
# mutated in place so it is visible even when a handler runs in a worker thread.
# Outside a request (no begin) nothing is recorded.
# ---------------------------------------------------------------------------
_LLM_TRACE: contextvars.ContextVar = contextvars.ContextVar("cx_llm_trace", default=None)


def begin_llm_trace() -> None:
    """Start recording LLM calls for the current request."""
    _LLM_TRACE.set([])


def end_llm_trace() -> list:
    """Return (and stop) the LLM call records for the current request."""
    trace = _LLM_TRACE.get()
    _LLM_TRACE.set(None)
    return list(trace) if trace else []


def _record_llm_call(rec: dict) -> None:
    trace = _LLM_TRACE.get()
    if trace is not None:
        trace.append(rec)

# ---------------------------------------------------------------------------
# Provider / model defaults
# ---------------------------------------------------------------------------

PROVIDER = os.environ.get("LLM_PROVIDER", "anthropic").lower().strip()

_DEFAULTS: dict[str, str] = {
    "anthropic":        "claude-sonnet-4-20250514",
    "bedrock":          "anthropic.claude-sonnet-4-5-20251001-v1:0",
    "gateway":          "gpt-4o",
    "ollama":           "llama3.2",
    "openai":           "gpt-4o",
    "openai_corporate": "gpt-4o",
    "gemini":           "gemini-2.0-flash",
}

MODEL = os.environ.get("LLM_MODEL", "") or _DEFAULTS.get(PROVIDER, "")

VALID_PROVIDERS = set(_DEFAULTS.keys())


class ProviderError(RuntimeError):
    """A provider cannot satisfy the request as asked (e.g. no image support)."""


# ---------------------------------------------------------------------------
# Image input (vision). Images are downscaled + re-encoded JPEG once in complete()
# so a large photo does not become a large prompt; providers receive {bytes, media_type}.
# ---------------------------------------------------------------------------

_IMAGE_MAX_EDGE = 1568   # Anthropic's long-edge recommendation; others tolerate it fine.
_IMAGE_JPEG_Q = 85


def _downscale_image(raw: bytes, media_type: str) -> tuple:
    """Return (bytes, media_type) downscaled to <=_IMAGE_MAX_EDGE on the long edge and re-encoded
    JPEG q85. SVG (text) and unreadable bytes pass through unchanged."""
    if media_type == "image/svg+xml":
        return raw, media_type
    try:
        import io
        from PIL import Image
        img = Image.open(io.BytesIO(raw))
        img.load()
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        w, h = img.size
        scale = _IMAGE_MAX_EDGE / float(max(w, h))
        if scale < 1.0:
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=_IMAGE_JPEG_Q)
        return buf.getvalue(), "image/jpeg"
    except Exception:  # noqa: BLE001 - unreadable image: send original, let the API decide
        return raw, media_type


def _prepare_images(images):
    """Normalise + downscale a list of {bytes, media_type} image dicts."""
    out = []
    for item in images or []:
        raw = item["bytes"]
        mt = item.get("media_type") or "image/png"
        data, mt = _downscale_image(raw, mt)
        out.append({"bytes": data, "media_type": mt})
    return out


def _anthropic_image_blocks(images):
    import base64
    return [{"type": "image", "source": {"type": "base64", "media_type": im["media_type"],
                                         "data": base64.b64encode(im["bytes"]).decode("ascii")}}
            for im in images]


def _openai_image_parts(images):
    import base64
    return [{"type": "image_url",
             "image_url": {"url": "data:%s;base64,%s" % (
                 im["media_type"], base64.b64encode(im["bytes"]).decode("ascii"))}}
            for im in images]


# ---------------------------------------------------------------------------
# Lazy-loaded clients (one per process)
# ---------------------------------------------------------------------------

_anthropic_client: Any = None
_bedrock_client: Any = None
_gateway_openai_client: Any = None
_gateway_anthropic_client: Any = None
_openai_client: Any = None
_openai_corporate_client: Any = None
_gemini_client: Any = None


def _get_anthropic():
    global _anthropic_client
    if _anthropic_client is None:
        import anthropic as _anthropic_sdk
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY is not set. "
                "Export it before starting the server."
            )
        _anthropic_client = _anthropic_sdk.Anthropic(api_key=api_key)
        log.info("Anthropic client initialised (model: %s)", MODEL)
    return _anthropic_client


def _get_bedrock():
    global _bedrock_client
    if _bedrock_client is None:
        try:
            import boto3
        except ImportError:
            raise ImportError(
                "boto3 is required for Bedrock. Install it:\n"
                "  pip install boto3"
            )
        region = os.environ.get("AWS_REGION", "us-east-1")
        _bedrock_client = boto3.client(
            service_name="bedrock-runtime",
            region_name=region,
        )
        log.info(
            "Bedrock client initialised (region: %s, model: %s)",
            region, MODEL,
        )
    return _bedrock_client


def _get_openai():
    global _openai_client
    if _openai_client is None:
        try:
            import openai as _openai_sdk
        except ImportError:
            raise ImportError(
                "openai is required for the OpenAI provider. Install it:\n"
                "  pip install openai"
            )
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. "
                "Export it before starting the server."
            )
        org = os.environ.get("OPENAI_ORG")
        _openai_client = _openai_sdk.OpenAI(
            api_key=api_key,
            organization=org or None,
        )
        log.info("OpenAI client initialised (model: %s)", MODEL)
    return _openai_client


def _get_openai_corporate():
    global _openai_corporate_client
    if _openai_corporate_client is None:
        try:
            import openai as _openai_sdk
        except ImportError:
            raise ImportError(
                "openai is required for the openai_corporate provider. Install it:\n"
                "  pip install openai"
            )
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. "
                "Export it before starting the server."
            )
        base_url = os.environ.get("OPENAI_BASE_URL")
        if not base_url:
            raise EnvironmentError(
                "OPENAI_BASE_URL is not set. "
                "Set it to your corporate gateway URL."
            )
        org = os.environ.get("OPENAI_ORG")
        _openai_corporate_client = _openai_sdk.OpenAI(
            api_key=api_key,
            base_url=base_url,
            organization=org or None,
            default_headers={"api-key": api_key},
        )
        log.info(
            "OpenAI corporate client initialised (base_url: %s, model: %s)",
            base_url, MODEL,
        )
    return _openai_corporate_client


# -- Gateway (auto-routes Claude → Anthropic endpoint, others → OpenAI) ----

_ANTHROPIC_MODEL_PREFIXES = ("claude-",)


def _is_anthropic_model(model: str) -> bool:
    """Return True if the model name should be routed to the Anthropic endpoint."""
    return model.lower().startswith(_ANTHROPIC_MODEL_PREFIXES)


# Reasoning models accept ONLY the default sampling temperature and reject any
# explicit temperature != 1 with "Only the default (1) value is supported".
# The gpt-5 family and the o-series are reasoning models.
_NO_TEMPERATURE_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def _supports_temperature(model: str) -> bool:
    """Return False for reasoning models that only allow the default temperature."""
    return not model.lower().startswith(_NO_TEMPERATURE_PREFIXES)


def _openai_chat_create(client, model, messages, temperature, **extra):
    """
    Call an OpenAI-compatible chat.completions endpoint, forwarding temperature
    only to models that support tuning it.  Reasoning models (gpt-5, o-series)
    reject any explicit temperature != 1, so it is omitted for them. 
    Clients can send any value (including 0.0) safely.

    For models the prefix list does not yet know about, a temperature-related 
    400 is retried once without temperature.
    """
    from openai import BadRequestError

    kwargs = {"model": model, "messages": messages, **extra}
    if temperature is not None and _supports_temperature(model):
        kwargs["temperature"] = temperature
    try:
        return client.chat.completions.create(**kwargs)
    except BadRequestError as e:
        if "temperature" in kwargs and "temperature" in str(e).lower():
            kwargs.pop("temperature")
            return client.chat.completions.create(**kwargs)
        raise


def _get_gateway_url_and_key() -> tuple[str, str]:
    """Resolve gateway URL and API key from environment."""
    gateway_url = os.environ.get("GATEWAY_URL", "").rstrip("/")
    if not gateway_url:
        raise EnvironmentError(
            "GATEWAY_URL is not set. "
            "Set it to your corporate AI gateway base URL "
            "(e.g. https://my-gateway.company.com)."
        )
    api_key = (
        os.environ.get("GATEWAY_API_KEY")
        or os.environ.get("AZURE_OPENAI_KEY")
    )
    if not api_key:
        raise EnvironmentError(
            "GATEWAY_API_KEY (or AZURE_OPENAI_KEY) is not set. "
            "Export your gateway token before starting the server."
        )
    return gateway_url, api_key


def _get_gateway_openai():
    """Lazy-init OpenAI client pointed at {GATEWAY_URL}/openai/v1."""
    global _gateway_openai_client
    if _gateway_openai_client is None:
        try:
            import openai as _openai_sdk
        except ImportError:
            raise ImportError(
                "openai is required for the gateway provider. Install it:\n"
                "  pip install openai"
            )
        gateway_url, api_key = _get_gateway_url_and_key()
        _gateway_openai_client = _openai_sdk.OpenAI(
            api_key=api_key,
            base_url=f"{gateway_url}/openai/v1",
            default_headers={"api-key": api_key},
        )
        log.info(
            "Gateway OpenAI client initialised (base_url: %s/openai/v1, model: %s)",
            gateway_url, MODEL,
        )
    return _gateway_openai_client


def _get_gateway_anthropic():
    """Lazy-init Anthropic client pointed at {GATEWAY_URL}/anthropic."""
    global _gateway_anthropic_client
    if _gateway_anthropic_client is None:
        try:
            import anthropic as _anthropic_sdk
        except ImportError:
            raise ImportError(
                "anthropic is required for the gateway provider with Claude models. "
                "Install it:\n  pip install anthropic"
            )
        gateway_url, api_key = _get_gateway_url_and_key()
        _gateway_anthropic_client = _anthropic_sdk.Anthropic(
            api_key=api_key,
            base_url=f"{gateway_url}/anthropic",
            default_headers={"api-key": api_key},
        )
        log.info(
            "Gateway Anthropic client initialised (base_url: %s/anthropic, model: %s)",
            gateway_url, MODEL,
        )
    return _gateway_anthropic_client


def _get_gemini():
    global _gemini_client
    if _gemini_client is None:
        try:
            from google import genai as _genai
        except ImportError:
            raise ImportError(
                "google-genai is required for the Gemini provider. Install it:\n"
                "  pip install google-genai"
            )
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY is not set. "
                "Get a key from Google AI Studio and export it before starting the server."
            )
        _gemini_client = _genai.Client(api_key=api_key)
        log.info("Gemini client initialised (model: %s)", MODEL)
    return _gemini_client


# ---------------------------------------------------------------------------
# Provider implementations
# ---------------------------------------------------------------------------

def _anthropic_system_blocks(system: str, system_suffix: str) -> list:
    """Build the system parameter as cacheable blocks.

    The stable prompt goes first and carries the single cache breakpoint, so
    every call re-uses it instead of re-sending ~4.5k tokens at full price.
    Anything that varies per request (the graph-type parameter snippet) goes
    AFTER the breakpoint — a prompt cache is a prefix match, so putting it
    inside the cached block would fragment the cache per graph type.
    """
    blocks = [{"type": "text", "text": system,
               "cache_control": {"type": "ephemeral"}}]
    if system_suffix:
        blocks.append({"type": "text", "text": system_suffix})
    return blocks


def _anthropic_usage(message) -> dict:
    """Usage dict including cache hit/write counts for admin visibility."""
    usage = message.usage
    return {
        "input_tokens":  usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "stop_reason":   message.stop_reason,
        "cache_read_input_tokens":     getattr(usage, "cache_read_input_tokens", 0) or 0,
        "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
    }


def _complete_anthropic(
    system: str,
    user: str,
    model: str,
    temperature: float,
    max_tokens: int,
    system_suffix: str = "",
    images=None,
) -> tuple[str, dict]:
    """Call the Anthropic API directly, with the stable system prompt cached."""
    client = _get_anthropic()
    content = (_anthropic_image_blocks(images) + [{"type": "text", "text": user}]) if images else user
    message = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=_anthropic_system_blocks(system, system_suffix),
        messages=[{"role": "user", "content": content}],
    )
    text = message.content[0].text
    return text, _anthropic_usage(message)


# Bedrock model ids that rejected an explicit temperature (learned at runtime).
_BEDROCK_NO_TEMPERATURE: set = set()


def _complete_bedrock(
    system: str,
    user: str,
    model: str,
    temperature: float,
    max_tokens: int,
    images=None,
) -> tuple[str, dict]:
    """
    Call an Anthropic model via Amazon Bedrock using the Converse API.

    The Bedrock Converse API supports the same system / messages structure
    as the Anthropic SDK, so no prompt reformatting is needed.
    """
    client = _get_bedrock()

    inference_config = {"maxTokens": max_tokens}
    if temperature is not None and model not in _BEDROCK_NO_TEMPERATURE:
        inference_config["temperature"] = temperature

    # Bedrock Converse carries images in its own image content block (format + raw bytes),
    # not the Anthropic base64 source shape.
    user_content = []
    for im in (images or []):
        fmt = im["media_type"].split("/")[-1]
        user_content.append({"image": {"format": "jpeg" if fmt == "jpeg" else fmt,
                                       "source": {"bytes": im["bytes"]}}})
    user_content.append({"text": user})
    body = {
        "system": [{"text": system}],
        "messages": [{"role": "user", "content": user_content}],
        "inferenceConfig": inference_config,
    }

    try:
        response = client.converse(modelId=model, **body)
    except Exception as e:
        # Newer models (e.g. Sonnet 5 / 5.5) reject an explicit temperature with
        # "temperature is deprecated for this model". Retry once without it and
        # remember the model so later calls skip the rejected attempt.
        if "temperature" not in inference_config or "temperature" not in str(e).lower():
            raise
        _BEDROCK_NO_TEMPERATURE.add(model)
        inference_config.pop("temperature")
        response = client.converse(modelId=model, **body)

    output   = response["output"]["message"]["content"][0]["text"]
    tok_in   = response["usage"]["inputTokens"]
    tok_out  = response["usage"]["outputTokens"]
    stop     = response["stopReason"]

    usage = {
        "input_tokens":  tok_in,
        "output_tokens": tok_out,
        "stop_reason":   stop,
    }
    return output, usage


def _complete_ollama(
    system: str,
    user: str,
    model: str,
    temperature: float,
    max_tokens: int,
    images=None,
) -> tuple[str, dict]:
    """
    Call a locally hosted model via Ollama's OpenAI-compatible /chat endpoint.

    Ollama must be running:  ollama serve
    Model must be pulled:    ollama pull <model>
    """
    if images:
        raise ProviderError("images not supported by this provider")

    try:
        import httpx
    except ImportError:
        raise ImportError(
            "httpx is required for Ollama. Install it:\n"
            "  pip install httpx"
        )

    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    url = f"{base_url.rstrip('/')}/api/chat"

    payload = {
        "model": model,
        "messages": [
            {"role": "system",  "content": system},
            {"role": "user",    "content": user},
        ],
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
        "stream": False,
    }

    with httpx.Client(timeout=180) as client:
        resp = client.post(url, json=payload)

    if resp.status_code != 200:
        raise RuntimeError(
            f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}"
        )

    data = resp.json()
    text = data["message"]["content"]
    usage = {
        "input_tokens":  data.get("prompt_eval_count", 0),
        "output_tokens": data.get("eval_count", 0),
        "stop_reason":   data.get("done_reason", "stop"),
    }
    return text, usage


def _complete_openai(
    system: str,
    user: str,
    model: str,
    temperature: float,
    max_tokens: int,
    images=None,
) -> tuple[str, dict]:
    """Call the OpenAI API directly (api.openai.com)."""
    client = _get_openai()

    user_msg = ([{"type": "text", "text": user}] + _openai_image_parts(images)) if images else user
    response = _openai_chat_create(
        client,
        model,
        [
            {"role": "system", "content": system},
            {"role": "user",   "content": user_msg},
        ],
        temperature,
        max_tokens=max_tokens,
    )

    text  = response.choices[0].message.content or ""
    usage = {
        "input_tokens":  response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "stop_reason":   response.choices[0].finish_reason,
    }
    return text, usage


def _complete_openai_corporate(
    system: str,
    user: str,
    model: str,
    temperature: float,
    max_tokens: int,
    images=None,
) -> tuple[str, dict]:
    """
    Call an OpenAI-compatible API via a corporate/custom gateway.

    Requires OPENAI_BASE_URL pointing to your gateway endpoint.
    Works with Azure OpenAI and any OpenAI-compatible /chat/completions gateway.
    """
    client = _get_openai_corporate()

    user_msg = ([{"type": "text", "text": user}] + _openai_image_parts(images)) if images else user
    response = _openai_chat_create(
        client,
        model,
        [
            {"role": "system", "content": system},
            {"role": "user",   "content": user_msg},
        ],
        temperature,
        max_tokens=max_tokens,
    )

    text  = response.choices[0].message.content or ""
    usage = {
        "input_tokens":  response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "stop_reason":   response.choices[0].finish_reason,
    }
    return text, usage


def _complete_gateway(
    system: str,
    user: str,
    model: str,
    temperature: float,
    max_tokens: int,
    system_suffix: str = "",
    images=None,
) -> tuple[str, dict]:
    """
    Route to the correct corporate gateway endpoint based on model name.

    Claude models (claude-*) → Anthropic-native endpoint at {GATEWAY_URL}/anthropic
    Everything else           → OpenAI-compatible endpoint at {GATEWAY_URL}/openai/v1
    """
    if _is_anthropic_model(model):
        client = _get_gateway_anthropic()
        content = (_anthropic_image_blocks(images) + [{"type": "text", "text": user}]) if images else user
        message = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=_anthropic_system_blocks(system, system_suffix),
            messages=[{"role": "user", "content": content}],
        )
        text = message.content[0].text
        return text, _anthropic_usage(message)
    else:
        client = _get_gateway_openai()
        # gpt-5+ models require max_completion_tokens instead of max_tokens
        token_param = "max_completion_tokens" if "gpt-5" in model else "max_tokens"
        user_msg = ([{"type": "text", "text": user}] + _openai_image_parts(images)) if images else user
        response = _openai_chat_create(
            client,
            model,
            [
                {"role": "system",
                 "content": system + ("\n" + system_suffix if system_suffix else "")},
                {"role": "user",   "content": user_msg},
            ],
            temperature,
            **{token_param: max_tokens},
        )
        text = response.choices[0].message.content or ""
        usage = {
            "input_tokens":  response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
            "stop_reason":   response.choices[0].finish_reason,
        }
        return text, usage


def _complete_gemini(
    system: str,
    user: str,
    model: str,
    temperature: float,
    max_tokens: int,
    images=None,
) -> tuple[str, dict]:
    """Call the Google Gemini API."""
    from google.genai import types as _genai_types

    client = _get_gemini()

    if images:
        contents = [_genai_types.Part.from_bytes(data=im["bytes"], mime_type=im["media_type"])
                    for im in images] + [user]
    else:
        contents = user
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=_genai_types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_tokens,
        ),
    )

    text = response.text or ""
    candidate = response.candidates[0] if response.candidates else None
    usage_meta = response.usage_metadata
    usage = {
        "input_tokens":  usage_meta.prompt_token_count if usage_meta else 0,
        "output_tokens": usage_meta.candidates_token_count if usage_meta else 0,
        "stop_reason":   candidate.finish_reason.name if candidate else "stop",
    }
    return text, usage


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

_DISPATCH = {
    "anthropic":        _complete_anthropic,
    "bedrock":          _complete_bedrock,
    "gateway":          _complete_gateway,
    "ollama":           _complete_ollama,
    "openai":           _complete_openai,
    "openai_corporate": _complete_openai_corporate,
    "gemini":           _complete_gemini,
}


def complete(
    system: str,
    user: str,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1500,
    system_suffix: str = "",
    images=None,
) -> tuple[str, dict]:
    """
    Send a system + user prompt to the configured LLM provider.

    Args:
        system:      Stable system prompt. On Anthropic-SDK providers this is
                     the cached prefix, so keep it byte-identical across calls.
        user:        User message string.
        model:       Model identifier. If None, uses the LLM_MODEL env var
                     (or the provider default).
        temperature: Sampling temperature 0.0–1.0.
        max_tokens:  Maximum tokens to generate.
        system_suffix: Per-request system text (e.g. the graph-type parameter
                     snippet). Kept OUT of the cached prefix on Anthropic-SDK
                     providers; simply appended for the others.

    Returns:
        (text, usage) where text is the raw model output string and usage is a
        dict with input_tokens, output_tokens, stop_reason, and — on
        Anthropic-SDK providers — cache_read_input_tokens and
        cache_creation_input_tokens.

    Raises:
        ValueError:      Unknown provider.
        EnvironmentError: Missing required credentials.
        RuntimeError:    API call failed.
    """
    if PROVIDER not in VALID_PROVIDERS:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{PROVIDER}'. "
            f"Valid options: {sorted(VALID_PROVIDERS)}"
        )

    effective_model = model or MODEL
    fn = _DISPATCH[PROVIDER]
    prepared_images = _prepare_images(images) if images else None

    log.debug(
        "LLM call: provider=%s model=%s temperature=%s max_tokens=%s",
        PROVIDER, effective_model, temperature, max_tokens,
    )

    # Only the Anthropic-SDK providers understand cacheable system blocks; for
    # everyone else fold the suffix back into one string so behaviour is
    # unchanged.
    if PROVIDER in ("anthropic", "gateway"):
        kwargs = dict(
            system=system,
            user=user,
            model=effective_model,
            temperature=temperature,
            max_tokens=max_tokens,
            system_suffix=system_suffix,
            images=prepared_images,
        )
    else:
        kwargs = dict(
            system=system + ("\n" + system_suffix if system_suffix else ""),
            user=user,
            model=effective_model,
            temperature=temperature,
            max_tokens=max_tokens,
            images=prepared_images,
        )

    # Trace the call (see _LLM_TRACE). The stable system prompt is the cached
    # prefix and identical across calls, so it is recorded by size + hash rather
    # than repeated verbatim per call; the per-request suffix and the user prompt
    # — the text that actually varies — are stored in full. A failed call is
    # recorded too (with its error) before the exception propagates unchanged.
    rec = {
        "provider":      PROVIDER,
        "model":         effective_model,
        "temperature":   temperature,
        "max_tokens":    max_tokens,
        "system_chars":  len(system or ""),
        "system_sha1":   hashlib.sha1((system or "").encode("utf-8")).hexdigest()[:12],
        "system_suffix": system_suffix or "",
        "user_prompt":   user,
    }
    t0 = time.perf_counter()
    try:
        text, usage = fn(**kwargs)
    except Exception as exc:  # noqa: BLE001 - record, then re-raise unchanged
        rec.update(ms=round((time.perf_counter() - t0) * 1000, 1), ok=False,
                   error=f"{type(exc).__name__}: {exc}"[:500])
        try:
            _record_llm_call(rec)
        except Exception:  # noqa: BLE001 - tracing must never mask the real error
            pass
        raise
    try:
        rec.update(ms=round((time.perf_counter() - t0) * 1000, 1), ok=True)
        for key in ("input_tokens", "output_tokens", "stop_reason",
                    "cache_read_input_tokens", "cache_creation_input_tokens"):
            rec[key] = (usage or {}).get(key, 0 if key != "stop_reason" else None)
        # The raw model output, verbatim — the other half of the exchange. It is
        # what the audit page shows next to the prompt; without it a call can
        # only be judged by its token count.
        rec["response_text"] = text if isinstance(text, str) else str(text)
        _record_llm_call(rec)
    except Exception:  # noqa: BLE001 - tracing must never break a request
        pass
    return text, usage


def provider_info() -> dict:
    """Return a dict describing the active provider and model for logging/debug."""
    return {
        "provider": PROVIDER,
        "model":    MODEL,
        "config": {
            "anthropic": {"api_key_set": bool(os.environ.get("ANTHROPIC_API_KEY"))},
            "bedrock":   {"region": os.environ.get("AWS_REGION", "us-east-1")},
            "ollama":    {"base_url": os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")},
            "openai":    {"api_key_set": bool(os.environ.get("OPENAI_API_KEY"))},
            "gateway": {
                "gateway_url": os.environ.get("GATEWAY_URL", ""),
                "api_key_set": bool(
                    os.environ.get("GATEWAY_API_KEY")
                    or os.environ.get("AZURE_OPENAI_KEY")
                ),
                "routing": (
                    "anthropic" if _is_anthropic_model(MODEL) else "openai"
                ),
            },
            "openai_corporate": {
                "base_url":    os.environ.get("OPENAI_BASE_URL", ""),
                "api_key_set": bool(os.environ.get("OPENAI_API_KEY")),
            },
            "gemini": {"api_key_set": bool(os.environ.get("GEMINI_API_KEY"))},
        }.get(PROVIDER, {}),
    }
