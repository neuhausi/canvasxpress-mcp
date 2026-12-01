"""Image-input request-body shape per provider, with the API client stubbed (no network)."""

import base64
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import llm_providers as lp   # noqa: E402

IMG = [{"bytes": b"\x89PNG-fake-bytes", "media_type": "image/png"}]


class _Recorder:
    def __init__(self):
        self.kwargs = None


def test_anthropic_image_blocks(monkeypatch):
    rec = _Recorder()

    class _Msg:
        content = [type("C", (), {"text": "{}"})()]

    class _Client:
        class messages:
            @staticmethod
            def create(**kw):
                rec.kwargs = kw
                return _Msg()

    monkeypatch.setattr(lp, "_get_anthropic", lambda: _Client())
    monkeypatch.setattr(lp, "_anthropic_usage", lambda m: {})
    lp._complete_anthropic("sys", "hello", "claude-x", 0.0, 100, images=IMG)
    content = rec.kwargs["messages"][0]["content"]
    assert content[0]["type"] == "image"
    assert content[0]["source"]["type"] == "base64"
    assert content[0]["source"]["media_type"] == "image/png"
    assert base64.b64decode(content[0]["source"]["data"]) == IMG[0]["bytes"]
    assert content[-1] == {"type": "text", "text": "hello"}


def test_openai_image_url(monkeypatch):
    rec = _Recorder()

    def fake_create(client, model, messages, temperature, **extra):
        rec.kwargs = {"messages": messages}
        return type("R", (), {"choices": [type("C", (), {
            "message": type("M", (), {"content": "{}"})(),
            "finish_reason": "stop"})()],
            "usage": type("U", (), {"prompt_tokens": 1, "completion_tokens": 1})()})()

    monkeypatch.setattr(lp, "_get_openai", lambda: object())
    monkeypatch.setattr(lp, "_openai_chat_create", fake_create)
    lp._complete_openai("sys", "hello", "gpt-x", 0.0, 100, images=IMG)
    user = rec.kwargs["messages"][1]["content"]
    assert user[0] == {"type": "text", "text": "hello"}
    assert user[1]["type"] == "image_url"
    assert user[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_bedrock_image_block(monkeypatch):
    rec = _Recorder()

    class _Client:
        @staticmethod
        def converse(modelId=None, **body):
            rec.kwargs = body
            return {"output": {"message": {"content": [{"text": "{}"}]}},
                    "usage": {"inputTokens": 1, "outputTokens": 1}, "stopReason": "end_turn"}

    monkeypatch.setattr(lp, "_get_bedrock", lambda: _Client())
    lp._complete_bedrock("sys", "hello", "anthropic.claude", 0.0, 100, images=IMG)
    content = rec.kwargs["messages"][0]["content"]
    assert content[0]["image"]["format"] == "png"
    assert content[0]["image"]["source"]["bytes"] == IMG[0]["bytes"]
    assert content[-1] == {"text": "hello"}


def test_ollama_refuses_images():
    with pytest.raises(lp.ProviderError):
        lp._complete_ollama("sys", "hello", "llama", 0.0, 100, images=IMG)


def test_downscale_reencodes_large_png_to_jpeg():
    pytest.importorskip("PIL")
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (3000, 2000), (10, 20, 30)).save(buf, format="PNG")
    out = lp._prepare_images([{"bytes": buf.getvalue(), "media_type": "image/png"}])
    assert out[0]["media_type"] == "image/jpeg"
    w, h = Image.open(io.BytesIO(out[0]["bytes"])).size
    assert max(w, h) <= lp._IMAGE_MAX_EDGE   # 3000px long edge downscaled to <=1568
