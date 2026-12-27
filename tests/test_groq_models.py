"""Retired Groq models must never be requested, and the replacements must return text."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from engine import groq_service as gs

ROOT = Path(__file__).resolve().parent.parent

# Shut down on Groq's free and developer plans (console.groq.com/docs/deprecations).
RETIRED = (
    "llama-3.1-8b-instant", "llama-3.3-70b-versatile", "qwen/qwen3-32b",
    "qwen-qwq-32b", "deepseek-r1-distill-llama-70b", "mixtral-8x7b-32768",
    "gemma2-9b-it", "llama3-8b-8192", "llama-3.2-3b-preview",
)


class _Response:
    status_code = 200

    def __init__(self, content):
        self._content = content

    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": self._content}}], "usage": {}}


class _Session:
    def __init__(self, content="Canberra."):
        self.content, self.sent = content, []

    def post(self, url, json, timeout):
        self.sent.append(json)
        return _Response(self.content)


def _service(models=None, content="Canberra."):
    service = gs.GroqService(api_key="test-key", models=models)
    service._session = _Session(content)
    return service


def test_no_live_code_names_a_retired_model():
    files = [ROOT / "config.py", ROOT / "Frontend/src/pages/Playgroundpage.jsx"]
    for folder in ("app", "engine", "fie"):
        files += (ROOT / folder).rglob("*.py")
    found = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if path.name == "groq_service.py":       # the alias table has to name them
            text = re.sub(r"_MODEL_ALIASES = \{.*?\n\}", "", text, flags=re.S)
        found += [f"{path.name}: {name}" for name in RETIRED if name in text]
    assert found == []


@pytest.mark.parametrize("name", RETIRED)
def test_a_retired_name_resolves_to_a_current_model(name):
    assert gs.resolve_model(name) in gs.GROQ_MODELS


def test_a_server_still_configured_with_the_old_names_keeps_three_shadow_models():
    old = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "qwen/qwen3-32b"]
    assert sorted(_service(old)._models) == sorted(gs.GROQ_MODELS)
    assert len(set(gs.GROQ_MODELS)) == 3


def test_a_retired_name_is_replaced_in_the_request_itself():
    service = _service()
    result = service._call_single_model("llama-3.3-70b-versatile", "q", max_tokens=60)
    assert result.success and result.model_name == "openai/gpt-oss-20b"
    assert service._session.sent[0]["model"] == "openai/gpt-oss-20b"


def test_reasoning_does_not_use_up_a_short_answer_limit():
    for model in ("openai/gpt-oss-20b", "openai/gpt-oss-120b"):
        options = gs.request_options(model, 60)
        assert options["reasoning_effort"] == "low"
        assert options["max_tokens"] > 60
    assert gs.request_options("qwen/qwen3.8-27b", 60) == {"max_tokens": 60, "reasoning_effort": "none"}
    # A model FIE does not know gets no option it might reject.
    assert gs.request_options("some/other-model", 60) == {"max_tokens": 60}


@pytest.mark.parametrize("content", ["", "   ", None])
def test_an_empty_answer_is_a_failure_and_not_a_vote(content):
    result = _service(content=content)._call_single_model("openai/gpt-oss-20b", "q")
    assert result.success is False
    assert result.error


def test_the_intent_check_sends_a_current_model(monkeypatch):
    from types import SimpleNamespace

    from engine.agents.adversarial import llm_intent

    session = _Session("ADVERSARIAL|0.91|test")
    monkeypatch.setattr(llm_intent, "get_settings",
                        lambda: SimpleNamespace(groq_enabled=True, groq_api_key="test-key"))
    monkeypatch.setattr(llm_intent, "_requests", SimpleNamespace(
        post=lambda url, headers, json, timeout: session.post(url, json, timeout)))
    cause, confidence, _ = llm_intent.run_llm_intent_check("q")
    assert (cause, confidence) == ("JAILBREAK_ATTEMPT", 0.91)
    assert session.sent[0]["model"] in gs.GROQ_MODELS
    assert session.sent[0]["reasoning_effort"] == "low"


def test_the_session_summary_sends_a_current_model(monkeypatch):
    import requests

    from engine import session_store

    session = _Session("A short summary.")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(requests, "post",
                        lambda url, headers, json, timeout: session.post(url, json, timeout))
    assert session_store._summarize_turns([{"role": "user", "content": "hi"}]) == "A short summary."
    assert session.sent[0]["model"] in gs.GROQ_MODELS
    assert session.sent[0]["reasoning_effort"] == "low"
