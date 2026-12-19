import json
from types import SimpleNamespace as NS

import pytest

import sti.extract as ex
from sti import config

TEXT = "My login keeps looping {not a placeholder}. Please help."


def reply(**overrides):
    data = {"issue": "Login loops", "area": "auth", "urgency": "high",
            "mood": "frustrated", "quote": "My login keeps looping"}
    return json.dumps({**data, **overrides})


BAD = reply(area="dashboard")  # not an allowed area -> ValidationError


class FakeClient:
    """Stands in for OpenAI(): returns canned replies and records each call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return NS(choices=[NS(message=NS(content=self.replies.pop(0)))],
                  usage=NS(prompt_tokens=100, completion_tokens=20))


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Use a test prompt file and settings; returns a function that installs replies."""
    (tmp_path / "extract_vtest.txt").write_text("PROMPT {\"json\": 1}\nTicket: {text}", encoding="utf-8")
    monkeypatch.setattr(ex, "PROMPTS_DIR", tmp_path)
    monkeypatch.setattr(config, "PROMPT_VERSION", "vtest")
    monkeypatch.setattr(config, "REASONING_EFFORT", "low")

    def install(*replies):
        client = FakeClient(replies)
        monkeypatch.setattr(ex, "get_client", lambda: client)
        return client

    return install


def test_valid_first_try(fake):
    client = fake(reply())
    insight, log = ex.extract_one(TEXT, "test-model")
    assert insight.area == "auth"
    assert len(client.calls) == 1
    assert log["valid"] and not log["retried"]
    assert log["model"] == "test-model"
    assert (log["input_tokens"], log["output_tokens"]) == (100, 20)


def test_retry_then_valid(fake):
    client = fake(BAD, reply())
    insight, log = ex.extract_one(TEXT, "test-model")
    assert insight.area == "auth"
    assert log["valid"] and log["retried"]
    assert (log["input_tokens"], log["output_tokens"]) == (200, 40)
    retry_prompt = client.calls[1]["messages"][0]["content"]
    assert "failed validation" in retry_prompt and "dashboard" in retry_prompt


def test_retry_then_fail_returns_none(fake):
    client = fake(BAD, "not json at all")
    insight, log = ex.extract_one(TEXT, "test-model")
    assert insight is None
    assert len(client.calls) == 2
    assert not log["valid"] and log["retried"] and not log["quote_found"]


@pytest.mark.parametrize(
    "quote, expected",
    [("my LOGIN keeps looping", True), ("this sentence is not there", False), ("   ", False)],
)
def test_quote_found(fake, quote, expected):
    fake(reply(quote=quote))
    insight, log = ex.extract_one(TEXT, "test-model")
    assert insight is not None  # quote_found never fails the extraction
    assert log["quote_found"] is expected


def test_settings_passed_through(fake, monkeypatch):
    monkeypatch.setattr(config, "REASONING_EFFORT", "medium")
    client = fake(reply())
    _, log = ex.extract_one(TEXT, "test-model")
    call = client.calls[0]
    assert call["reasoning_effort"] == "medium"
    assert call["temperature"] == 0
    assert call["model"] == "test-model"
    assert call["response_format"]["json_schema"]["name"] == "TicketInsight"
    assert call["messages"][0]["content"] == 'PROMPT {"json": 1}\nTicket: ' + TEXT
    assert log["prompt_version"] == "vtest"


def test_unknown_prompt_version_raises(fake, monkeypatch):
    monkeypatch.setattr(config, "PROMPT_VERSION", "v999")
    fake(reply())
    with pytest.raises(FileNotFoundError, match="PROMPT_VERSION"):
        ex.extract_one(TEXT, "test-model")


def test_empty_model_raises(fake):
    fake(reply())
    with pytest.raises(ValueError, match="CHEAP_MODEL"):
        ex.extract_one(TEXT, "")
