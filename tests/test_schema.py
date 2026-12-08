import pytest
from pydantic import ValidationError

from sti.schema import TicketInsight

VALID = {
    "issue": "Login loops back to the sign-in page",
    "area": "auth",
    "urgency": "high",
    "mood": "frustrated",
    "quote": "I can't get into my project",
}


def test_valid_passes():
    assert TicketInsight(**VALID).area == "auth"


def test_wrong_urgency_fails():
    with pytest.raises(ValidationError):
        TicketInsight(**{**VALID, "urgency": "urgent"})


def test_missing_field_fails():
    data = {k: v for k, v in VALID.items() if k != "quote"}
    with pytest.raises(ValidationError):
        TicketInsight(**data)


def test_issue_over_15_words_fails():
    with pytest.raises(ValidationError):
        TicketInsight(**{**VALID, "issue": " ".join(["word"] * 16)})
