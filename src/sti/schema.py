"""Structured insight extracted from one support ticket."""

from typing import Literal

from pydantic import BaseModel, field_validator

Area = Literal[
    "auth", "docs", "platform", "studio", "self_hosted",
    "database", "edge_functions", "storage", "other",
]


class TicketInsight(BaseModel):
    issue: str
    area: Area
    urgency: Literal["low", "medium", "high"]
    mood: Literal["angry", "frustrated", "neutral", "positive"]
    quote: str

    @field_validator("issue")
    @classmethod
    def issue_max_15_words(cls, v: str) -> str:
        if len(v.split()) > 15:
            raise ValueError("issue must be at most 15 words")
        return v
