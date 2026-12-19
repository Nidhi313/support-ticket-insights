import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

import sti.themes as th
from sti.scoring import rank_clusters

VALID = {"name": "Self-hosted Docker setup fails",
         "summary": "Users cannot start self-hosted Supabase.",
         "suggested_fix": "Add a docker compose troubleshooting page.",
         "example_numbers": [1, 2, 3]}


class FakeClient:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return NS(choices=[NS(message=NS(content=self.replies.pop(0)))],
                  usage=NS(prompt_tokens=10, completion_tokens=5))


# --- Theme validation -------------------------------------------------------

def test_valid_theme():
    theme = th.Theme.model_validate(VALID, context={"allowed": {1, 2, 3, 4}})
    assert theme.example_numbers == [1, 2, 3]


@pytest.mark.parametrize("bad", [
    {"name": "one two three four five six"},  # > 5 words
    {"example_numbers": [1, 2]},               # not exactly 3
    {"example_numbers": [1, 2, 3, 4]},
    {"suggested_fix": None},
])
def test_invalid_theme(bad):
    with pytest.raises(ValidationError):
        th.Theme.model_validate({**VALID, **bad})


def test_example_number_outside_cluster_fails():
    with pytest.raises(ValidationError, match=r"\[99\] are not in this cluster"):
        th.Theme.model_validate({**VALID, "example_numbers": [1, 2, 99]},
                                context={"allowed": {1, 2, 3}})


def test_outside_number_triggers_retry_then_none(monkeypatch):
    bad = json.dumps({**VALID, "example_numbers": [1, 2, 99]})
    client = FakeClient([bad, bad])
    monkeypatch.setattr(th, "get_client", lambda: client)
    theme, log = th.name_cluster("prompt", {1, 2, 3}, "m")
    assert theme is None and log["retried"] and not log["valid"]
    assert "not in this cluster" in client.calls[1]["messages"][0]["content"]


def test_retry_then_valid(monkeypatch):
    client = FakeClient([json.dumps({**VALID, "example_numbers": [1, 2, 99]}), json.dumps(VALID)])
    monkeypatch.setattr(th, "get_client", lambda: client)
    theme, log = th.name_cluster("prompt", {1, 2, 3}, "m")
    assert theme.name == VALID["name"] and log["retried"] and log["valid"]
    assert client.calls[0]["response_format"]["json_schema"]["name"] == "Theme"


# --- ranking ----------------------------------------------------------------

FAKE = pd.DataFrame({
    "cluster_id": [0, 0, 1, 1, 1, 2, 2],
    "urgency":    ["low", "low", "high", "high", "medium", "high", "high"],
})  # scores: c0 = 2*1 = 2, c1 = 3*2.67 = 8, c2 = 2*3 = 6


def test_ranking_order_on_fake_table():
    ranked = rank_clusters(FAKE)
    assert ranked["cluster_id"].tolist() == [1, 2, 0]
    assert ranked["pct_high"].tolist() == [67, 100, 0]


def test_build_themes_follows_rank_order(monkeypatch, tmp_path):
    numbers = list(range(100, 107))
    pd.DataFrame({"number": numbers, "issue": [f"issue {n}" for n in numbers],
                  "area": "auth", "urgency": FAKE["urgency"], "mood": "neutral", "quote": "q"}
                 ).to_csv(tmp_path / "insights.csv", index=False)
    pd.DataFrame({"number": numbers, "cluster_id": FAKE["cluster_id"]}
                 ).to_csv(tmp_path / "clusters.csv", index=False)
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(7, 4))
    monkeypatch.setattr(th, "embed", lambda texts, out_dir: emb / np.linalg.norm(emb, axis=1, keepdims=True))
    monkeypatch.setattr(th, "SLEEP_S", 0)

    def reply_for(prompt):  # name each cluster after its first listed issue number
        nums = [int(line.split(" | ")[0]) for line in prompt.split("{issues}")[-1].splitlines()
                if " | " in line and line.split(" | ")[0].isdigit()]
        return json.dumps({**VALID, "name": f"Cluster of {min(nums)}",
                           "example_numbers": (nums * 3)[:3]})

    client = FakeClient([])
    client.create = lambda **kw: NS(choices=[NS(message=NS(content=reply_for(kw["messages"][0]["content"])))],
                                    usage=NS(prompt_tokens=1, completion_tokens=1))
    client.chat = NS(completions=NS(create=client.create))
    monkeypatch.setattr(th, "get_client", lambda: client)

    themes = th.build_themes("m", out_dir=tmp_path)
    assert [t["cluster_id"] for t in themes] == [1, 2, 0]
    assert [t["name"] for t in themes] == ["Cluster of 102", "Cluster of 105", "Cluster of 100"]
    saved = json.loads((tmp_path / "themes.json").read_text())
    assert [t["rank"] for t in saved] == [1, 2, 3]
