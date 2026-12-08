import pytest

from sti import fetch_issues as fi


def issue(number, body="Something is broken", **extra):
    item = {
        "number": number,
        "title": f"Issue {number}",
        "body": body,
        "labels": [{"name": "bug", "color": "red"}],
        "created_at": "2026-01-01T00:00:00Z",
        "state": "open",
        "user": {"login": "someone", "id": 1},
        "assignee": {"login": "someone-else"},
    }
    item.update(extra)
    return item


FIRST_URL = "https://api.github.com/repos/supabase/supabase/issues"
NEXT_URL = FIRST_URL + "?after=cursor1"
PAGES = {
    FIRST_URL: [
        issue(1),
        issue(2, pull_request={"url": "x"}),
        issue(3, body=None),
        issue(4, body="   "),
        issue(5, body="x" * 5000),
    ],
    NEXT_URL: [issue(6)],
}


class FakeResponse:
    status_code = 200
    headers: dict = {}

    def __init__(self, data, next_url=None):
        self._data = data
        self.links = {"next": {"url": next_url}} if next_url else {}

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


@pytest.fixture
def df(monkeypatch, tmp_path):
    def fake_get(url, headers, params, timeout):
        if url == FIRST_URL:
            assert params["state"] == "all" and params["per_page"] == 100
            return FakeResponse(PAGES[url], next_url=NEXT_URL)
        assert params is None
        return FakeResponse(PAGES[url])

    monkeypatch.setattr(fi.requests, "get", fake_get)
    monkeypatch.setattr(fi, "RAW_DIR", tmp_path)
    return fi.fetch_issues("supabase/supabase")


def test_prs_and_empty_bodies_dropped(df):
    assert list(df["number"]) == [1, 5, 6]


def test_no_user_fields(df):
    assert list(df.columns) == fi.COLUMNS
    assert not {"user", "assignee"} & set(df.columns)
    assert df["labels"].iloc[0] == ["bug"]


def test_body_cut_to_2000_chars(df):
    assert df["body"].str.len().max() == 2000
    row = df[df["number"] == 1].iloc[0]
    assert row["text"] == "Issue 1\n\nSomething is broken"


def test_saved_with_repo_name(df, tmp_path):
    assert (tmp_path / "issues_supabase.csv").exists()


def test_stops_at_n(monkeypatch, tmp_path):
    monkeypatch.setattr(
        fi.requests,
        "get",
        lambda *a, **k: FakeResponse([issue(i) for i in range(100)], next_url=NEXT_URL),
    )
    monkeypatch.setattr(fi, "RAW_DIR", tmp_path)
    assert len(fi.fetch_issues("supabase/supabase", n=150)) == 150
