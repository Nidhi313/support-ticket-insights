"""Fetch recent GitHub issues for a repository and save them as a CSV."""

import json
import sys
from pathlib import Path

import pandas as pd
import requests

from sti import config

API_URL = "https://api.github.com/repos/{repo}/issues"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
PER_PAGE = 100
MAX_BODY_CHARS = 2000
COLUMNS = ["number", "title", "body", "labels", "created_at", "state", "text"]


def _headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if config.GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {config.GITHUB_TOKEN}"
    return headers


def _to_row(item: dict) -> dict:
    title = item.get("title") or ""
    body = item["body"].strip()[:MAX_BODY_CHARS]
    return {
        "number": item["number"],
        "title": title,
        "body": body,
        "labels": [label["name"] for label in item.get("labels", [])],
        "created_at": item["created_at"],
        "state": item["state"],
        "text": f"{title}\n\n{body}",
    }


def output_path(repo: str) -> Path:
    return RAW_DIR / f"issues_{repo.split('/')[-1]}.csv"


def fetch_issues(repo: str, n: int = 2000) -> pd.DataFrame:
    """Fetch up to n of the newest issues (no PRs, no empty bodies) and save them."""
    rows: list[dict] = []
    url: str | None = API_URL.format(repo=repo)
    params: dict | None = {
        "state": "all",
        "sort": "created",
        "direction": "desc",
        "per_page": PER_PAGE,
    }
    # Follow the Link header's "next" URL (cursor-based): GitHub refuses
    # page numbers past ~100, and PRs can make up most of each page.
    while url and len(rows) < n:
        resp = requests.get(url, headers=_headers(), params=params, timeout=30)
        if resp.status_code in (403, 429) and resp.headers.get("X-RateLimit-Remaining") == "0":
            raise RuntimeError("GitHub rate limit reached; set GITHUB_TOKEN in .env.")
        resp.raise_for_status()
        for item in resp.json():
            if "pull_request" in item or not (item.get("body") or "").strip():
                continue
            rows.append(_to_row(item))
        url = resp.links.get("next", {}).get("url")
        params = None  # the next URL already carries the query string

    df = pd.DataFrame(rows[:n], columns=COLUMNS)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.assign(labels=df["labels"].map(json.dumps)).to_csv(output_path(repo), index=False)
    return df


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python -m sti.fetch_issues OWNER/REPO")
    repo = sys.argv[1]
    df = fetch_issues(repo)
    print(f"{len(df)} issues -> {output_path(repo)}")
    print("\nTop 15 labels:")
    print(df["labels"].explode().value_counts().head(15).to_string())


if __name__ == "__main__":
    main()
