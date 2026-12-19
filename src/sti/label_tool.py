"""Interactive terminal tool for hand-labelling the gold set. Type q at any prompt to quit."""

import sys
from typing import Callable, get_args

import pandas as pd

from sti.make_gold import GOLD_FILE, LABEL_COLUMNS, LABELS_DIR, LABELS_FILE
from sti.schema import TicketInsight

MAX_TEXT_CHARS = 1500


class Quit(Exception):
    """Raised when the user types q."""


def ask(prompt: str, ok: Callable[[str], bool], error: str) -> str:
    """Ask until ok(answer) is true; raise Quit on q."""
    while True:
        answer = input(prompt).strip()
        if answer.lower() == "q":
            raise Quit
        if ok(answer):
            return answer
        print(f"  {error}")


def choose(name: str) -> str:
    options = get_args(TicketInsight.model_fields[name].annotation)
    menu = "  ".join(f"{i}) {opt}" for i, opt in enumerate(options, 1))
    valid = {str(i) for i in range(1, len(options) + 1)}
    answer = ask(f"{name}: {menu}\n> ", valid.__contains__, f"Enter 1 to {len(options)}.")
    return options[int(answer) - 1]


def is_done(labels: pd.DataFrame) -> pd.Series:
    return (labels[LABEL_COLUMNS] != "").all(axis=1)


def main() -> None:
    for stream in (sys.stdin, sys.stdout):  # Git Bash defaults to cp1252
        stream.reconfigure(encoding="utf-8", errors="replace")
    texts = pd.read_csv(LABELS_DIR / GOLD_FILE).set_index("number")["text"]
    labels_path = LABELS_DIR / LABELS_FILE
    labels = pd.read_csv(labels_path, dtype=str, keep_default_na=False)
    try:
        for i, number in labels.loc[~is_done(labels), "number"].items():
            text = texts[int(number)]
            shown = text[:MAX_TEXT_CHARS] + ("\n[... cut]" if len(text) > MAX_TEXT_CHARS else "")
            bar = "=" * 70
            print(f"\n{bar}\n{is_done(labels).sum()}/{len(labels)} done | issue #{number}\n{bar}")
            print(f"{shown}\n{'-' * 70}")
            insight = TicketInsight(
                area=choose("area"),
                urgency=choose("urgency"),
                mood=choose("mood"),
                issue=ask(
                    "issue (max 15 words)\n> ",
                    lambda a: 0 < len(a.split()) <= 15,
                    "Use 1 to 15 words.",
                ),
                quote=ask(
                    "quote (exact sentence from the text)\n> ",
                    lambda a: bool(a) and a in text,  # noqa: B023 - used immediately
                    "Not an exact substring of the text; paste it again.",
                ),
            )
            for col in LABEL_COLUMNS:
                labels.at[i, col] = getattr(insight, col)
            labels.to_csv(labels_path, index=False)
    except (Quit, KeyboardInterrupt, EOFError):
        print("\nStopped; progress is saved.")
    print(f"{is_done(labels).sum()}/{len(labels)} done.")


if __name__ == "__main__":
    main()
