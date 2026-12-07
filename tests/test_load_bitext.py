import pandas as pd
import pytest

from sti import load_bitext as lb


def fake_bitext() -> pd.DataFrame:
    rows = []
    for cat in ["ACCOUNT", "ORDER", "REFUND"]:
        for i in range(20):
            rows.append(
                {
                    "text": f"{cat.lower()} question {i}",
                    "category": cat,
                    "intent": f"{cat.lower()}_intent",
                }
            )
    rows.append({"text": "account question 0", "category": "ACCOUNT", "intent": "dup"})
    rows.append({"text": "   ", "category": "ORDER", "intent": "blank"})
    rows.append({"text": "", "category": "REFUND", "intent": "blank"})
    return pd.DataFrame(rows)


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.setattr(lb, "fetch_bitext", fake_bitext)
    monkeypatch.setattr(lb, "RAW_DIR", tmp_path)
    return lambda: lb.load_bitext(n_per_category=5, seed=42)


def test_columns(run, tmp_path):
    bench, train = run()
    assert list(bench.columns) == ["ticket_id", "text", "category", "intent"]
    assert list(train.columns) == ["text", "category", "intent"]
    assert bench["ticket_id"].iloc[0] == "B0001"
    assert bench["ticket_id"].is_unique
    assert (tmp_path / lb.BENCH_FILE).exists()
    assert (tmp_path / lb.TRAIN_FILE).exists()


def test_no_empty_text(run):
    bench, train = run()
    for df in (bench, train):
        assert df["text"].str.strip().ne("").all()


def test_sizes_and_no_overlap(run):
    bench, train = run()
    assert bench["category"].value_counts().eq(5).all()
    assert len(bench) + len(train) == 60  # duplicate and blank rows dropped
    assert set(bench["text"]).isdisjoint(train["text"])


def test_same_output_on_two_runs(run, tmp_path):
    bench1, train1 = run()
    csv1 = (tmp_path / lb.BENCH_FILE).read_text()
    bench2, train2 = run()
    pd.testing.assert_frame_equal(bench1, bench2)
    pd.testing.assert_frame_equal(train1, train2)
    assert (tmp_path / lb.BENCH_FILE).read_text() == csv1
