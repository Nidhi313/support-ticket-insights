import numpy as np
import pandas as pd
import pytest

from sti import cluster


@pytest.fixture
def emb():
    """Synthetic normalized embeddings: 8 well-separated groups of 15 points (no model download)."""
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(8, 384))
    points = np.repeat(centers, 15, axis=0) + rng.normal(scale=0.05, size=(120, 384))
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def test_same_seed_same_clusters(emb):
    k1, scores1, labels1 = cluster.best_kmeans(emb, seed=7)
    k2, scores2, labels2 = cluster.best_kmeans(emb, seed=7)
    assert k1 == k2
    assert scores1 == scores2
    assert np.array_equal(labels1, labels2)


def test_every_issue_gets_exactly_one_cluster(emb):
    best, scores, labels = cluster.best_kmeans(emb)
    assert set(scores) == set(cluster.K_RANGE)
    assert labels.shape == (len(emb),)  # one label per issue
    assert set(labels) == set(range(best))  # every cluster used, ids 0..k-1
    assert best == 8  # recovers the planted groups


def test_main_writes_one_row_per_issue(monkeypatch, tmp_path, emb):
    n = len(emb)
    issues = pd.DataFrame({"number": range(1000, 1000 + n), "issue": [f"issue {i}" for i in range(n)]})
    failed = pd.DataFrame({"number": [1, 2], "issue": ["", "  "]})  # failed extractions
    pd.concat([issues, failed]).to_csv(tmp_path / "insights.csv", index=False)
    monkeypatch.setattr(cluster, "OUT_DIR", tmp_path)
    monkeypatch.setattr(cluster, "embed", lambda texts: emb[: len(texts)])

    cluster.main()
    out = pd.read_csv(tmp_path / "clusters.csv")
    assert list(out.columns) == ["number", "cluster_id"]
    assert sorted(out["number"]) == sorted(issues["number"])  # each once; failed rows skipped
    assert out["number"].is_unique and out["cluster_id"].notna().all()


def test_embedding_cache_reused_only_for_same_texts(monkeypatch, tmp_path):
    calls = []

    class FakeModel:
        def __init__(self, *a, **k):
            pass

        def encode(self, texts, **k):
            calls.append(list(texts))
            return np.ones((len(texts), 3))

    import sentence_transformers
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeModel)
    cluster.embed(["a", "b"], out_dir=tmp_path)
    cluster.embed(["a", "b"], out_dir=tmp_path)  # cached
    cluster.embed(["a", "c"], out_dir=tmp_path)  # texts changed -> re-embed
    assert calls == [["a", "b"], ["a", "c"]]
