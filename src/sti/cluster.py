"""Cluster extracted issues by meaning: embed the `issue` field, then KMeans.

Usage: python -m sti.cluster
Reads data/out/insights.csv; writes data/out/clusters.csv and caches embeddings in data/out/emb.npy.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from sti.run_batch import OUT_DIR

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
K_RANGE = range(4, 13)
SEED = 42


def load_issues(path: Path) -> pd.DataFrame:
    """Rows with a non-empty issue (failed extractions have none)."""
    df = pd.read_csv(path, keep_default_na=False)[["number", "issue"]]
    return df[df["issue"].str.strip() != ""].reset_index(drop=True)


def embed(texts: list[str], out_dir: Path = OUT_DIR) -> np.ndarray:
    """Embed texts, reusing emb.npy when it was built from exactly these texts."""
    emb_path, meta_path = out_dir / "emb.npy", out_dir / "emb_meta.json"
    key = hashlib.sha256("\n".join([MODEL_NAME, *texts]).encode("utf-8")).hexdigest()
    if emb_path.exists() and meta_path.exists() and json.loads(meta_path.read_text())["key"] == key:
        print(f"Using cached embeddings: {emb_path}")
        return np.load(emb_path)

    from sentence_transformers import SentenceTransformer  # slow import; only when needed

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, emb)
    meta_path.write_text(json.dumps({"model": MODEL_NAME, "n": len(texts), "key": key}))
    return emb


def best_kmeans(emb: np.ndarray, ks=K_RANGE, seed: int = SEED) -> tuple[int, dict, np.ndarray]:
    """Fit KMeans for each k; return the best k by silhouette, all scores, and its labels."""
    scores, labels = {}, {}
    for k in ks:
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(emb)
        labels[k] = km.labels_
        scores[k] = float(silhouette_score(emb, km.labels_, metric="cosine"))
    best = max(scores, key=scores.get)
    return best, scores, labels[best]


def main() -> None:
    issues = load_issues(OUT_DIR / "insights.csv")
    print(f"{len(issues)} issues with an extracted issue field")
    emb = embed(issues["issue"].tolist())

    best, scores, labels = best_kmeans(emb)
    print("\nSilhouette (cosine) by k:")
    for k, s in scores.items():
        print(f"  k={k:2}: {s:.4f}{'  <- best' if k == best else ''}")

    out = pd.DataFrame({"number": issues["number"], "cluster_id": labels})
    out.to_csv(OUT_DIR / "clusters.csv", index=False)
    print(f"\nCluster sizes (k={best}):")
    print(out["cluster_id"].value_counts().sort_index().to_string())
    print(f"\nsaved: {OUT_DIR / 'clusters.csv'}, {OUT_DIR / 'emb.npy'}")


if __name__ == "__main__":
    main()
