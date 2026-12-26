import numpy as np

from src.retrieval.dense import DenseRetriever, clean

DOCS = [{"id": "A", "text": "Equal ATK: both monsters are destroyed"},
        {"id": "B", "text": "Draw one card at the start of the turn"}]


def fake_encoder(texts):
    """Stand-in for the model (no download): one dimension per keyword, unit length."""
    words = ["monsters", "destroyed", "card", "turn"]
    v = np.array([[t.lower().count(w) for w in words] for t in texts], dtype=float) + 1e-6
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_clean_drops_markdown():
    assert clean("**Effect:** destroy") == "Effect: destroy"


def test_dense_ranks_by_cosine_similarity():
    r = DenseRetriever(DOCS, encoder=fake_encoder)
    hits = r.search("which monsters are destroyed?", k=2)
    assert [h["id"] for h in hits] == ["A", "B"]
    assert hits[0]["score"] > hits[1]["score"]
