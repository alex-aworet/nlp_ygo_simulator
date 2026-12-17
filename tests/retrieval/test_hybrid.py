from src.retrieval.hybrid import HybridRetriever


class Fixed:
    """A retriever that always returns the same ranking."""
    def __init__(self, ids):
        self.ids = ids

    def search(self, query, k):
        return [{"id": i, "score": 1.0} for i in self.ids[:k]]


def test_rrf_prefers_a_rule_ranked_well_by_both():
    # A is 1st then 3rd, B is 2nd then 1st: B is better overall
    hybrid = HybridRetriever([Fixed(["A", "B", "C"]), Fixed(["B", "C", "A"])])
    assert [h["id"] for h in hybrid.search("q", k=3)] == ["B", "A", "C"]


def test_rrf_scores_add_up():
    hybrid = HybridRetriever([Fixed(["A", "B"]), Fixed(["B", "A"])], rrf_k=60)
    hits = hybrid.search("q", k=2)
    assert abs(hits[0]["score"] - (1 / 61 + 1 / 62)) < 1e-12
