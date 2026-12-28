from src.retrieval.rerank import RerankRetriever


class Fixed:
    """First stage that always proposes the same candidates, in this order."""
    def __init__(self, docs):
        self.docs = docs

    def search(self, query, k):
        return [{**d, "score": 0.0} for d in self.docs[:k]]


def keyword_scorer(question, texts):
    """Stand-in for the cross-encoder (no download): counts the question's words in each text."""
    words = question.lower().split()
    return [sum(w in t.lower() for w in words) for t in texts]


def test_rerank_reorders_the_candidates():
    docs = [{"id": "A", "text": "draw a card"}, {"id": "B", "text": "tribute two monsters for level 7"}]
    r = RerankRetriever(Fixed(docs), scorer=keyword_scorer)
    hits = r.search("tribute level 7", k=2)
    assert [h["id"] for h in hits] == ["B", "A"]


def test_rerank_only_reads_depth_candidates():
    docs = [{"id": str(i), "text": "x"} for i in range(10)]
    seen = []
    r = RerankRetriever(Fixed(docs), scorer=lambda q, t: seen.append(len(t)) or [0] * len(t), depth=4)
    r.search("q", k=2)
    assert seen == [4]


def test_candidates_after_depth_keep_their_first_stage_order():
    docs = [{"id": str(i), "text": f"t{i}"} for i in range(6)]
    r = RerankRetriever(Fixed(docs), scorer=lambda q, t: list(range(len(t))), depth=3)  # reverses the first 3
    assert [h["id"] for h in r.search("q", k=5)] == ["2", "1", "0", "3", "4"]


def test_nan_scores_are_an_error():
    import pytest
    import torch
    from types import SimpleNamespace

    from src.retrieval.rerank import CrossEncoderScorer
    scorer = CrossEncoderScorer.__new__(CrossEncoderScorer)      # no model to load
    scorer.torch = torch
    scorer.tokenizer = lambda *a, **k: {}
    scorer.model = lambda **k: SimpleNamespace(logits=torch.tensor([[1.0], [float("nan")]]))
    with pytest.raises(RuntimeError, match="NaN"):
        scorer("question", ["a", "b"])
