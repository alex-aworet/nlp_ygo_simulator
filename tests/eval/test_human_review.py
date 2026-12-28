import pytest

from src.eval import annotation, human_review
from src.eval.rag_faithfulness import human_sample


def test_the_sample_is_balanced_and_stable():
    rows = human_sample()
    assert len({r["qid"] for r in rows}) == 30 and rows == human_sample()
    assert sorted(r["condition"] for r in rows) == ["closed_book"] * 10 + ["gold"] * 10 + ["rag"] * 10


@pytest.mark.skipif(not all(p.exists() for p in annotation.DECK_PATHS.values()), reason="decks not built")
def test_the_page_hides_the_grades_and_the_labels():
    data = human_review.page_data()
    assert set(data["rag"][0]) == {"qid", "question", "reference", "answer", "read", "truth"}
    assert len(data["cards"]) == 30 and set(data["cards"][0]) == {"qid", "query", "pool"}
