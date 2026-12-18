from src.retrieval.bm25 import tokenize
from src.retrieval.check_rules import check_rules


def test_tokenize_drops_markdown_case_and_stopwords():
    assert tokenize("**Level 7** or higher: 2 tributes.") == ["level", "7", "higher", "2", "tributes"]


def test_check_rules_follows_the_tools_contract():
    # BM25 here, so the test needs no model download; the output format is the same for every retriever
    out = check_rules("how many tributes for a level 7 monster?", retriever="bm25")
    assert out["tool"] == "check_rules"
    assert len(out["results"]) == 2                      # k=2 by default
    assert out["results"][0]["id"] == "R-SUM-02"
    scores = [r["score"] for r in out["results"]]
    assert scores == sorted(scores, reverse=True)
    for r in out["results"]:
        assert set(r) == {"id", "title", "text", "score"}
