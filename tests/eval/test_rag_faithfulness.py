import json
from types import SimpleNamespace

import pytest

from src.eval import rag_faithfulness as rag


def test_the_judge_does_not_see_the_citations():
    assert rag.without_citations("No [R-SUM-02]. See R-BAT-01 (R-SUM-01, R-SUM-02).") == "No. See the rules."


def test_only_the_conditions_with_sections_get_them():
    rules = {"R-SUM-02": {"title": "Tribute Summon", "text": "two tributes"}}
    closed, read = (rag.answer_messages("How many?", ids, rules) for ids in ([], ["R-SUM-02"]))
    assert "two tributes" not in str(closed) and "cite" not in str(closed)
    assert "[R-SUM-02] Tribute Summon\ntwo tributes" in read[1]["content"]


def test_a_grade_cut_before_its_end_is_asked_again():
    replies = ['{"reason": "the ans', json.dumps({"reason": "ok", "grade": "partial"})]
    llm = SimpleNamespace(chat=lambda *a, **k: (replies.pop(0), {}))
    assert rag.judge(llm, "s", "u", rag.POINTS)["grade"] == "partial"
    with pytest.raises(ValueError, match="no grade"):
        rag.judge(SimpleNamespace(chat=lambda *a, **k: ("{", {})), "s", "u", rag.POINTS)


def test_summary_pairs_the_conditions_by_question():
    def row(qid, cond, grade, read=()):
        r = {"qid": qid, "condition": cond, "relevant": ["A"], "read": list(read), "cited": list(read),
             "correctness": {"grade": grade}}
        return r | ({"faithfulness": {"grade": "supported"}} if read else {})
    rows = [row("q1", "closed_book", "wrong"), row("q2", "closed_book", "correct"),
            row("q1", "rag", "correct", ["A"]), row("q2", "rag", "partial", ["B"]),
            row("q1", "gold", "correct", ["A"]), row("q2", "gold", "correct", ["A"])]
    s = rag.summarize(rows, {"q1"})
    assert (s["closed_book"]["correct"], s["rag"]["correct"], s["gold"]["correct"]) == (0.5, 0.5, 1.0)
    assert s["rag"]["score"] == 0.75 and s["rag"]["cites_a_relevant_section"] == 0.5
    assert s["closed_book"]["simplified_rules"] == {"n": 1, "correct": 0.0}
    assert s["rag_by_search"]["missed"] == {"n": 1, "correct": 0.0}
