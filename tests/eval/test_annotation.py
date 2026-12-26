"""F12: annotation checks, kappa, blind export and the dev/test split."""
from collections import Counter

import pytest

from src.eval import annotation as ann

POOLS = {"kaiba": {1: {"name": "Trap Hole", "desc": "When your opponent Normal Summons a monster: destroy it."},
                   2: {"name": "Dark Hole", "desc": "Destroy all monsters on the field."},
                   3: {"name": "Battle Ox", "desc": "A monster with sharp horns."}}}
SECTIONS = {"R-SUM-01": "### R-SUM-01 Normal Summon\nOnce per turn.",
            "R-SUM-02": "### R-SUM-02 Tribute Summon\nLevel 7 needs two tributes.",
            "R-BAT-01": "### R-BAT-01 Who can attack\nAttack position monsters."}


def card(qid="c-001", **kw):
    return {"qid": qid, "query": "trap against summons", "type": "descriptive", "pool": "kaiba",
            "relevant_ids": [1], "llm_drafted": False, **kw}


def rule(qid="rq-001", **kw):
    return {"qid": qid, "question": "how many tributes for level 7?", "query_type": "summon",
            "relevant_chunk_ids": ["R-SUM-02"], "reference_answer": "Two.", "split": "dev", **kw}


def test_valid_entries_pass():
    assert ann.check_cards([card()], POOLS) == ([], [])
    assert ann.check_rules([rule()], SECTIONS) == ([], [])


@pytest.mark.parametrize("bad, message", [
    ({"relevant_ids": [99]}, "not in the kaiba deck"),
    ({"relevant_ids": []}, "no relevant card"),
    ({"type": "vibe"}, "type"),
    ({"pool": "joey"}, "pool"),
    ({"qid": "c1"}, "qid must look like"),
])
def test_card_errors(bad, message):
    errors, _ = ann.check_cards([card(**bad)], POOLS)
    assert any(message in e for e in errors), errors


@pytest.mark.parametrize("bad, message", [
    ({"relevant_chunk_ids": ["R-XXX-09"]}, "does not exist"),
    ({"relevant_chunk_ids": []}, "no relevant section"),
    ({"reference_answer": " "}, "empty reference answer"),
    ({"split": "train"}, "split must be dev or test"),
    ({"qid": "r-001"}, "qid must look like rq-001"),
])
def test_rules_errors(bad, message):
    errors, _ = ann.check_rules([rule(**bad)], SECTIONS)
    assert any(message in e for e in errors), errors


def test_copied_card_text_is_an_error_unless_explained():
    copied = card(query="when your opponent normal summons a monster destroy it")
    errors, _ = ann.check_cards([copied], POOLS)
    assert any("rewrite" in e for e in errors)
    errors, warnings = ann.check_cards([{**copied, "notes": "no other way to say it"}], POOLS)
    assert not errors and warnings


def test_copied_rules_phrase_is_flagged():
    assert ann.copied_phrase("does level 7 need two tributes here", SECTIONS["R-SUM-02"]) is None
    assert ann.copied_phrase("so level 7 needs two tributes right", SECTIONS["R-SUM-02"]) \
        == "level 7 needs two tributes"


def test_kappa_is_one_for_identical_labels_and_lower_otherwise():
    a = [card("c-001"), card("c-002", relevant_ids=[2], type="functional")]
    same = ann.kappa_report(a, a, pools=POOLS)
    assert same["kappa"] == 1.0 and same["pairs"] == 6 and same["type_kappa"] == 1.0
    b = [card("c-001"), card("c-002", relevant_ids=[2, 3], type="functional")]
    diff = ann.kappa_report(a, b, pools=POOLS)
    assert diff["kappa"] < 1.0 and diff["agreement_on_relevant"] == pytest.approx(2 / 3, abs=1e-3)


def test_blind_removes_labels():
    rows = [card(f"c-{i:03d}") for i in range(1, 11)]
    out = ann.blind(rows, n=4)
    assert len(out) == 4
    assert all(r["relevant_ids"] == [] and r["type"] is None for r in out)
    assert ann.blind(rows, n=4) == out                     # same seed, same subset


def test_split_is_stratified_and_deterministic():
    rows = [card(f"c-{i:03d}", type=t) for i, t in enumerate(["name"] * 3 + ["attribute"] * 9, 1)]
    out = ann.make_split(rows, 1 / 3, seed=42)
    dev = Counter(r["type"] for r in out if r["split"] == "dev")
    assert dev == {"name": 1, "attribute": 3}
    assert out == ann.make_split(rows, 1 / 3, seed=42)


def test_sections_are_read_from_rules_md():
    sections = ann.load_sections()
    assert "R-SUM-02" in sections and "R-GLO-01" in sections
    assert "Level 7 or higher: 2 tributes" in sections["R-SUM-02"]
    assert all(text.startswith(f"### {sid}") for sid, text in sections.items())


@pytest.mark.skipif(not all(p.exists() for p in ann.DECK_PATHS.values()),
                    reason="playable decks not built (data/decks/*.json are not in git)")
def test_committed_query_files_pass_the_check():
    errors, _, rows = ann.check_all()
    assert errors == []
    assert rows["cards"] and rows["rules"]


def test_frozen_rules_set_is_the_one_the_retrieval_evaluation_reads():
    from src.eval.retrieval import QUERIES_PATH, load_queries
    assert QUERIES_PATH == ann.RULES_TESTSET
    rows = ann.load_jsonl(ann.RULES_TESTSET)
    assert len(load_queries("dev")) + len(load_queries("test")) == len(rows)
    errors, _ = ann.check_rules(rows, ann.load_sections())
    assert errors == []
