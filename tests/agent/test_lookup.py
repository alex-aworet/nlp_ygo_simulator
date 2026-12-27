"""Temporary BM25 backend of check_card / check_rules (docs/tools_contract.md)."""
import pytest

from src.engine.cards import SCRIPTED
from src.agent import lookup


def test_rule_sections_have_ids_and_text():
    secs = lookup.rule_sections()
    assert len(secs) > 60
    assert all(s["id"].startswith("R-") and s["text"] for s in secs)


def test_every_scripted_card_has_its_rule_section():
    ids = lookup.effect_rule_ids()
    assert SCRIPTED <= set(ids)


def test_check_card_exact_name():
    res = lookup.check_card("trap hole")
    assert res["match"] == "exact"
    c = res["results"][0]
    assert c["name"] == "Trap Hole" and c["engine"] == "scripted" and c["rules_id"] == "R-EFF-09"


def test_check_card_search_and_pools():
    res = lookup.check_card("destroy a monster that was just summoned", k=3)
    assert res["match"] == "search" and "Trap Hole" in [r["name"] for r in res["results"]]
    kaiba = lookup.check_card("Monster Reborn", pool="my_decklist", seat=1)
    assert kaiba["results"] and kaiba["results"][0]["name"] == "Monster Reborn"
    yugi = lookup.check_card("Monster Reborn", pool="my_decklist", seat=0)
    assert yugi["match"] == "search"            # not in Yugi's deck: no exact match
    with pytest.raises(ValueError):
        lookup.check_card("x", pool="my_decklist")


@pytest.mark.parametrize("question, expected", [
    ("How many tributes do I need for a Level 7 monster?", "R-SUM-02"),
    ("Can Trap Hole respond to a Special Summon?", "R-EFF-09"),
    pytest.param("What happens when I attack a face-down defense monster?", "R-BAT-04",
                 marks=pytest.mark.xfail(strict=True, reason=(
                     "known BM25 miss: the words 'face-down defense' match R-CRD-02 and R-BAT-01 "
                     "better than R-BAT-04; a case for the semantic retriever of check_rules"))),
])
def test_check_rules_top2(question, expected):
    ids = [r["id"] for r in lookup.check_rules(question)["results"]]
    assert expected in ids


def test_deck_is_read_from_own_cards():
    cards = lookup.card_catalogue()
    yugi_only = next(n for n, c in cards.items() if c["decks"] == ["yugi"])
    kaiba_only = next(n for n, c in cards.items() if c["decks"] == ["kaiba"])
    assert lookup.deck_of(["Dark Hole", yugi_only]) == "yugi"
    assert lookup.deck_of(["Dark Hole", "Trap Hole"]) is None          # cards of both decks
    assert lookup.deck_of([yugi_only, kaiba_only]) is None             # contradiction: unknown
    assert lookup.other_deck("yugi") == "kaiba"
