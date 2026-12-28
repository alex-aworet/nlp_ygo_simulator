"""The agent's real tools (src/agent/tools.py, RetrievalBackend): the team's retrievers on the index
of the deck cards. Skipped when the card database is not downloaded (data/cards.json is not in git)."""
from pathlib import Path

import pytest

from src.agent import tools

pytestmark = pytest.mark.skipif(not Path("data/cards.json").exists(),
                                reason="card database not downloaded")


@pytest.fixture(scope="module")
def real():
    return tools.RetrievalBackend()


def test_check_card_searches_one_deck_with_a_kind_filter(real):
    res = real.check_card("a trap that destroys a monster when it is summoned", pool="kaiba",
                          kind="trap", k=3)
    assert res["tool"] == "check_card" and res["retriever"] == "rerank" and len(res["results"]) == 3
    assert res["results"][0]["name"] == "Trap Hole"
    assert all(r["kind"] == "trap" and r["engine"] for r in res["results"])
    scores = [r["score"] for r in res["results"]]
    assert scores == sorted(scores, reverse=True)


def test_check_card_all_means_the_two_decks_played(real):
    res = real.check_card("spell that destroys every monster on the field", pool="all", k=5)
    assert res["results"][0]["name"] == "Dark Hole"
    assert all(r["engine"] is not None for r in res["results"])    # every hit is a deck card


def test_check_rules_returns_cited_sections(real):
    res = real.check_rules("how many monsters must be tributed for a level 7 monster?", k=2)
    assert res["retriever"] == "rerank" and len(res["results"]) == 2
    assert all(r["id"].startswith("R-") and r["text"] for r in res["results"])
