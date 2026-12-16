import json
import random
from collections import Counter

import pytest

from src.engine.adapt_decks import adapt_deck
from src.engine.cards import (DECK_SIZE, MAX_COPIES, REMOVED, SCRIPTED, VANILLA,
                              Kind, kind_of, load_deck)

DECKS = ["data/decks/yugi_playable.json", "data/decks/kaiba_playable.json"]


def test_classification_is_consistent():
    assert 15 <= len(SCRIPTED) <= 25
    assert not (SCRIPTED & VANILLA) and not (SCRIPTED & set(REMOVED)) and not (VANILLA & set(REMOVED))


def test_kind_of():
    assert kind_of("Spell Card") == Kind.SPELL
    assert kind_of("Trap Card") == Kind.TRAP
    assert kind_of("Flip Effect Monster") == Kind.MONSTER


@pytest.mark.parametrize("path", DECKS)
def test_playable_deck_rules(path):
    deck = load_deck(path)
    names = Counter(c.name for c in deck)
    assert len(deck) == DECK_SIZE
    assert max(names.values()) <= MAX_COPIES
    assert not set(names) & set(REMOVED)
    for c in deck:
        assert (c.effect is not None) == (c.name in SCRIPTED)
        if c.kind != Kind.MONSTER:
            assert c.effect is not None, f"{c.name}: unscripted spell/trap left in the deck"


@pytest.mark.parametrize("name", ["yugi", "kaiba"])
def test_adapt_deck_is_deterministic(name):
    raw = json.load(open(f"data/decks/{name}.json", encoding="utf-8"))
    a = adapt_deck(raw, random.Random(f"42-{name}"))
    b = adapt_deck(raw, random.Random(f"42-{name}"))
    assert [c["name"] for c in a[0]] == [c["name"] for c in b[0]]
