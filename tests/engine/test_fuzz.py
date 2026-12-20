"""F9: fuzzing. RandomBot vs RandomBot through the same path as the agent (view, move dicts,
step_index), with the board checked after every move.

    pytest -q                       # everyday suite: 50 fuzz games (seeds 0-49)
    pytest -m fuzz -q               # full run before a release: 1000 games (seeds 0-999), ~5 min
"""
import json

import pytest

from src.engine.bots import RandomBot
from src.engine.cards import load_deck
from src.engine.engine import Engine
from src.engine.state import START_LP, ZONES

QUICK = 50
FULL = 1000


@pytest.fixture(scope="module")
def decks():
    return (load_deck("data/decks/yugi_playable.json"),
            load_deck("data/decks/kaiba_playable.json"))


def check_lp(before: list[int], eng, log_start: int):
    """LP change of each player == heals - damage logged by this move. LP above 8000 is
    therefore only possible after a heal (Dian Keto)."""
    s = eng.s
    for p in (0, 1):
        delta = 0
        for e in s.log[log_start:]:
            if e.get("target") == p and e["kind"] == "heal":
                delta += e["amount"]
            if e.get("target") == p and e["kind"] == "damage":
                delta -= e["amount"]
        assert s.players[p].lp == before[p] + delta, \
            f"player {p}: LP {before[p]} -> {s.players[p].lp}, log explains {delta:+d}"


def play_checked(decks, seed: int) -> Engine:
    """One RandomBot game; every rule-level invariant is checked after every move."""
    eng = Engine(*decks, seed=seed, first=seed % 2)
    bots = [RandomBot(seed), RandomBot(seed + 10_000)]
    healed = [False, False]
    for _ in range(20_000):                                   # safety net against a stuck game
        if eng.s.winner is not None:
            break
        p = eng.decider()
        moves = eng.moves_for(p)
        assert moves, "no legal move while the game is not over"
        assert [m["index"] for m in moves] == list(range(len(moves)))
        assert eng.moves_for(1 - p) == [], "both players have a decision at once"
        before, start = [pl.lp for pl in eng.s.players], len(eng.s.log)

        eng.step_index(bots[p].choose(eng.view(p), moves))

        eng.s.check_invariants()                              # cards counted, no duplicates, zones
        check_lp(before, eng, start)
        for q in (0, 1):
            healed[q] |= any(e["kind"] == "heal" and e.get("target") == q for e in eng.s.log[start:])
            assert eng.s.players[q].lp <= START_LP or healed[q], f"player {q} above {START_LP} LP without a heal"
            assert len(eng.s.players[q].field_monsters()) <= ZONES
    else:
        pytest.fail("game did not end")
    assert eng.s.winner in (0, 1)
    assert eng.s.log[-1]["kind"] == "game_over" and eng.s.log[-1]["reason"] in ("lp", "deck_out")
    return eng


@pytest.mark.parametrize("seed", range(QUICK))
def test_random_games(decks, seed):
    play_checked(decks, seed)


@pytest.mark.fuzz
@pytest.mark.parametrize("seed", range(QUICK, FULL))
def test_random_games_full(decks, seed):
    play_checked(decks, seed)


def test_same_seeds_same_game(decks):
    """Same deck seed and same bot seeds: the logs are identical, byte for byte."""
    logs = [json.dumps(play_checked(decks, 123).s.log, sort_keys=True) for _ in range(2)]
    assert logs[0] == logs[1]


def test_lp_check_catches_an_unexplained_change(decks):
    eng = Engine(*decks, seed=0)
    before = [pl.lp for pl in eng.s.players]
    eng.s.players[0].lp -= 100                                # LP lost with nothing in the log
    with pytest.raises(AssertionError):
        check_lp(before, eng, len(eng.s.log))
