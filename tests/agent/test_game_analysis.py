"""Replays of recorded games, the breakdown of where LP are lost, and the phase mixes of the bot."""
from pathlib import Path

import pytest

from src.agent.game_analysis import (FirstMove, PhaseMix, ReplayError, breakdown, damage_by_source,
                                     replay_game)
from src.agent.players import factory
from src.eval import games

from .fake_llm import FakeLLM

decks_built = pytest.mark.skipif(
    not all(Path(p).exists() for p in games.DECK_PATHS.values()),
    reason="playable decks not built (data/decks/*.json are not in git)")


@decks_built
@pytest.mark.parametrize("spec, opponent, game", [("llm:outcomes,verdict,mask", "scripted", 0),
                                                  ("llm", "random", 3)])
def test_a_recorded_game_is_played_again_exactly(spec, opponent, game):
    line = games.play_one(game, 42, factory(spec, llm=FakeLLM()), factory(opponent),
                          games.load_decks(), "test")
    assert line["agent_traces"]                       # the fake model made some decisions
    r = replay_game(line)
    assert r["same"]
    agent = [e for e in r["decisions"] if e["who"] == "agent"]
    assert len(agent) == line["agent_decisions"]
    assert sum(e["mode"] == "llm" for e in agent) == len(line["agent_traces"])
    assert r["events"][-1]["kind"] == "game_over"
    b = breakdown([r])
    assert b["replays_identical"] == 1 and b["games"] == 1
    if spec.endswith("mask"):
        assert b["losing_attacks_chosen"] == 0       # the mask never offers them

    # an answer that the model did not give leads the replay off the recorded game
    changed = dict(line, agent_lp=line["agent_lp"] + 1)
    assert not replay_game(changed)["same"]
    first = line["agent_traces"][0]
    moved = dict(line, agent_traces=[dict(first, call=first["call"] + 1000)] + line["agent_traces"][1:])
    with pytest.raises(ReplayError):
        replay_game(moved)


def test_damage_by_source():
    ev = lambda kind, **k: {"kind": kind, **k}
    events = [
        ev("phase", phase="battle"),
        ev("direct_attack", player=1), ev("damage", target=0, amount=1500, battle=True),
        ev("attack", player=1), ev("damage", target=0, amount=200, battle=True),
        ev("phase", phase="main2"),
        ev("damage", target=0, amount=500, battle=False),            # an effect (Just Desserts)
        ev("phase", phase="battle"),
        ev("attack", player=0), ev("damage", target=0, amount=300, battle=True),
        ev("attack", player=0), ev("damage", target=1, amount=900, battle=True),
    ]
    assert damage_by_source(events, 0) == {"direct": 1500, "attacked": 200, "effect": 500,
                                           "own attack": 300}
    assert damage_by_source(events, 1) == {"attacked": 900}


def test_phase_mix_sends_each_decision_to_its_phase():
    class Fixed:
        def __init__(self, i):
            self.i = i

        def choose(self, view, moves):
            return self.i

    mix = PhaseMix(Fixed(1), Fixed(2), "test")
    mix.window = Fixed(3)
    moves = [{"index": i, "type": "pass"} for i in range(4)]
    assert mix.choose({"phase": "main1", "window": None}, moves) == 1
    assert mix.choose({"phase": "main2", "window": None}, moves) == 1
    assert mix.choose({"phase": "battle", "window": None}, moves) == 2
    assert mix.choose({"phase": "battle", "window": {"event": "attack"}}, moves) == 3
    assert FirstMove().choose({}, moves) == 0
