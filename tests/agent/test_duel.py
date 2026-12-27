"""The terminal duel: a spectator sees how an agent chose, a human only what the agent shows."""
from pathlib import Path

import pytest

from src.agent.duel import explain, play, seen_by
from src.agent.players import make_agent
from src.engine.bots import ScriptedBot
from src.engine.cards import load_deck
from src.engine.engine import Engine
from src.engine.moves import MT, describe
from src.eval import games

from .fake_llm import FakeLLM
from .test_players import picks_first_card_lookup

pytestmark = pytest.mark.skipif(
    not all(Path(p).exists() for p in games.DECK_PATHS.values()),
    reason="playable decks not built (data/decks/*.json are not in git)")


def kaiba_agent():
    return make_agent("llm:tools", llm=FakeLLM(policy=picks_first_card_lookup),
                      decks={"me": "kaiba", "opponent": "yugi"})


def test_watching_shows_the_lookups():
    lines = []
    replay = play(["scripted", "llm:tools"], {0: ScriptedBot(), 1: kaiba_agent()}, seed=3, first=1,
                  out=lines.append)
    assert replay["winner"] in ("Yugi", "Kaiba")
    shown = "\n".join(map(str, lines))
    assert 'check_card("' in shown and " in kaiba: " in shown and "sure" in shown


def test_playing_hides_what_the_agent_holds():
    """Against a human, no lookup and no probability is shown: they could name a hidden card."""
    agent, lines = kaiba_agent(), []
    replay = play(["human", "llm:tools"], {1: agent}, seed=3, first=1,
                  ask=lambda prompt: "q", out=lines.append)
    assert replay == {}                                                 # the human quit
    shown = "\n".join(map(str, lines))
    assert "Kaiba (agent with tools)" in shown and "lookup(s)" in shown
    assert "check_card" not in shown and "then [" not in shown
    looked = next(r for r in agent.records if any(c.get("tool") for c in r["tool_calls"]))
    seen = explain(looked, full=True)                                   # what a spectator sees
    assert any(t in seen for t in ('check_card("', 'check_rules("', "card text of"))
    assert explain({"mode": "pruned"}, full=True) is None              # no line without the model


def test_a_card_set_face_down_is_not_named_to_the_other_player():
    decks = [load_deck(Path(games.DECK_PATHS[k])) for k in ("yugi", "kaiba")]
    eng = Engine(*decks, seed=3, first=1)
    sets = [m for m in eng.legal_moves() if m.type in (MT.SET_MONSTER, MT.SET_ST)]
    assert sets
    for m in sets:
        name = eng.s.find(m.card).data.name
        assert name in describe(m, eng.s, viewer=0)             # the engine's text names it
        assert name not in seen_by(0, m, eng.s) and "face-down" in seen_by(0, m, eng.s)
        assert name in seen_by(1, m, eng.s)                     # its owner still reads the name
