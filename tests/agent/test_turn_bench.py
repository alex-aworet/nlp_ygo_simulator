"""Whole turns valued by simulated games (src/agent/turn_bench.py)."""
import json

import pytest

from src.agent import turn_bench as tb
from src.agent.benchmark import FixedPolicy
from src.agent.players import make_agent
from src.agent.positions import build
from src.engine.bots import ScriptedBot
from src.engine.state import Phase

from .fake_llm import FakeLLM

needs_bench = pytest.mark.skipif(not tb.BENCH.exists(), reason="the turns are not built")


def turn(**me):
    """A Main Phase 1 of the player, against a Ryu-Kishin (ATK 1000) and a Set Trap Hole."""
    return build({"id": "t", "seat": 0, "turn": 3, "phase": "main1", "me": me,
                  "opp": {"monsters": [["Ryu-Kishin", "atk"]], "st": ["Trap Hole"], "hand": ["Uraby"]}})


class Counting(ScriptedBot):
    """The scripted bot, which writes down whose decisions it is asked for."""
    def __init__(self):
        self.seats = []

    def choose(self, view, moves):
        self.seats.append(view["you_are"])
        return super().choose(view, moves)


def test_the_player_decides_until_the_end_of_its_turn_and_the_bot_answers_for_the_opponent():
    eng, player = turn(hand=["Celtic Guardian"], monsters=[["Dark Magician", "atk"]]), Counting()
    played = tb.play_turn(player, eng, 0)
    assert eng.s.turn == 4 and eng.s.active == 1 and set(player.seats) == {0}
    assert [m["type"] for m in played] == ["normal_summon", "next_phase", "attack", "next_phase", "end_turn"]
    assert "Celtic Guardian" in [c.data.name for c in eng.s.players[0].graveyard]       # the bot's Trap Hole
    assert "Ryu-Kishin" in [c.data.name for c in eng.s.players[1].graveyard]
    assert not tb.left_in_hand(played)


def test_a_monster_left_in_the_hand_is_seen():
    stop = tb.play_turn(FixedPolicy("pass"), turn(hand=["Celtic Guardian"]), 0)
    assert [m["phase"] for m in stop] == ["main1", "battle", "main2"] and tb.left_in_hand(stop)
    assert not tb.left_in_hand(tb.play_turn(FixedPolicy("pass"), turn(hand=["Dark Magician"]), 0))  # no Tribute

    class Ends:                                          # it ends the turn at once, from Main Phase 1
        choose = staticmethod(lambda view, moves: len(moves) - 1)
    ended = tb.play_turn(Ends(), turn(hand=["Celtic Guardian"]), 0)
    assert len(ended) == 1 and tb.left_in_hand(ended)


def test_a_turn_that_ends_the_game():
    eng = turn(hand=["Celtic Guardian"], monsters=[["Dark Magician", "atk"]])
    eng.s.players[1].lp = 100
    tb.play_turn(ScriptedBot(), eng, 0)
    assert eng.s.winner == 0 and tb.value(eng, 0, draws=5) == 1.0 and tb.value(eng, 1, draws=5) == 0.0


def test_a_small_build_and_a_run(tmp_path):
    ps = [p for p in map(tb.position, ((s, seed, tb.turn_starts(seed)[2], 4) for s, seed in
                                       (("dev", 4800), ("dev", 4801), ("dev", 4802), ("dev", 4803)))) if p]
    assert ps and json.loads(json.dumps(ps)) == ps
    for p in ps:
        eng, seat = tb.rebuild(p)
        assert eng.s.phase == Phase.MAIN1 and eng.s.active == seat and eng.s.turn == p["turn"]
    out = tmp_path / "r.jsonl"
    bot = tb.run(ScriptedBot(), ps, log=lambda *a: None)
    assert [r["value"] for r in bot] == [p["bot"] for p in ps]             # the same turn, the same draws
    agent = make_agent("llm:outcomes,facts,letters", llm=FakeLLM())
    first = tb.run(agent, ps[:1], out, log=lambda *a: None)
    rows = tb.run(agent, ps, out, log=lambda *a: None)                      # goes on where it stopped
    assert rows[:1] == first and [r["id"] for r in tb.read(out)] == [p["id"] for p in ps]
    assert all(r["asked"] <= r["decisions"] == len(r["moves"]) for r in rows)
    res = tb.compare(bot, rows)
    assert res["n"] == len(ps) and res["more"] + res["less"] <= len(ps)
    assert "the scripted bot's turn" in tb.table({"fake": rows})
    with pytest.raises(ValueError):
        tb.compare(bot, rows[:-1] + [{**rows[-1], "id": "x"}])


@needs_bench
def test_the_turns_of_the_benchmark():
    data = json.loads(tb.BENCH.read_text(encoding="utf-8"))
    for split, seeds in tb.SPLIT_SEEDS.items():
        ps = tb.load(split)
        assert len(ps) == tb.PER_SPLIT[split] == len({p["seed"] for p in ps})             # one per game
        assert all(p["seed"] in seeds and p["draws"] == tb.DRAWS for p in ps)
        for p in ps[::6]:
            eng, _seat = tb.rebuild(p)                                       # the games still give them
            assert eng.s.phase == Phase.MAIN1 and eng.s.window is None
            assert p["k"] in tb.turn_starts(p["seed"])
    assert set(data["meta"]["decided"]) == set(tb.SPLIT_SEEDS)
