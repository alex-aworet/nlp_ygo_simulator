"""F10: the seeded game runner."""
import json
from collections import Counter
from pathlib import Path

import pytest

from src.engine.bots import RandomBot, ScriptedBot
from src.eval import games

pytestmark = pytest.mark.skipif(
    not all(Path(p).exists() for p in games.DECK_PATHS.values()),
    reason="playable decks not built (data/decks/*.json are not in git)")

RANDOM = games.make_player("random")
SCRIPTED = games.make_player("scripted")


@pytest.fixture(scope="module")
def decks():
    return games.load_decks()


def quiet(*_):
    pass


def strip_time(rows):
    return [{k: v for k, v in r.items() if not k.endswith("time_s")} for r in rows]


def test_schedule_balances_decks_and_first_player():
    combos = Counter((games.schedule(i)["agent_deck"], games.schedule(i)["agent_first"]) for i in range(32))
    assert combos == {("yugi", True): 8, ("yugi", False): 8, ("kaiba", True): 8, ("kaiba", False): 8}


def test_result_line_is_from_the_agent_point_of_view(decks):
    line = games.play_one(2, 42, SCRIPTED, RANDOM, decks, "scripted_vs_random")
    assert line["agent_deck"] == "kaiba" and line["opponent_deck"] == "yugi" and line["agent_first"]
    assert line["agent_won"] == (line["winner"] == "agent")
    assert line["seed"] == 44 and line["reason"] in ("lp", "deck_out")
    assert (line["agent_lp"] <= 0) or (line["opponent_lp"] <= 0) or line["reason"] == "deck_out"
    assert line["agent_decisions"] > 0 and line["agent_invalid"] == 0


def test_same_command_same_results(decks, tmp_path):
    a = games.run("c", SCRIPTED, RANDOM, 6, 42, tmp_path / "a.jsonl", decks, log=quiet)
    b = games.run("c", SCRIPTED, RANDOM, 6, 42, tmp_path / "b.jsonl", decks, log=quiet)
    assert strip_time(a) == strip_time(b)


def test_game_i_is_paired_across_conditions(decks, tmp_path):
    """Same seed, deck, first player and opponent in two conditions: with the same agent the
    games are identical, so any difference between conditions comes from the agent."""
    x = games.run("x", RANDOM, SCRIPTED, 6, 7, tmp_path / "x.jsonl", decks, log=quiet)
    y = games.run("y", RANDOM, SCRIPTED, 6, 7, tmp_path / "y.jsonl", decks, log=quiet)
    keys = ("game", "seed", "agent_deck", "agent_first", "winner", "turns", "agent_lp")
    assert [{k: r[k] for k in keys} for r in x] == [{k: r[k] for k in keys} for r in y]


def test_resume_plays_only_missing_games(decks, tmp_path):
    out = tmp_path / "r.jsonl"
    first = games.run("c", SCRIPTED, RANDOM, 3, 42, out, decks, log=quiet)
    more = games.run("c", SCRIPTED, RANDOM, 5, 42, out, decks, log=quiet)
    assert [r["game"] for r in more] == [0, 1, 2, 3, 4]
    assert strip_time(more[:3]) == strip_time(first)


def test_resume_refuses_another_condition(decks, tmp_path):
    out = tmp_path / "r.jsonl"
    games.run("c", SCRIPTED, RANDOM, 1, 42, out, decks, log=quiet)
    with pytest.raises(SystemExit):
        games.run("c", SCRIPTED, RANDOM, 2, 99, out, decks, log=quiet)


class Crashy:
    name = "crashy"

    def __init__(self, fail):
        self.fail = fail

    def choose(self, view, moves):
        if self.fail:
            raise RuntimeError("API down")
        return 0


def test_a_failing_game_is_recorded_and_retried(decks, tmp_path):
    out = tmp_path / "e.jsonl"
    rows = games.run("c", lambda s: Crashy(fail=s == games.bot_seed(43, "agent")), RANDOM, 3, 42, out,
                     decks, log=quiet)
    assert ["error" in r for r in rows] == [False, True, False]
    rows = games.run("c", lambda s: Crashy(fail=False), RANDOM, 3, 42, out, decks, log=quiet)
    assert [r["game"] for r in rows] == [0, 1, 2] and not any("error" in r for r in rows)


class Traced(ScriptedBot):
    """A bot that reports a trace and a config, like the LLM agent will."""
    config = {"model": "test", "tools": "on"}

    def choose(self, view, moves):
        self.trace = {"tool_calls": [{"tool": "check_card", "query": "trap"}]}
        return super().choose(view, moves)


def test_traces_and_config_are_stored(decks):
    line = games.play_one(0, 42, lambda s: Traced(), RANDOM, decks, "c")
    assert line["agent_config"] == {"model": "test", "tools": "on"}
    assert len(line["agent_traces"]) == line["agent_decisions"] + line["agent_invalid"]
    assert line["agent_traces"][0]["call"] == 1 and "tool_calls" in line["agent_traces"][0]
    json.dumps(line)                                         # still one JSON line


def test_scripted_bot_beats_random_bot(decks, tmp_path):
    rows = games.run("c", SCRIPTED, RANDOM, 12, 42, tmp_path / "w.jsonl", decks, log=quiet)
    assert sum(r["agent_won"] for r in rows) >= 11


def test_cli_names_the_condition_and_refuses_the_missing_agent(tmp_path):
    assert games.condition_name("llm", "off", "scripted") == "llm_tools-off_vs_scripted"
    assert games.condition_name("scripted", "on", "random") == "scripted_vs_random"
    with pytest.raises(SystemExit):
        games.main(["--agent", "llm", "--opponent", "random", "--out", str(tmp_path / "x.jsonl")])
