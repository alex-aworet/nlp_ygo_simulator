"""Matches: the four agents in the team's game runner (src/eval/games.py), agent against agent."""
import json
from pathlib import Path

import pytest

from src.agent.matches import condition_name
from src.agent.players import MatchAgent, condition_part, factory, label, parse, trace_of
from src.engine.bots import ScriptedBot
from src.eval import games, winrate

from .fake_llm import FakeLLM

pytestmark = pytest.mark.skipif(
    not all(Path(p).exists() for p in games.DECK_PATHS.values()),
    reason="playable decks not built (data/decks/*.json are not in git)")


def picks_first_card_lookup(texts, opts):
    """In a lookup menu, ask for option 1 (the first card left, else check_rules); else play label 0."""
    menu = "Before choosing" in texts[-1]
    return [1.0 if o == ("1" if menu else opts[0]) else 0.0 for o in opts]


def test_player_specs():
    assert parse("llm") == parse("llm:") and not parse("llm").tools and parse("llm").rules
    s = parse("llm:tools, no-rules")
    assert s.kind == "llm" and s.tools and not s.rules
    for bad in ("gpt", "scripted:tools", "llm:fast"):
        with pytest.raises(ValueError):
            parse(bad)
    assert label("llm:no-rules") == "agent without tools, not told the rules"
    v2 = parse("llm:tools,outcomes")
    assert v2.outcomes and v2.tools and v2.rules and not parse("llm").outcomes
    assert label("llm:outcomes") == "agent v2 without tools"
    m = parse("llm:outcomes,verdict,mask")
    assert m.outcomes and m.verdict and m.mask and not parse("llm:outcomes").mask
    assert label("llm:outcomes,mask") == "agent v2 without tools, no losing attacks"
    for alone in ("llm:verdict", "llm:odds", "llm:facts,mask"):
        with pytest.raises(ValueError):
            parse(alone)                        # they are about the results: they need them
    for two in ("llm:orders,tools", "llm:judge,tools", "llm:judge,orders"):
        with pytest.raises(ValueError):
            parse(two)
    v3 = parse("llm:outcomes,verdict,mask,odds,facts,letters")
    assert v3.odds and v3.facts and v3.letters and v3.mask and not m.odds
    assert label("llm:outcomes,odds") == "agent v3 without tools"


def test_condition_names_match_the_runner_and_keep_models_apart():
    # the names that src.eval.winrate pairs on its own (tools on against tools off)
    assert condition_name("llm:tools", "scripted") == "llm_tools-on_vs_scripted"
    assert condition_name("llm", "scripted") == "llm_tools-off_vs_scripted"
    assert winrate.default_pairs(["llm_tools-on_vs_scripted", "llm_tools-off_vs_scripted"]) == [
        ("llm_tools-on_vs_scripted", "llm_tools-off_vs_scripted")]
    assert condition_part("llm:no-rules") == "llm_tools-off_rules-off"
    assert condition_name("llm:tools", "llm:tools,no-rules") == "llm_tools-on_vs_llm_tools-on_rules-off"
    assert condition_part("llm", "Qwen/Qwen2.5-0.5B-Instruct") == "llm-0.5b_tools-off"
    # agent v2 gets files of its own, which winrate.default_pairs never mixes with v1
    assert condition_name("llm:outcomes", "random") == "llm_tools-off_outcomes-on_vs_random"
    assert condition_part("llm:tools,no-rules,outcomes") == "llm_tools-on_rules-off_outcomes-on"
    assert winrate.default_pairs(["llm_tools-off_outcomes-on_vs_random", "llm_tools-off_vs_random"]) == []
    assert condition_part("llm:outcomes,verdict,mask") == "llm_tools-off_outcomes-on_verdict-on_mask-on"
    assert condition_part("llm:letters,outcomes,facts,odds") == (
        "llm_tools-off_outcomes-on_odds-on_facts-on_letters-on")
    assert condition_part("llm:orders") == "llm_tools-off_orders-on"
    assert condition_part("llm:useful,stay,judge,letters,examples") == (
        "llm_tools-off_examples-on_letters-on_judge-on_stay-on_useful-on")


@pytest.mark.parametrize("game", [0, 2])     # the runner gives the agent Yugi in game 0, Kaiba in game 2
def test_the_agent_reads_its_deck_in_the_runner(game):
    line = games.play_one(game, 42, factory("llm:tools", llm=FakeLLM(policy=picks_first_card_lookup)),
                          factory("random"), games.load_decks(), "test")
    cfg = line["agent_config"]
    assert cfg["decks"] == {"me": line["agent_deck"], "opponent": line["opponent_deck"]}
    assert cfg["spec"] == "llm:tools" and cfg["tools"] and cfg["rules"]
    cards = [c for t in line["agent_traces"] for c in t["tool_calls"] if c["tool"] == "check_card"]
    assert cards and {c["pool"] for c in cards} <= {line["agent_deck"], line["opponent_deck"]}
    assert any(c["pool"] == line["agent_deck"] for c in cards)


def test_trace_is_what_the_runner_reads():
    rec = {"mode": "llm", "answer": 2, "type": "attack", "probs": {2: 0.7, 0: 0.2},
           "prompt_tokens": 310, "latency_s": 4.2,
           "tool_calls": [{"tool": None}, {"tool": "check_rules", "question": "q", "results": [],
                                           "generated_tokens": 9}]}
    t = trace_of(rec)
    assert t["p"] == 0.7 and t["input_tokens"] == 310 and t["output_tokens"] == 9
    assert [c["tool"] for c in t["tool_calls"]] == ["check_rules"]     # "no lookup" is not a call


def test_agent_against_agent_through_the_team_runner(tmp_path):
    """Two agents through src.eval.games.run: lines, config, traces, and the win-rate summary."""
    llm = FakeLLM()                                                    # one model for both agents
    out = tmp_path / "llm_tools-on_vs_llm_tools-off.jsonl"
    rows = games.run("llm_tools-on_vs_llm_tools-off", factory("llm:tools", llm=llm),
                     factory("llm", llm=llm), 2, 42, out, log=lambda *_: None)
    assert len(rows) == 2 and all("error" not in r for r in rows)
    for r in rows:
        json.dumps(r)                                                  # plain JSON
        assert r["agent"] == "llm:tools" and r["opponent"] == "llm"
        assert r["agent_invalid"] == 0 and r["opponent_invalid"] == 0
        assert len(r["agent_traces"]) <= r["agent_decisions"]          # model decisions only
    row = winrate.summarize("llm_tools-on_vs_llm_tools-off", rows)
    assert row["n"] == 2 and row["tool_calls_per_decision"] > 0


def test_a_new_player_each_game_but_one_model():
    llm = FakeLLM()
    make = factory("llm", llm=llm)
    a, b = make(84), make(86)
    assert isinstance(a, MatchAgent) and a is not b and a.agent.llm is b.agent.llm is llm
    assert isinstance(factory("scripted")(0), ScriptedBot)
    with pytest.raises(ValueError):
        factory("human")
