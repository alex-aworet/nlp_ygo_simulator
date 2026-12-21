"""The agent loop with a fake LLM: contract, fast path, lookups, logging, full games."""
import hashlib
import json

import pytest

from src.engine.cards import CardData, Kind, load_deck
from src.engine.engine import Engine
from src.engine.player import play_game
from src.engine.state import Phase
from src.agent.agent import AgentConfig, LLMAgent, NO_LOOKUP, parse_index, softmax
from src.agent.bots import RandomBot
from src.agent.positions import Position
from src.agent.prompts import SYSTEM, _examples, build_prefix, system_prompt

from .fake_llm import FakeLLM

OX = CardData(1, "Battle Ox", Kind.MONSTER, level=4, atk=1700, defense=1000)
TH = CardData(2, "Trap Hole", Kind.TRAP, effect="Trap Hole")


def main_phase():
    b = Position(turn=5, phase=Phase.MAIN1)
    b.hand(OX); b.hand(TH)
    b.deck(OX, p=0, n=10); b.deck(OX, p=1, n=10)
    return b.engine()


def test_parse_and_softmax():
    assert parse_index("Move 12, because") == 12 and parse_index("I pass") == -1
    p = softmax([0.0, 0.0, 1.0])
    assert abs(sum(p) - 1) < 1e-9 and p[2] > p[0] == p[1]


def test_fast_path_does_not_call_the_model():
    llm = FakeLLM()
    agent = LLMAgent(llm)
    assert agent.choose({"turn": 1, "phase": "main2", "you_are": 0},
                        [{"index": 0, "type": "end_turn", "description": "End your turn"}]) == 0
    assert llm.sessions == [] and agent.records[0]["mode"] == "fast"


def test_scored_choice_is_the_argmax_and_logged(tmp_path):
    eng = main_phase()
    moves = eng.moves_for(0)
    llm = FakeLLM(policy=lambda texts, opts: [5.0 if o == "1" else 0.0 for o in opts])
    agent = LLMAgent(llm, AgentConfig(few_shot=False), log_path=tmp_path / "d.jsonl")
    assert agent.choose(eng.view(0), moves) == 1
    rec = json.loads((tmp_path / "d.jsonl").read_text().splitlines()[0])
    assert rec["answer"] == 1 and rec["move"] == moves[1]["description"]
    assert rec["probs"]["1"] > 0.9 and rec["tool_calls"] == []


def test_generated_answer_is_parsed():
    eng = main_phase()
    agent = LLMAgent(FakeLLM(reply="2"), AgentConfig(choice="generate"))
    assert agent.choose(eng.view(0), eng.moves_for(0)) == 2
    agent = LLMAgent(FakeLLM(reply="no idea"), AgentConfig(choice="generate"))
    assert agent.choose(eng.view(0), eng.moves_for(0)) == -1


def test_lookups_are_capped_and_logged():
    """A model that always asks for the first card lookup makes exactly max_tool_calls calls."""
    eng = main_phase()

    def policy(texts, opts):
        menu = "Before choosing" in texts[-1]
        return [1.0 if (menu and o == "1") or (not menu and o == "0") else 0.0 for o in opts]

    llm = FakeLLM(policy=policy)
    agent = LLMAgent(llm, AgentConfig(tools=True, max_tool_calls=2))
    agent.choose(eng.view(0), eng.moves_for(0))
    calls = agent.records[0]["tool_calls"]
    assert [c["tool"] for c in calls] == ["check_card", "check_card"]
    assert calls[0]["query"] != calls[1]["query"]          # a card is not looked up twice
    assert "R-EFF-09" in "".join(llm.sessions[0].texts)    # the Trap Hole rule reached the prompt


def test_no_lookup_option_stops_the_lookups():
    eng = main_phase()
    llm = FakeLLM(policy=lambda texts, opts: [1.0 if o == "0" else 0.0 for o in opts])
    agent = LLMAgent(llm, AgentConfig(tools=True))
    agent.choose(eng.view(0), eng.moves_for(0))
    assert agent.records[0]["tool_calls"] == [{"tool": None}]
    assert NO_LOOKUP in "".join(llm.sessions[0].texts)


def test_few_shot_examples_are_correct_and_varied():
    ex = _examples()
    assert [a for _, a, _ in ex] == ["1", "2", "0"]        # not always the same index
    prefix = build_prefix(few_shot=True)
    assert prefix.count("<|im_start|>user") == 3 and prefix.count("<|im_start|>assistant") == 3
    assert "<|im_start|>user" not in build_prefix(few_shot=False)


@pytest.mark.parametrize("seat", [0, 1])
def test_full_game_against_random_bot(seat, tmp_path):
    decks = [load_deck("data/decks/yugi_playable.json"), load_deck("data/decks/kaiba_playable.json")]
    agent = LLMAgent(FakeLLM(), AgentConfig(tools=True), log_path=tmp_path / "d.jsonl")
    players = [agent, RandomBot(seed=1)] if seat == 0 else [RandomBot(seed=1), agent]
    res = play_game(Engine(*decks, seed=3, first=0), players)
    assert res["winner"] in (0, 1)
    assert res["invalid"][seat] == 0 and res["defaults"][seat] == 0
    lines = (tmp_path / "d.jsonl").read_text().splitlines()
    assert len(lines) == res["decisions"][seat]


def test_contextual_calibration_removes_a_label_bias():
    """The model prefers label 0 with or without the board: calibration keeps only what the board adds."""
    eng = main_phase()
    moves = eng.moves_for(0)

    def policy(texts, opts):
        bias = [5.0 if o == "0" else 0.0 for o in opts]
        if texts[-1].startswith("<|im_start|>user\nN/A"):
            return bias
        return [b + (1.0 if o == "1" else 0.0) for b, o in zip(bias, opts)]

    raw = LLMAgent(FakeLLM(policy=policy), AgentConfig(few_shot=False))
    llm = FakeLLM(policy=policy)
    cal = LLMAgent(llm, AgentConfig(few_shot=False, calibrate=True))
    assert raw.choose(eng.view(0), moves) == 0
    assert cal.choose(eng.view(0), moves) == 1
    # the content-free message keeps the labels only: no card name, no ATK, no move text
    free = llm.sessions[1].texts[-1]
    assert "Battle Ox" not in free and "ATK" not in free and "0: N/A" in free
    # the prior depends on the labels only: computed once, then reused
    cal.choose(eng.view(0), moves)
    assert len(llm.sessions) == 3


def test_phase_moves_only_are_pruned():
    """With only "next phase" and "end turn" legal, the agent goes to the next phase, no model call."""
    llm = FakeLLM()
    agent = LLMAgent(llm)
    moves = [{"index": 0, "type": "next_phase", "description": "Go to Main Phase 2"},
             {"index": 1, "type": "end_turn", "description": "End your turn"}]
    view = main_phase().view(0)
    assert agent.choose(view, moves) == 0
    assert llm.sessions == [] and agent.records[0]["mode"] == "pruned"
    asked = LLMAgent(FakeLLM(), AgentConfig(prune=False))      # the flag turns it off
    assert asked.choose(view, moves) == 1 and asked.records[0]["mode"] == "llm"


def test_system_prompt_of_the_benchmark_is_unchanged():
    """Every benchmark number used this exact system prompt (docs/agent.md §6): it must not drift."""
    assert hashlib.sha256(SYSTEM.encode()).hexdigest().startswith("1dea953217e0b570")
    assert system_prompt(True) == SYSTEM


def test_not_told_the_rules_removes_the_rules_only():
    told, not_told = build_prefix(True, rules=True), build_prefix(True, rules=False)
    assert "Key rules" in told and "Key rules" not in not_told and "tribute" not in not_told
    assert not_told.count("<|im_start|>assistant") == 3          # the examples stay
    assert "Answer with the number of exactly one legal move" in not_told
    assert LLMAgent(FakeLLM(), AgentConfig(rules=False)).prefix == not_told
