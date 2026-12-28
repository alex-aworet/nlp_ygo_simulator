"""The agent loop with a fake LLM: contract, fast path, lookups, logging, full games."""
import hashlib
import json
import re

import pytest

from src.engine.cards import CardData, Kind, load_deck
from src.engine.engine import Engine
from src.engine.player import play_game
from src.engine.state import Phase
from src.agent import lookup, tools
from src.agent.agent import (MY_CARD_OPTION, NO_LOOKUP, OPP_CARD_OPTION, RULES_OPTION, AgentConfig,
                             LLMAgent, parse_index, softmax)
from src.agent.bots import RandomBot
from src.agent.positions import Position
from src.agent.prompts import (ASK_OPP_CARD_QUERY, GAME_EXAMPLES, SYSTEM, _examples, build_prefix,
                               system_prompt)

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


class SpyTools(tools.LexicalBackend):
    """The lexical tools, recording what the agent sends."""
    def __init__(self):
        self.calls = []

    def check_card(self, query, pool="all", kind=None, k=3):
        self.calls.append(("check_card", query, pool, kind, k))
        return super().check_card(query, pool=pool, kind=kind, k=k)

    def check_rules(self, question, k=2):
        self.calls.append(("check_rules", question, k))
        return super().check_rules(question, k=k)


def picks(option_text):
    """A model that picks the menu option starting with this text, then plays label 0."""
    def policy(texts, opts):
        menu = texts[-1]
        if "Before choosing" in menu:
            m = re.search(rf"(\d+): {re.escape(option_text)}", menu)
            if m:
                return [1.0 if o == m.group(1) else 0.0 for o in opts]
            return [1.0 if o == "0" else 0.0 for o in opts]
        return [1.0 if o == opts[0] else 0.0 for o in opts]
    return policy


def facing_a_set_card():
    """Kaiba (Battle Ox in hand) faces a Yugi monster and a face-down Spell/Trap."""
    elf = CardData(3, "Celtic Guardian", Kind.MONSTER, level=4, atk=1400, defense=1200)
    b = Position(turn=5, phase=Phase.MAIN1)
    b.hand(OX); b.hand(TH)
    b.monster(elf, p=1); b.spell_trap(TH, p=1)
    b.deck(OX, p=0, n=10); b.deck(OX, p=1, n=10)
    return b.engine()


def menu_of(eng, decks=None, **config):
    llm = FakeLLM(policy=lambda texts, opts: [1.0 if o == "0" else 0.0 for o in opts])
    LLMAgent(llm, AgentConfig(tools=True, **config), decks=decks).choose(eng.view(0), eng.moves_for(0))
    return next(t for t in llm.sessions[0].texts if "Before choosing" in t)


def test_the_menu_offers_a_search_only_where_something_is_missing():
    empty = menu_of(main_phase())               # the opponent has no card on the field
    assert OPP_CARD_OPTION not in empty and MY_CARD_OPTION not in empty
    assert RULES_OPTION in empty and NO_LOOKUP in empty
    full = menu_of(facing_a_set_card())
    assert OPP_CARD_OPTION in full and MY_CARD_OPTION in full
    assert "Read the text" not in full                      # only the two retrieval tools by default
    # as an option, a card text is a dictionary lookup, offered for cards with an effect only
    full = menu_of(facing_a_set_card(), max_card_options=5)
    assert 'Read the text of "Trap Hole"' in full and 'Read the text of "Battle Ox"' not in full
    assert 'check_card("' not in full                       # no search by name any more


def test_the_model_writes_the_query_and_the_deck_is_searched():
    """The query is what the model writes; the face-down Spell/Trap is looked for among the spells
    and traps of the opponent's deck, and the results reach the prompt in full."""
    spy = SpyTools()
    tools.set_backend(spy)
    llm = FakeLLM(policy=picks(OPP_CARD_OPTION), reply="a trap that destroys an attacking monster")
    agent = LLMAgent(llm, AgentConfig(tools=True, max_tool_calls=1), decks={"me": "kaiba", "opponent": "yugi"})
    eng = facing_a_set_card()
    agent.choose(eng.view(0), eng.moves_for(0))
    assert spy.calls == [("check_card", "a trap that destroys an attacking monster", "yugi",
                          ["spell", "trap"], 3)]
    call = agent.records[0]["tool_calls"][0]
    assert call["option"] == "opp_card" and call["query"] == llm.reply and call["pool"] == "yugi"
    assert call["results"] and len(call["scores"]) == len(call["results"]) and not call["empty_query"]
    prompt = "".join(llm.sessions[0].texts)
    assert ASK_OPP_CARD_QUERY in prompt and " ..." not in prompt    # nothing is cut
    res = tools.LexicalBackend().check_card(llm.reply, pool="yugi", kind=["spell", "trap"])
    for c in res["results"]:
        if c["engine"] == "scripted":
            sec = next(s for s in lookup.rule_sections() if s["id"] == c["rules_id"])
            assert sec["text"] in prompt


def test_my_deck_search_and_rules_use_the_right_tool():
    spy = SpyTools()
    tools.set_backend(spy)
    eng = facing_a_set_card()
    LLMAgent(FakeLLM(policy=picks(MY_CARD_OPTION), reply="a spell that destroys a monster"),
             AgentConfig(tools=True, max_tool_calls=1),
             decks={"me": "kaiba", "opponent": "yugi"}).choose(eng.view(0), eng.moves_for(0))
    LLMAgent(FakeLLM(policy=picks(RULES_OPTION), reply="can a set trap be activated this turn?"),
             AgentConfig(tools=True, max_tool_calls=1)).choose(eng.view(0), eng.moves_for(0))
    assert spy.calls == [("check_card", "a spell that destroys a monster", "kaiba", None, 3),
                         ("check_rules", "can a set trap be activated this turn?", 2)]


def test_lookups_are_capped_and_each_search_is_offered_once():
    """A model that always picks option 1 makes max_tool_calls different lookups."""
    eng = facing_a_set_card()
    llm = FakeLLM(policy=lambda texts, opts: [1.0 if o == ("1" if "Before choosing" in texts[-1]
                                                          else "0") else 0.0 for o in opts])
    agent = LLMAgent(llm, AgentConfig(tools=True, max_tool_calls=3))
    agent.choose(eng.view(0), eng.moves_for(0))
    calls = agent.records[0]["tool_calls"]
    assert [c["option"] for c in calls] == ["opp_card", "my_card", "rules"]


def test_no_lookup_option_stops_the_lookups():
    eng = main_phase()
    llm = FakeLLM(policy=lambda texts, opts: [1.0 if o == "0" else 0.0 for o in opts])
    agent = LLMAgent(llm, AgentConfig(tools=True))
    agent.choose(eng.view(0), eng.moves_for(0))
    assert agent.records[0]["tool_calls"] == [{"tool": None}]
    assert NO_LOOKUP in "".join(llm.sessions[0].texts)


def test_a_card_text_is_a_dictionary_lookup():
    eng = main_phase()
    llm = FakeLLM(policy=picks('Read the text of "Trap Hole"'))
    agent = LLMAgent(llm, AgentConfig(tools=True, max_tool_calls=1, max_card_options=5))
    agent.choose(eng.view(0), eng.moves_for(0))
    call = agent.records[0]["tool_calls"][0]
    assert call["tool"] == "card_text" and call["query"] == "Trap Hole" and call["results"] == ["Trap Hole"]
    assert "R-EFF-09" in "".join(llm.sessions[0].texts)    # the Trap Hole rule reached the prompt


def test_few_shot_examples_are_correct_and_varied():
    ex = _examples()
    assert [a for _, a in ex] == ["1", "2", "0"]           # not always the same index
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


def test_the_prompts_of_v1_are_unchanged_by_v2():
    """Agent v2 is an option: the prompts of every v1 result (benchmark, games) stay byte for byte."""
    sha = lambda text: hashlib.sha256(text.encode()).hexdigest()[:16]
    assert sha(build_prefix(True, rules=True)) == "f425062e6066e735"
    assert sha(build_prefix(True, rules=False)) == "54e77b25363a6c57"
    assert system_prompt(True, outcomes=False) == SYSTEM
    assert sha(build_prefix(True, rules=True, outcomes=True)) == "1d1251c491ccb8a4"   # v2, 9.4


def test_the_mask_hides_the_attacks_that_can_only_lose():
    """Celtic Guardian (1400) and Dark Magician (2500) against Rude Kaiser (1800 ATK): the model is
    offered Dark Magician's attack and the phase moves, numbered from 0, and its answer is turned
    back into the engine's index."""
    from src.agent.positions import build

    eng = build({"id": "t", "seat": 0, "turn": 3, "phase": "battle",
                 "me": {"monsters": [["Celtic Guardian", "atk"], ["Dark Magician", "atk"]]},
                 "opp": {"monsters": [["Rude Kaiser", "atk"]]}})
    view, moves = eng.view(0), eng.moves_for(0)
    assert [m["type"] for m in moves] == ["attack", "attack", "next_phase", "end_turn"]
    llm = FakeLLM(policy=lambda texts, opts: [5.0 if o == "0" else 0.0 for o in opts])
    agent = LLMAgent(llm, AgentConfig(outcomes=True, mask=True))
    assert agent.choose(view, moves) == 1                           # Dark Magician's attack
    rec = agent.records[-1]
    assert llm.score_calls == [["0", "1", "2"]] and rec["masked"] == [0]
    assert "Celtic Guardian is destroyed" not in llm.sessions[-1].texts[-1]
    assert rec["all_probs"][0] == 0.0 and set(rec["probs"]) <= {1, 2, 3}
    assert rec["move"] == moves[1]["description"]


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_full_games_of_agent_v2_with_every_option(seed):
    """Whole games with the results, the verdict and the mask: every answer is legal, and a masked
    move is never played."""
    decks = [load_deck("data/decks/yugi_playable.json"), load_deck("data/decks/kaiba_playable.json")]
    llm = FakeLLM(policy=lambda texts, opts: [float(len(opts) - i) for i in range(len(opts))])
    agent = LLMAgent(llm, AgentConfig(outcomes=True, verdict=True, mask=True))
    res = play_game(Engine(*decks, seed=seed, first=seed % 2), [agent, RandomBot(seed=seed)])
    assert res["winner"] in (0, 1) and res["invalid"][0] == 0 and res["defaults"][0] == 0
    masked = [r for r in agent.records if r.get("masked")]
    assert all(r["answer"] not in r["masked"] for r in masked)


def test_when_every_attack_can_only_lose_the_model_is_not_asked():
    from src.agent.positions import build

    eng = build({"id": "t", "seat": 0, "turn": 3, "phase": "battle",
                 "me": {"monsters": [["Celtic Guardian", "atk"]]},
                 "opp": {"monsters": [["Rude Kaiser", "atk"]]}})
    view, moves = eng.view(0), eng.moves_for(0)
    llm = FakeLLM()
    agent = LLMAgent(llm, AgentConfig(outcomes=True, mask=True))
    assert moves[agent.choose(view, moves)]["type"] == "next_phase"
    assert agent.records[-1]["mode"] == "pruned" and not llm.score_calls
    assert moves[LLMAgent(FakeLLM(), AgentConfig(outcomes=True)).choose(view, moves)]["type"] \
        == "end_turn"                                               # unmasked: the model is asked


def test_v2_writes_the_attack_results_in_the_examples_and_the_decisions():
    from src.agent.prompts import RESULTS_LINE
    from src.agent.positions import build

    v1, v2 = build_prefix(True), build_prefix(True, outcomes=True)
    assert RESULTS_LINE not in v1 and "Result:" not in v1
    assert RESULTS_LINE in v2 and v2.count("Result:") >= 2         # examples E1 and E2 attack
    eng = build({"id": "t", "seat": 0, "turn": 3, "phase": "battle",
                 "me": {"monsters": [["Celtic Guardian", "atk"]]},
                 "opp": {"monsters": [["Rude Kaiser", "atk"]]}})
    view, moves = eng.view(0), eng.moves_for(0)
    seen = {}
    for outcomes in (False, True):
        llm = FakeLLM()
        agent = LLMAgent(llm, AgentConfig(outcomes=outcomes))
        agent.choose(view, moves)
        seen[outcomes] = llm.sessions[-1].texts[0]
    assert "Result:" not in seen[False]
    assert "Result: your Celtic Guardian is destroyed and you lose 400 LP." in seen[True]
    assert seen[True].count("Result:") == 1                         # attacks only, not phase moves
    assert LLMAgent(FakeLLM(), AgentConfig(outcomes=True)).describe()["outcomes"] is True


# --------------------------------------------------------------------------- agent v3
V3 = dict(outcomes=True, verdict=True, mask=True, odds=True, facts=True, letters=True, stay=True)


def test_v3_letters_change_the_labels_and_the_question_only():
    from src.agent.prompts import ask_move, tool_menu_text

    eng = main_phase()
    view, moves = eng.view(0), eng.moves_for(0)
    llm = FakeLLM(policy=lambda texts, opts: [1.0 if o == "B" else 0.0 for o in opts])
    agent = LLMAgent(llm, AgentConfig(letters=True))
    assert agent.choose(view, moves) == 1                            # B is the second move
    assert llm.score_calls == [[chr(65 + i) for i in range(len(moves))]]
    asked = llm.sessions[-1].texts[-1]
    assert "Legal moves:\nA: " in asked and "Answer with its letter only." in asked
    v1, v3 = build_prefix(True), build_prefix(True, letters=True)
    assert "with the letter of exactly one legal move" in v3 and "number" not in v3.split("Key rules")[0]
    assert ask_move() == "Which move do you play? Answer with its number only."
    assert tool_menu_text(["x", "y"], letters=True).endswith("the letter of one option only.\nA: x\nB: y")
    assert [a for _, a in _examples(letters=True)] == ["B", "C", "A"]          # the same three answers
    assert len(v1.splitlines()) == len(v3.splitlines())


def test_v3_letters_in_a_generated_answer_and_in_the_lookup_menu():
    view, moves = main_phase().view(0), main_phase().moves_for(0)
    agent = LLMAgent(FakeLLM(reply=" B."), AgentConfig(letters=True, choice="generate"))
    assert agent.choose(view, moves) == 1
    assert LLMAgent(FakeLLM(reply="?"), AgentConfig(letters=True, choice="generate")).choose(view, moves) == -1
    # the menu of the tools has letters too, and the model's choices are written back as letters
    first = lambda texts, opts: [1.0 if o == ("B" if "Before choosing" in texts[-1] else "A") else 0.0 for o in opts]
    eng = facing_a_set_card()
    llm = FakeLLM(policy=first, reply="a trap that stops an attack")
    agent = LLMAgent(llm, AgentConfig(letters=True, tools=True))
    assert agent.choose(eng.view(0), eng.moves_for(0)) == 0
    assert [c["option"] for c in agent.records[0]["tool_calls"]] == ["opp_card", "my_card"]
    texts = llm.sessions[0].texts
    assert f"A: {NO_LOOKUP}\nB: {OPP_CARD_OPTION}" in texts[0] and f"B: {MY_CARD_OPTION}" in "".join(texts)
    assert sum(t.startswith("B<|im_end|>") for t in texts) == 2 and not any(t[:1].isdigit() for t in texts)

    def reads_trap_hole(texts, opts):                                # a card text, then "no lookup"
        m = re.search(r'([A-Z]): Read the text of "Trap Hole"', texts[-1])
        return [1.0 if o == (m.group(1) if m else "A") else 0.0 for o in opts]

    llm = FakeLLM(policy=reads_trap_hole)
    agent = LLMAgent(llm, AgentConfig(letters=True, tools=True, max_card_options=5))
    agent.choose(eng.view(0), eng.moves_for(0))
    assert [c["tool"] for c in agent.records[0]["tool_calls"]] == ["card_text", None]
    assert [t[:1] for t in llm.sessions[0].texts if t[1:].startswith("<|im_end|>")] == ["E", "A"]


def test_v3_says_what_every_move_does_and_what_may_be_hidden():
    from src.agent.positions import build
    from src.agent.prompts import FACTS_LINE, ODDS_LINE, RESULTS_LINE

    v2, v3 = build_prefix(True, outcomes=True), build_prefix(True, outcomes=True, odds=True, facts=True)
    assert FACTS_LINE in v3 and ODDS_LINE in v3 and RESULTS_LINE not in v3
    assert FACTS_LINE not in v2 and ODDS_LINE not in v2
    eng = build({"id": "t", "seat": 0, "turn": 3, "phase": "battle",
                 "me": {"hand": ["Feral Imp"], "monsters": [["Celtic Guardian", "atk"]]},
                 "opp": {"monsters": [["Rude Kaiser", "set"]]}})
    view, moves = eng.view(0), eng.moves_for(0)
    for odds, words in ((False, "Result: unknown"), (True, "monsters that may be hidden there are destroyed")):
        llm = FakeLLM()
        agent = LLMAgent(llm, AgentConfig(outcomes=True, odds=odds))
        agent.choose(view, moves)                                    # its hand says it plays Yugi's deck
        assert words in llm.sessions[-1].texts[-1] and agent.faced(view) == ("kaiba" if odds else None)
    eng = main_phase()
    llm = FakeLLM()
    LLMAgent(llm, AgentConfig(outcomes=True, facts=True)).choose(eng.view(0), eng.moves_for(0))
    assert llm.sessions[-1].texts[-1].count(". Result: ") == len(eng.moves_for(0))


@pytest.mark.parametrize("seed", [6, 7])
def test_full_games_of_agent_v3(seed):
    decks = [load_deck("data/decks/yugi_playable.json"), load_deck("data/decks/kaiba_playable.json")]
    llm = FakeLLM(policy=lambda texts, opts: [float(len(opts) - i) for i in range(len(opts))])
    agent = LLMAgent(llm, AgentConfig(**V3))
    seat = seed % 2
    players = [agent, RandomBot(seed=seed)] if seat == 0 else [RandomBot(seed=seed), agent]
    res = play_game(Engine(*decks, seed=seed, first=0), players)
    assert res["winner"] in (0, 1) and res["invalid"][seat] == 0 and res["defaults"][seat] == 0
    assert all(len(o) == 1 for call in llm.score_calls for o in call)          # one letter per option


def test_v3_reads_the_list_in_two_orders():
    """A model that always answers the first label takes the first move, then the last one before the
    phase moves; what it says of a move in both orders decides."""
    eng = main_phase()
    view, moves = eng.view(0), eng.moves_for(0)
    acts = [m["index"] for m in moves if m["type"] not in ("next_phase", "end_turn")]
    first = FakeLLM(policy=lambda texts, opts: [3.0 if o == "0" else 0.0 for o in opts])
    agent = LLMAgent(first, AgentConfig(orders=True))
    agent.choose(view, moves)
    rec = agent.records[-1]
    assert rec["answers"] == [acts[0], acts[-1]] and len(acts) > 2
    assert rec["all_probs"][acts[0]] == rec["all_probs"][acts[-1]] > max(rec["all_probs"][i] for i in acts[1:-1])
    assert abs(sum(rec["all_probs"]) - 1) < 0.01
    (board, a, b), = [s.texts for s in first.sessions]               # the board is read once
    assert board.endswith("Legal moves:\n") and "Battle Ox" in board
    a, b = a.splitlines(), b.splitlines()
    strip = lambda lines: [x.split(": ", 1)[1] for x in lines if x[:1].isdigit()]
    assert strip(b)[:len(acts)] == strip(a)[:len(acts)][::-1] and strip(b)[-2:] == strip(a)[-2:]

    def likes(texts, opts):                                          # one move, wherever it stands
        line = next(x for x in texts[-1].splitlines() if moves[1]["description"] in x)
        return [2.0 if line.startswith(f"{o}: ") else 2.5 if o == "0" else 0.0 for o in opts]

    agent = LLMAgent(FakeLLM(policy=likes), AgentConfig(orders=True))
    assert agent.choose(view, moves) == 1 and agent.records[-1]["answers"][0] == 0
    few = [{**m, "index": j} for j, m in enumerate([moves[1], *moves[len(acts):]])]
    agent = LLMAgent(llm := FakeLLM(policy=likes), AgentConfig(orders=True))
    assert agent.choose(view, few) == 0 and len(llm.sessions[0].texts) == 2      # one order: one reading
    with pytest.raises(ValueError):
        LLMAgent(FakeLLM(), AgentConfig(orders=True, tools=True))


def test_v3_two_orders_with_the_mask():
    """The answers of the two readings are given in the engine's numbers."""
    from src.agent.positions import build

    eng = build({"id": "t", "seat": 0, "turn": 3, "phase": "battle",
                 "me": {"monsters": [["Celtic Guardian", "atk"], ["Dark Magician", "atk"]]},
                 "opp": {"monsters": [["Rude Kaiser", "atk"]]}})
    view, moves = eng.view(0), eng.moves_for(0)
    agent = LLMAgent(FakeLLM(policy=lambda texts, opts: [3.0 if o == "A" else 0.0 for o in opts]),
                     AgentConfig(orders=True, letters=True, mask=True))
    assert agent.choose(view, moves) == 1
    rec = agent.records[-1]
    assert rec["masked"] == [0] and rec["answers"] == [1, 1] and rec["all_probs"][0] == 0.0


def test_v3_judges_each_move_alone():
    """No list: the board is read once, then each move gets its own question; the move whose yes is the
    most probable is played, wherever it stands."""
    from src.agent.prompts import ASK_JUDGE, JUDGE_LINE, judge_prefix

    eng = main_phase()
    view, moves = eng.view(0), eng.moves_for(0)

    def policy(texts, opts):
        assert opts == ["yes", "no"]
        return [2.0 if moves[2]["description"] in texts[-1] else -1.0, 0.0]

    llm = FakeLLM(policy=policy)
    agent = LLMAgent(llm, AgentConfig(judge=True, outcomes=True, facts=True))
    assert agent.choose(view, moves) == 2
    rec, texts = agent.records[-1], llm.sessions[-1].texts
    assert len(texts) == 1 + len(moves) and texts[0].startswith("<|im_start|>user\nTurn 5")
    assert all(t.startswith(f"Move: {m['description']}. Result: ") for t, m in zip(texts[1:], moves))
    assert all(t.endswith(f"{ASK_JUDGE}<|im_end|>\n<|im_start|>assistant\n") for t in texts[1:])
    assert rec["yes"][2] == max(rec["yes"]) and abs(sum(rec["all_probs"]) - 1) < 0.01
    prefix = judge_prefix(True, True, True, True, True)
    assert prefix.count("yes<|im_end|>") == 3 and prefix.count("no<|im_end|>") == 3
    assert JUDGE_LINE in prefix and "Legal moves" not in prefix and "number" not in prefix
    assert "Result: you win this battle" in prefix and "Result: you lose this battle" in prefix
    for bad in (dict(orders=True), dict(tools=True), dict(choice="generate")):
        with pytest.raises(ValueError):
            LLMAgent(FakeLLM(), AgentConfig(judge=True, **bad))


@pytest.mark.parametrize("way", ["judge", "orders", "calibrate"])
def test_what_needs_probabilities_is_refused_with_the_api_model(way):
    """Mistral Medium gives its choice, not how sure it is (mistral.py): the other options of v3 work with it."""
    llm = FakeLLM()
    llm.gives_probabilities = False
    with pytest.raises(ValueError, match="need a model that gives probabilities"):
        LLMAgent(llm, AgentConfig(**{way: True}))
    eng = main_phase()
    agent = LLMAgent(llm, AgentConfig(outcomes=True, verdict=True, mask=True, facts=True, examples=True,
                                      letters=True, stay=True, useful=True))
    agent.choose(eng.view(0), eng.moves_for(0))
    assert "probs" not in agent.records[0] and "Answer with its letter only." in llm.sessions[0].texts[-1]


def test_v3_reads_a_list_in_the_battles_and_judges_the_other_moves():
    """letters and judge together: a list in the Battle Phases, a question for each move everywhere else,
    also in a window that opens during the opponent's Battle Phase."""
    from src.agent.positions import build

    llm = FakeLLM()
    agent = LLMAgent(llm, AgentConfig(**V3, judge=True))
    assert agent.prefixes == [agent.prefix, agent.judge_prefix]
    assert "Legal moves" in agent.prefix and "Legal moves" not in agent.judge_prefix
    battle = {"id": "t", "seat": 0, "turn": 3, "phase": "battle", "opp": {"monsters": [["Ryu-Kishin", "atk"]]},
              "me": {"monsters": [["Celtic Guardian", "atk"]], "st": ["Waboku"]}}
    window = {**battle, "before": {"type": "attack"}}
    for eng, alone in ((main_phase(), True), (build(battle), False), (build(window), True)):
        view, moves = eng.view(0), eng.moves_for(0)
        agent.choose(view, moves)
        assert agent.asks_alone(view) == alone == ("yes" in agent.records[-1])
        assert ("Legal moves" in llm.sessions[-1].texts[-1]) != alone
    judge_only = LLMAgent(llm, AgentConfig(judge=True))
    assert judge_only.prefixes == [judge_only.judge_prefix]              # the list is not read for nothing
    assert LLMAgent(llm, AgentConfig()).prefixes == [build_prefix(True)]


@pytest.mark.parametrize("way", ["orders", "judge", "letters judge"])
def test_full_game_of_the_other_ways_to_ask(way):
    decks = [load_deck("data/decks/yugi_playable.json"), load_deck("data/decks/kaiba_playable.json")]
    llm = FakeLLM(policy=lambda texts, opts: [float(len(opts) - i) for i in range(len(opts))])
    agent = LLMAgent(llm, AgentConfig(outcomes=True, verdict=True, mask=True, odds=True, facts=True,
                                      **{w: True for w in way.split()}))
    res = play_game(Engine(*decks, seed=8, first=0), [agent, RandomBot(seed=8)])
    assert res["winner"] in (0, 1) and res["invalid"][0] == 0 and res["defaults"][0] == 0
    asked = [r for r in agent.records if r["mode"] == "llm"]
    assert any(r.get("masked") for r in asked)
    assert all(len(r["all_probs"]) == r["n_moves"] and r["answer"] not in r.get("masked", []) for r in asked)


@pytest.mark.skipif(not GAME_EXAMPLES.exists(), reason="the examples are not chosen yet")
def test_v3_adds_solved_decisions_of_real_games():
    """After the three examples of v1, with the same renderer and the same options as live decisions."""
    from src.agent.prompts import judge_prefix

    for letters in (False, True):
        ex = _examples(True, True, True, True, letters, more=True)
        assert ex[:3] == _examples(True, True, True, True, letters) and len(ex) == 6
        attack, *main = (dict(line.split(": ", 1) for line in user.split("Legal moves:\n")[1].splitlines())[answer]
                         for user, answer in ex[3:])
        assert attack.startswith("Attack the opponent's face-down monster")
        assert all(". Result: " in text for text in (attack, *main))
        assert len({a for _, a in ex}) >= 4                          # not always the same label
    prefix = build_prefix(True, True, True, True, True, True, True, True)
    assert prefix.startswith(build_prefix(True, True, True, True, True, True, True))
    assert prefix.count("<|im_start|>user") == 6
    judged = judge_prefix(True, True, True, True, True, True)
    assert judged.count("yes<|im_end|>") == 6 and judged.count("no<|im_end|>") == 8
    asked = re.findall(r"Move: (.+?)\nIs it.+?assistant\n(yes|no)", judged, flags=re.S)
    stops = [(text.split(".")[0], answer) for text, answer in asked if text.startswith("Go to")]
    assert stops == [("Go to Main Phase 2", "yes"),                      # a battle where the only attack loses
                     ("Go to Main Phase 2", "no"), ("Go to the Battle Phase", "no")]     # a monster to play


def test_v3_offers_the_end_of_the_turn_in_main_phase_2_only():
    """Before it, "End your turn" can never be better: the next phase still allows it, and all the rest."""
    from src.agent.positions import build

    llm = FakeLLM(policy=lambda texts, opts: [float(i) for i in range(len(opts))])          # the last option
    agent = LLMAgent(llm, AgentConfig(outcomes=True, mask=True, stay=True))
    spec = {"id": "t", "seat": 0, "turn": 3, "me": {"monsters": [["Celtic Guardian", "atk"]], "hand": ["Feral Imp"],
                                                    "st": ["Waboku"]}, "opp": {"monsters": [["Ryu-Kishin", "atk"]]}}
    for phase, last in (("main1", "next_phase"), ("battle", "next_phase"), ("main2", "end_turn")):
        eng = build({**spec, "phase": phase})
        view, moves = eng.view(0), eng.moves_for(0)
        assert moves[-1]["type"] == "end_turn"
        assert moves[agent.choose(view, moves)]["type"] == last
        rec = agent.records[-1]
        assert (len(moves) - 1 in rec.get("masked", [])) == (phase != "main2")
        assert ("End your turn" in llm.sessions[-1].texts[-1]) == (phase == "main2")
    eng = build({**spec, "phase": "battle", "before": {"type": "attack"}})               # the opponent's turn
    view, moves = eng.view(0), eng.moves_for(0)
    agent.choose(view, moves)
    assert "masked" not in agent.records[-1]


def test_v3_turns_a_monster_to_defense_after_the_battle_only():
    """In Main Phase 1 the change gives up the attack of the monster; the change to attack is offered."""
    from src.agent.positions import build

    mine = [["Celtic Guardian", "atk"], ["Mystical Elf", "def"]]
    for stay, phase, offered in ((True, "main1", ["Mystical Elf"]), (True, "main2", ["Celtic Guardian", "Mystical Elf"]),
                                 (False, "main1", ["Celtic Guardian", "Mystical Elf"])):
        eng = build({"id": "t", "seat": 0, "turn": 3, "phase": phase, "me": {"monsters": mine},
                     "opp": {"monsters": [["Ryu-Kishin", "atk"]]}})
        view, moves = eng.view(0), eng.moves_for(0)
        agent = LLMAgent(FakeLLM(), AgentConfig(outcomes=True, mask=True, stay=stay))
        agent.choose(view, moves)
        masked = agent.records[-1].get("masked", [])
        assert [m["card_name"] for m in moves
                if m["type"] == "change_position" and m["index"] not in masked] == offered


def test_v3_is_not_offered_the_moves_that_bring_nothing():
    """The model does not read them, its answer keeps the engine's index, and with nothing left to choose it
    is not asked at all."""
    from src.agent.positions import build

    def first_card_played(texts, opts):
        label = re.search(r"^(\d+): Activate", texts[-1], flags=re.M)[1]
        return [float(o == label) for o in opts]

    def decide(useful, **spec):
        llm = FakeLLM(policy=first_card_played)
        eng = build({"id": "t", "seat": 0, "turn": 3, **spec})
        view, moves = eng.view(0), eng.moves_for(0)
        agent = LLMAgent(llm, AgentConfig(outcomes=True, mask=True, useful=useful))
        chosen = moves[agent.choose(view, moves)]
        return llm, agent.records[-1], moves, chosen

    main = dict(phase="main1", me={"hand": ["De-Spell"], "st": ["Trap Hole"], "monsters": [["Celtic Guardian", "atk"]]},
                opp={"monsters": [["Ryu-Kishin", "atk"]], "st": ["Just Desserts"]})
    for useful in (False, True):
        llm, rec, moves, chosen = decide(useful, **main)
        own = [m["index"] for m in moves if "targeting your" in m["description"]]
        assert len(own) == 1 and rec.get("masked", []) == own * useful
        assert ("targeting your" in llm.sessions[-1].texts[-1]) == (not useful)
        assert chosen["card_name"] == "De-Spell" and ("targeting your" in chosen["description"]) == (not useful)

    window = dict(phase="battle", before={"type": "attack"}, opp={"monsters": [["Ryu-Kishin Powered", "atk"]]},
                  me={"st": ["Castle Walls"], "monsters": [["Celtic Guardian", "atk"]]})
    llm, rec, moves, chosen = decide(False, **window)
    assert rec["mode"] == "llm" and chosen["card_name"] == "Castle Walls"
    llm, rec, moves, chosen = decide(True, **window)
    assert rec["mode"] == "fast" and chosen["type"] == "pass" and not llm.sessions


def test_what_waits_is_still_allowed_in_main_phase_2():
    """In real games: a player that goes on without attacking finds again each move that v3 was not offered."""
    from collections import Counter

    from src.agent.agent import can_wait
    from src.agent.battle_bench import decisions
    from src.agent.move_values import clone
    from src.engine.engine import Engine
    from src.engine.state import Phase

    seen = Counter()
    for seed in range(4500, 4506):
        for _, eng, seat in decisions(seed):
            waiting = {(m["type"], m["card"]) for m in eng.moves_for(seat) if can_wait(eng.view(seat), m)}
            if waiting:
                later = Engine.from_state(clone(eng.s))
                while later.s.phase != Phase.MAIN2:
                    later.next_phase()
                assert waiting <= {(m["type"], m["card"]) for m in later.moves_for(seat)}
                seen.update((eng.s.phase.value, kind) for kind, _ in waiting)
    assert {k[1] for k in seen} == {"end_turn", "change_position"} and min(seen.values()) >= 10, seen
