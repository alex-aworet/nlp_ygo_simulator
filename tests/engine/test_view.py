"""F7: the player view, move dicts, the Player protocol and the retry rule."""
import copy
import json
import random
from dataclasses import replace

import pytest

from src.engine.cards import CardData, Kind, load_deck
from src.engine.effects import EFFECTS
from src.engine.engine import Engine
from src.engine.moves import MT
from src.engine.player import MAX_RETRIES, play_game
from src.engine.state import Phase, Pos

from .helpers import BIG, LV4, Board

HIDDEN = CardData(9999, "ZZZ Hidden Card", Kind.MONSTER, level=4, atk=1234, defense=1234)


@pytest.fixture(scope="module")
def decks():
    return (load_deck("data/decks/yugi_playable.json"),
            load_deck("data/decks/kaiba_playable.json"))


def random_step(eng, rng):
    moves = eng.legal_moves()
    pool = [m for m in moves if m.type != MT.END_TURN] if rng.random() < 0.9 else moves
    eng.step(rng.choice(pool or moves))


def hidden_from(s, viewer):
    """Cards `viewer` must not identify: opponent's hand, both decks, opponent's Set cards."""
    opp = s.players[1 - viewer]
    cards = list(opp.hand) + list(opp.deck) + list(s.players[viewer].deck)
    cards += [c for c in opp.field_monsters() + opp.field_spells() if c.pos == Pos.SET]
    return cards


def seen_by(eng, p):
    return json.dumps({"view": eng.view(p), "moves": eng.moves_for(p)}, sort_keys=True)


@pytest.mark.parametrize("seed", range(8))
def test_view_does_not_depend_on_hidden_cards(decks, seed):
    """Replacing every hidden card by another card must not change what the player sees."""
    rng = random.Random(seed)
    eng = Engine(*decks, seed=seed, first=seed % 2)
    while eng.s.winner is None:
        p = eng.decider()
        before = seen_by(eng, p)
        other = Engine.from_state(copy.deepcopy(eng.s), eng.effects)
        for c in hidden_from(other.s, p):
            c.data = replace(HIDDEN, kind=c.data.kind, effect=c.data.effect)
        assert seen_by(other, p) == before
        random_step(eng, rng)


@pytest.mark.parametrize("seed", range(20))
def test_public_log_never_names_a_hidden_card(decks, seed):
    """At the moment it is written, a log text only names cards that are public."""
    rng = random.Random(seed)
    eng = Engine(*decks, seed=seed, first=seed % 2)
    seen = len(eng.s.log)
    while eng.s.winner is None:
        random_step(eng, rng)
        s = eng.s
        public = {c.data.name for p in s.players for c in p.field_monsters() + p.field_spells()
                  if c.pos != Pos.SET}
        public |= {c.data.name for p in s.players for c in p.graveyard}
        secret = {c.data.name for p in s.players for c in p.all_cards()} - public
        for e in s.log[seen:]:
            text = e.get("text", "")
            for name in sorted(public, key=len, reverse=True):   # "Ryu-Kishin Powered" vs "Ryu-Kishin"
                text = text.replace(name, "#")
            for name in secret:
                assert name not in text, (name, e)
        seen = len(s.log)


def test_view_hides_opponent_cards_and_shows_mine():
    b = Board()
    b.hand(LV4)
    b.hand(BIG, p=1)
    b.monster(LV4, pos=Pos.SET)
    b.monster(BIG, p=1, pos=Pos.SET)
    face_up = b.monster(LV4, p=1)
    b.st(CardData(5, "Trap Hole", Kind.TRAP, effect="Trap Hole"), p=1)
    v = b.engine(EFFECTS).view(0)
    assert v["you"]["hand"][0]["name"] == "Celtic Guardian"
    assert v["you"]["monsters"][0]["position"] == "face-down defense"
    assert v["opponent"]["hand_size"] == 1 and "hand" not in v["opponent"]
    assert v["opponent"]["monsters"][0] == {"uid": v["opponent"]["monsters"][0]["uid"], "face_down": True}
    assert v["opponent"]["monsters"][1]["name"] == face_up.data.name
    assert v["opponent"]["spells_traps"][0]["face_down"] is True
    text = json.dumps(v)
    assert "Battle Ox" not in text and "Trap Hole" not in text
    assert "text" not in v["you"]["hand"][0]                      # decision A: no card text


def test_window_is_shown_only_to_the_responder():
    b = Board()
    ox = b.hand(BIG)
    b.st(CardData(5, "Trap Hole", Kind.TRAP, effect="Trap Hole"), p=1)
    eng = b.engine(EFFECTS)
    eng.step(next(m for m in eng.legal_moves() if m.type == MT.NORMAL_SUMMON))
    assert eng.decider() == 1
    w = eng.view(1)["window"]
    assert w["event"] == "summon" and w["source"] == ox.uid and "Battle Ox" in w["description"]
    assert eng.view(0)["window"] is None
    assert eng.moves_for(0) == []
    assert [m["type"] for m in eng.moves_for(1)] == ["respond", "pass"]


def test_move_dicts_match_engine_moves():
    b = Board(phase=Phase.BATTLE)
    ox = b.monster(BIG)
    b.monster(LV4, p=1, pos=Pos.DEF)
    b.monster(LV4, p=1, pos=Pos.SET)
    eng = b.engine()
    ds = eng.moves_for(0)
    assert [d["index"] for d in ds] == list(range(len(eng.legal_moves())))
    attacks = [d for d in ds if d["type"] == "attack"]
    assert {d["target_value"] for d in attacks} == {1200, None}   # DEF known, face-down unknown
    assert all(d["atk"] == 1700 and d["card"] == ox.uid for d in attacks)
    json.dumps(ds)


def test_view_log_is_written_from_the_viewer_side():
    b = Board()
    ox = b.hand(BIG)
    eng = b.engine()
    eng.step(next(m for m in eng.legal_moves() if m.type == MT.NORMAL_SUMMON))
    assert eng.view(0)["log"][-1] == "You Normal Summoned Battle Ox (ATK 1700)"
    assert eng.view(1)["log"][-1] == "The opponent Normal Summoned Battle Ox (ATK 1700)"
    assert eng.view(0, log_size=0)["log"] == []


# ------------------------------------------------- Player protocol and retries
class DictBot:
    """A fake agent that only reads the view and move dicts (the plan's 'done' test)."""
    name = "dict-bot"

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def choose(self, view, moves):
        assert isinstance(view["you"]["lp"], int) and all("description" in m for m in moves)
        for t in ("respond", "direct_attack", "normal_summon", "tribute_summon"):
            options = [m for m in moves if m["type"] == t]
            if options:
                return max(options, key=lambda m: m["atk"] or 0)["index"]
        non_end = [m for m in moves if m["type"] != "end_turn"]
        return self.rng.choice(non_end or moves)["index"]


class NeverValid:
    name = "broken"

    def choose(self, view, moves):
        return -1


class ValidAfterOneError:
    name = "sloppy"

    def __init__(self):
        self.errors = []

    def choose(self, view, moves):
        if "error" in view:
            self.errors.append(view["error"])
            return moves[-1]["index"]
        return 999


@pytest.mark.parametrize("seed", range(10))
def test_fake_agent_plays_full_games(decks, seed):
    eng = Engine(*decks, seed=seed, first=seed % 2)
    result = play_game(eng, [DictBot(seed), DictBot(seed + 100)])
    assert result["winner"] in (0, 1) and result["invalid"] == [0, 0]
    json.dumps(result)


def test_invalid_answers_fall_back_to_default_moves(decks):
    eng = Engine(*decks, seed=1)
    result = play_game(eng, [NeverValid(), DictBot(1)])
    assert result["invalid"][0] == (MAX_RETRIES + 1) * result["defaults"][0] > 0
    assert result["invalid"][1] == 0 and result["winner"] in (0, 1)


def test_retry_tells_the_player_what_went_wrong(decks):
    eng = Engine(*decks, seed=2)
    sloppy = ValidAfterOneError()
    result = play_game(eng, [sloppy, DictBot(2)])
    assert result["defaults"][0] == 0 and result["invalid"][0] == result["decisions"][0]
    assert "999" in sloppy.errors[0]
