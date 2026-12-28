"""The value of a move (src/agent/move_values.py): the redraw hides nothing the player sees and shows
nothing it does not, the simulated games are the engine's, and the values say what they should."""
import random
from collections import Counter

import pytest

from src.agent.battle_bench import decisions, replay
from src.agent.move_values import clone, play_out, redraw, values
from src.agent.positions import build
from src.engine.bots import ScriptedBot
from src.engine.engine import Engine
from src.engine.moves import tributes_needed
from src.engine.player import play_game
from src.engine.state import Pos

SEEDS = range(4900, 4904)              # games used by no benchmark


def no_log(view):
    return {k: v for k, v in view.items() if k != "log"}


def hidden_from(s, seat):
    opp = s.players[1 - seat]
    return [c for c in opp.field_monsters() + opp.field_spells() if c.pos == Pos.SET] + opp.hand + opp.deck


@pytest.mark.parametrize("seed", SEEDS)
def test_a_redraw_changes_nothing_the_player_sees(seed):
    rng, checked = random.Random(0), 0
    for k, eng, p in decisions(seed):
        if k % 5:
            continue
        drawn = Engine.from_state(redraw(eng.s, p, rng), eng.effects)
        drawn.s.check_invariants()
        assert no_log(drawn.view(p)) == no_log(eng.view(p))
        assert drawn.moves_for(p) == eng.moves_for(p)
        checked += 1
    assert checked > 5


def test_a_redraw_draws_every_hidden_card_again_and_only_those():
    eng, p = replay(4900, 40)
    rng = random.Random(0)
    before = Counter(c.data.name for c in hidden_from(eng.s, p))
    names = {tuple(c.data.name for c in hidden_from(redraw(eng.s, p, rng), p)) for _ in range(10)}
    assert len(names) == 10 and all(Counter(n) == before for n in names)
    decks = {tuple(c.data.name for c in redraw(eng.s, p, rng).players[p].deck) for _ in range(10)}
    assert len(decks) == 10                                # the order of the player's own deck
    mine = lambda s: Counter(c.data.name for c in s.players[p].deck)
    assert mine(redraw(eng.s, p, rng)) == mine(eng.s)


def test_a_face_down_card_can_only_be_one_that_may_lie_there():
    """The player sees the zone, and saw how many monsters were tributed when the card was Set."""
    rng, seen = random.Random(0), Counter()
    for seed in SEEDS:
        for k, eng, p in decisions(seed):
            if k % 3:
                continue
            new = redraw(eng.s, p, rng)
            for old, now in zip(eng.s.players[1 - p].monsters, new.players[1 - p].monsters):
                if old is not None and old.pos == Pos.SET:
                    assert tributes_needed(now.data.level) == tributes_needed(old.data.level)
                    seen[now.data.name] += 1
    assert len(seen) > 8                                   # not always the same card


def test_the_simulated_game_is_the_real_one():
    """Without a redraw, the scripted bot on both sides gives the same winner as the game loop."""
    for seed in SEEDS:
        eng, _ = replay(seed, 10)
        copied = clone(eng.s)
        log = len(eng.s.log)
        winner = play_out(copied, eng.effects)
        assert len(eng.s.log) == log and eng.s.winner is None          # the original is not played on
        assert winner == play_game(eng, [ScriptedBot(), ScriptedBot()])["winner"]


def test_values_say_what_wins():
    """Opponent at 1000 LP, the player at 300: Celtic Guardian on Kaibaman wins the duel at once
    (1200 damage); otherwise La Jinn (1800 ATK) attacks next."""
    eng = build({"id": "t", "seat": 0, "turn": 3, "phase": "battle",
                 "me": {"monsters": [["Celtic Guardian", "atk"]], "lp": 300},
                 "opp": {"monsters": [["La Jinn the Mystical Genie of the Lamp", "atk"],
                                      ["Kaibaman", "atk"]], "lp": 1000}})
    won = {(m["type"], *(t["name"] for t in m["target_cards"])): w
           for m, w in zip(eng.moves_for(0), values(eng, 0, 20))}
    assert won["attack", "Kaibaman"] == 20 and won["next_phase",] < 10


def test_values_depend_only_on_what_the_player_sees():
    """The same position with another monster face-down: the same view, so the same values."""
    def position(name, other):
        return build({"id": "t", "seat": 0, "turn": 5, "phase": "battle",
                      "me": {"monsters": [["Silver Fang", "atk"]], "hand": ["Feral Imp"], "lp": 1000},
                      "opp": {"monsters": [[name, "set"]], "lp": 4000, "hand": [
                          other, "Battle Ox", "Rogue Doll", "Ryu-Kishin Powered", "Judge Man"]}})
    weak, strong = position("Kaibaman", "Mysterious Puppeteer"), position("Mysterious Puppeteer", "Kaibaman")
    assert no_log(weak.view(0)) == no_log(strong.view(0))
    assert values(weak, 0, 15) == values(strong, 0, 15)
    assert values(weak, 0, 15, seed=1) != values(weak, 0, 15, seed=2)
