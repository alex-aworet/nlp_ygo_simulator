"""F8: RandomBot, ScriptedBot and the target_cards field they rely on."""
import pytest

from src.engine.bots import RandomBot, ScriptedBot
from src.engine.cards import CardData, Kind, load_deck
from src.engine.effects import EFFECTS
from src.engine.engine import Engine
from src.engine.player import play_game
from src.engine.state import Phase, Pos

from .helpers import BIG, LV4, LV7, Board

SMALL = CardData(50, "Small Monster", Kind.MONSTER, level=2, atk=500, defense=500)


def spell(name):
    return CardData(100, name, Kind.SPELL, effect=name)


def trap(name):
    return CardData(200, name, Kind.TRAP, effect=name)


@pytest.fixture(scope="module")
def decks():
    return (load_deck("data/decks/yugi_playable.json"),
            load_deck("data/decks/kaiba_playable.json"))


def chosen(eng, p=0):
    moves = eng.moves_for(p)
    return moves[ScriptedBot().choose(eng.view(p), moves)]


# ------------------------------------------------------------------- full games
@pytest.mark.parametrize("pair", ["random-random", "scripted-random", "scripted-scripted"])
def test_bots_play_full_games_with_valid_moves(decks, pair):
    make = {"random": lambda i: RandomBot(seed=i), "scripted": lambda i: ScriptedBot()}
    a, b = pair.split("-")
    for i in range(15):
        r = play_game(Engine(*decks, seed=i, first=i % 2), [make[a](i), make[b](i + 1000)])
        assert r["winner"] in (0, 1)
        assert r["invalid"] == [0, 0] and r["defaults"] == [0, 0]


def test_random_bot_is_deterministic(decks):
    logs = []
    for _ in range(2):
        eng = Engine(*decks, seed=7, first=0)
        play_game(eng, [RandomBot(seed=1), RandomBot(seed=2)])
        logs.append(eng.s.log)
    assert logs[0] == logs[1]


def test_scripted_bot_beats_random_bot(decks):
    n, wins = 40, 0
    for i in range(n):
        seat = i % 2
        players = [None, None]
        players[seat], players[1 - seat] = ScriptedBot(), RandomBot(seed=i)
        wins += play_game(Engine(*decks, seed=i, first=(i // 2) % 2), players)["winner"] == seat
    assert wins / n > 0.8


# ----------------------------------------------------------------- target_cards
def test_target_cards_hide_opponent_face_down_cards():
    b = Board()
    b.hand(spell("Mystical Space Typhoon"))
    mine = b.st(trap("Waboku"), p=0)
    theirs = b.st(trap("Trap Hole"), p=1)
    eng = b.engine(EFFECTS)
    by_target = {m["targets"][0]: m["target_cards"][0]
                 for m in eng.moves_for(0) if m["type"] == "activate"}
    assert by_target[theirs.uid] == {"uid": theirs.uid, "face_down": True}
    assert by_target[mine.uid]["name"] == "Waboku"


def test_target_cards_show_graveyard_monsters():
    b = Board()
    b.hand(spell("Monster Reborn"))
    gy = b.card(LV7, owner=1)
    b.s.players[1].graveyard.append(gy)
    eng = b.engine(EFFECTS)
    [m] = [m for m in eng.moves_for(0) if m["type"] == "activate"]
    assert m["target_cards"][0]["name"] == LV7.name and m["target_cards"][0]["atk"] == LV7.atk


# --------------------------------------------------------------- scripted spells
def test_dark_hole_only_when_the_opponent_loses_more():
    b = Board()
    b.hand(spell("Dark Hole"))
    b.monster(BIG, p=0)                       # 1700 against 1400: keep my board
    b.monster(LV4, p=1)
    assert chosen(b.engine(EFFECTS))["type"] != "activate"

    b.monster(LV7, p=1)                       # 1700 against 3900: wipe the board
    assert chosen(b.engine(EFFECTS))["card_name"] == "Dark Hole"


def test_monster_reborn_takes_the_strongest_target():
    b = Board()
    b.hand(spell("Monster Reborn"))
    for data, p in ((LV4, 0), (LV7, 1), (BIG, 0)):
        b.s.players[p].graveyard.append(b.card(data, owner=p))
    m = chosen(b.engine(EFFECTS))
    assert m["card_name"] == "Monster Reborn" and m["target_cards"][0]["name"] == LV7.name


def test_spell_removal_never_hits_my_own_cards():
    b = Board()
    b.hand(spell("Mystical Space Typhoon"))
    b.st(trap("Waboku"), p=0)
    assert chosen(b.engine(EFFECTS))["type"] != "activate"


def test_dian_keto_waits_until_lp_are_low():
    b = Board()
    b.hand(spell("Dian Keto the Cure Master"))
    assert chosen(b.engine(EFFECTS))["type"] != "activate"
    b.s.players[0].lp = 5000
    assert chosen(b.engine(EFFECTS))["card_name"] == "Dian Keto the Cure Master"


# ---------------------------------------------------------------- scripted traps
def attack_window(attacker, defender, def_pos=Pos.ATK, trap_name="Waboku"):
    """Player 0 attacks player 1, who has `trap_name` Set: returns the engine in the window."""
    b = Board(phase=Phase.BATTLE)
    a = b.monster(attacker, p=0)
    d = b.monster(defender, p=1, pos=def_pos)
    b.st(trap(trap_name), p=1)
    eng = b.engine(EFFECTS)
    [m] = [m for m in eng.moves_for(0) if m["type"] == "attack"
           and m["card"] == a.uid and m["targets"] == [d.uid]]
    eng.step_index(m["index"])
    assert eng.decider() == 1
    return eng


def test_waboku_only_when_the_attack_hurts():
    assert chosen(attack_window(LV7, LV4), p=1)["card_name"] == "Waboku"      # 2500 vs 1400
    assert chosen(attack_window(LV4, LV7), p=1)["type"] == "pass"             # 1400 vs 2500


def test_reinforcements_only_when_500_turns_the_fight():
    assert chosen(attack_window(BIG, LV4, trap_name="Reinforcements"), p=1)["type"] == "respond"
    assert chosen(attack_window(LV7, LV4, trap_name="Reinforcements"), p=1)["type"] == "pass"


def test_trap_hole_on_summon():
    b = Board()
    b.hand(LV4)
    b.st(trap("Trap Hole"), p=1)
    eng = b.engine(EFFECTS)
    [m] = [m for m in eng.moves_for(0) if m["type"] == "normal_summon"]
    eng.step_index(m["index"])
    assert chosen(eng, p=1)["card_name"] == "Trap Hole"


# --------------------------------------------------------------- scripted battle
def test_attacks_the_strongest_monster_it_can_destroy():
    b = Board(phase=Phase.BATTLE)
    b.monster(LV7, p=0)
    b.monster(SMALL, p=1)
    strong = b.monster(BIG, p=1)
    m = chosen(b.engine(EFFECTS))
    assert m["type"] == "attack" and m["targets"] == [strong.uid]


def test_does_not_attack_into_a_stronger_monster():
    b = Board(phase=Phase.BATTLE)
    b.monster(LV4, p=0)
    b.monster(LV7, p=1)
    assert chosen(b.engine(EFFECTS))["type"] == "next_phase"

