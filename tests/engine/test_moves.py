"""F4: legal moves on hand-built boards (step() arrives in F5)."""
import pytest

from src.engine.cards import CardData, Kind, load_deck
from src.engine.effects import Effect
from src.engine.engine import Engine
from src.engine.moves import MT, describe, legal_moves
from src.engine.state import CardInstance, GameState, Phase, PlayerState, Pos, Window

LV4 = CardData(1, "Celtic Guardian", Kind.MONSTER, level=4, atk=1400, defense=1200)
LV4B = CardData(2, "Feral Imp", Kind.MONSTER, level=4, atk=1300, defense=1400)
LV7 = CardData(3, "Dark Magician", Kind.MONSTER, level=7, atk=2500, defense=2100)
FLIP = CardData(4, "Man-Eater Bug", Kind.MONSTER, level=2, atk=450, defense=600)
SPELL = CardData(5, "Test Spell", Kind.SPELL, effect="Test Spell")
NOEFF = CardData(6, "Unscripted Spell", Kind.SPELL)
TRAP = CardData(7, "Test Trap", Kind.TRAP, effect="Test Trap")


class AlwaysSpell(Effect):
    pass                                        # [()] : activatable, no target


class NeverSpell(Effect):
    def target_options(self, s, card):
        return []


class AlwaysTrap(Effect):
    window = "any"

    def can_respond(self, s, card, window):
        return True


EFFECTS = {"Test Spell": AlwaysSpell(), "Test Trap": AlwaysTrap()}


class Board:
    """Empty board on turn 3, player 0 active in Main Phase 1."""
    def __init__(self, turn=3, phase=Phase.MAIN1):
        self.s = GameState(players=[PlayerState(), PlayerState()], turn=turn, phase=phase)
        self._uid = 0

    def card(self, data, owner=0):
        self._uid += 1
        return CardInstance(self._uid, data, owner=owner, controller=owner)

    def hand(self, data, p=0):
        c = self.card(data, p)
        self.s.players[p].hand.append(c)
        return c

    def monster(self, data, p=0, pos=Pos.ATK, placed=1, zone=None):
        c = self.card(data, p)
        c.pos, c.turn_placed = pos, placed
        pl = self.s.players[p]
        pl.monsters[pl.free_monster_zone() if zone is None else zone] = c
        return c

    def st(self, data, p=0, placed=1):
        c = self.card(data, p)
        c.pos, c.turn_placed = Pos.SET, placed
        self.s.players[p].spells[self.s.players[p].free_spell_zone()] = c
        return c

    def moves(self, effects=EFFECTS):
        return legal_moves(self.s, effects)


def types(moves):
    return [m.type for m in moves]


# ------------------------------------------------------------- plan's 5 cases
def test_empty_hand_only_phase_moves():
    assert types(Board().moves()) == [MT.NEXT_PHASE, MT.END_TURN]


def test_level7_with_one_monster_cannot_be_summoned():
    b = Board()
    b.hand(LV7)
    b.monster(LV4)
    assert not {MT.TRIBUTE_SUMMON, MT.SET_MONSTER} & set(types(b.moves()))


def test_level7_with_two_monsters():
    b = Board()
    dm = b.hand(LV7)
    m1, m2 = b.monster(LV4), b.monster(LV4B)
    ms = [m for m in b.moves() if m.card == dm.uid]
    assert [(m.type, m.tributes) for m in ms] == [
        (MT.TRIBUTE_SUMMON, (m1.uid, m2.uid)), (MT.SET_MONSTER, (m1.uid, m2.uid))]


def test_turn_1_has_no_attacks():
    decks = (load_deck("data/decks/yugi_playable.json"),
             load_deck("data/decks/kaiba_playable.json"))
    eng = Engine(*decks, seed=1)
    ms = legal_moves(eng.s, EFFECTS)
    assert not {MT.ATTACK, MT.DIRECT_ATTACK} & set(types(ms))
    nxt = next(m for m in ms if m.type == MT.NEXT_PHASE)
    assert describe(nxt, eng.s) == "Go to Main Phase 2"


def test_direct_attack_only_when_opponent_has_no_monster():
    b = Board(phase=Phase.BATTLE)
    a = b.monster(LV4)
    assert [(m.type, m.card) for m in b.moves()][:1] == [(MT.DIRECT_ATTACK, a.uid)]
    d = b.monster(LV4B, p=1)
    ms = b.moves()
    assert MT.DIRECT_ATTACK not in types(ms)
    assert any(m.type == MT.ATTACK and m.targets == (d.uid,) for m in ms)


# ---------------------------------------------------------------- other rules
def test_one_normal_summon_per_turn():
    b = Board()
    b.hand(LV4)
    assert MT.NORMAL_SUMMON in types(b.moves())
    b.s.players[0].normal_summon_used = True
    assert not {MT.NORMAL_SUMMON, MT.SET_MONSTER} & set(types(b.moves()))


def test_full_monster_zones_block_summon_but_not_tribute():
    b = Board()
    b.hand(LV4)
    b.hand(LV7)
    for _ in range(5):
        b.monster(LV4B)
    ts = types(b.moves())
    assert MT.NORMAL_SUMMON not in ts and MT.TRIBUTE_SUMMON in ts


def test_flip_summon_not_on_turn_it_was_set():
    b = Board()
    b.monster(FLIP, pos=Pos.SET, placed=3)
    assert MT.FLIP_SUMMON not in types(b.moves())
    b.s.turn = 4
    assert MT.FLIP_SUMMON in types(b.moves())


def test_change_position_restrictions():
    b = Board()
    m = b.monster(LV4, placed=3)                       # placed this turn
    assert MT.CHANGE_POS not in types(b.moves())
    m.turn_placed = 1
    assert MT.CHANGE_POS in types(b.moves())
    m.attacked = True
    assert MT.CHANGE_POS not in types(b.moves())
    m.attacked, m.pos_changed = False, True
    assert MT.CHANGE_POS not in types(b.moves())


def test_spell_activation_rules():
    b = Board()
    sp = b.hand(SPELL)
    b.hand(NOEFF)
    ms = b.moves()
    assert any(m.type == MT.ACTIVATE and m.card == sp.uid for m in ms)
    assert sum(m.type == MT.ACTIVATE for m in ms) == 1        # unscripted spell: Set only
    assert sum(m.type == MT.SET_ST for m in ms) == 2
    assert not any(m.type == MT.ACTIVATE for m in b.moves({"Test Spell": NeverSpell()}))


def test_set_spell_activatable_same_turn_even_with_full_zones():
    b = Board()
    set_spell = b.st(SPELL, placed=3)
    for _ in range(4):
        b.st(NOEFF)
    in_hand = b.hand(SPELL)
    acts = [m.card for m in b.moves() if m.type == MT.ACTIVATE]
    assert acts == [set_spell.uid]                 # the hand copy needs a free zone
    assert in_hand.uid not in acts


def test_traps_never_activated_in_main_phase():
    b = Board()
    b.st(TRAP, placed=1)
    assert not {MT.ACTIVATE, MT.RESPOND} & set(types(b.moves()))


def test_response_window_only_respond_or_pass():
    b = Board()
    attacker = b.monster(LV4)
    old = b.st(TRAP, p=1, placed=2)
    b.st(TRAP, p=1, placed=3)                      # Set this turn: not usable
    b.s.window = Window(event="attack", responder=1, source_uid=attacker.uid)
    ms = b.moves()
    assert [(m.type, m.card) for m in ms] == [(MT.RESPOND, old.uid), (MT.PASS, None)]


def test_copies_in_hand_give_one_move():
    b = Board()
    b.hand(LV4)
    b.hand(LV4)
    assert types(b.moves()).count(MT.NORMAL_SUMMON) == 1


def test_main_phase_2_has_no_next_phase():
    b = Board(phase=Phase.MAIN2)
    assert types(b.moves()) == [MT.END_TURN]


def test_no_moves_when_game_over():
    b = Board()
    b.s.winner = 0
    assert b.moves() == []


def test_same_state_same_moves():
    b = Board()
    for d in (LV4, LV4B, LV7, SPELL):
        b.hand(d)
    b.monster(LV4)
    assert b.moves() == b.moves()


# ------------------------------------------------------------------ describe
def test_describe_hides_opponent_face_down_cards():
    b = Board(phase=Phase.BATTLE)
    a = b.monster(LV4)
    hidden = b.monster(FLIP, p=1, pos=Pos.SET, zone=2)
    atk = next(m for m in b.moves() if m.type == MT.ATTACK)
    text = describe(atk, b.s)
    assert "Man-Eater Bug" not in text
    assert text == ("Attack the opponent's face-down monster in zone 3 with "
                    "your Celtic Guardian (ATK 1400, attack position)")
    assert "Man-Eater Bug" in describe(atk, b.s, viewer=1)   # its owner knows it
    assert a and hidden


def test_describe_tribute_summon():
    b = Board()
    b.hand(LV7)
    b.monster(LV4)
    b.monster(LV4B)
    ts = next(m for m in b.moves() if m.type == MT.TRIBUTE_SUMMON)
    assert describe(ts, b.s) == (
        "Tribute Summon Dark Magician (Level 7, ATK 2500 / DEF 2100) by tributing "
        "your Celtic Guardian (ATK 1400, attack position) and "
        "your Feral Imp (ATK 1300, attack position)")


def test_every_move_has_a_description():
    b = Board()
    for d in (LV4, LV7, SPELL, TRAP):
        b.hand(d)
    b.monster(LV4B)
    b.monster(FLIP, pos=Pos.SET, placed=1)
    for m in b.moves():
        assert describe(m, b.s)
