"""Legal moves (F4): every move a player can make, and only those.

Rules references (R-...) point to data/rules/RULES.md.
The list order is deterministic, because players answer with an index.
"""
from dataclasses import dataclass
from enum import Enum
from itertools import combinations

from .cards import Kind
from .effects import EFFECTS
from .state import GameState, Phase, Pos


class MT(str, Enum):
    NORMAL_SUMMON = "normal_summon"
    TRIBUTE_SUMMON = "tribute_summon"
    SET_MONSTER = "set_monster"
    SET_ST = "set_spell_trap"
    ACTIVATE = "activate"
    FLIP_SUMMON = "flip_summon"
    CHANGE_POS = "change_position"
    ATTACK = "attack"
    DIRECT_ATTACK = "direct_attack"
    RESPOND = "respond"
    PASS = "pass"
    NEXT_PHASE = "next_phase"
    END_TURN = "end_turn"


@dataclass(frozen=True)
class Move:
    type: MT
    card: int | None = None              # uid of the card played
    targets: tuple[int, ...] = ()        # uids targeted
    tributes: tuple[int, ...] = ()       # uids tributed


def tributes_needed(level: int) -> int:
    """R-SUM-02: Level 5-6 need 1 tribute, Level 7+ need 2."""
    return 0 if level <= 4 else (1 if level <= 6 else 2)


def next_phase_of(s: GameState) -> Phase:
    """Phase reached by NEXT_PHASE from the current Main/Battle phase."""
    if s.phase == Phase.MAIN1:
        return Phase.MAIN2 if s.turn == 1 else Phase.BATTLE   # R-TRN-04
    return Phase.MAIN2 if s.phase == Phase.BATTLE else Phase.END


def legal_moves(s: GameState, effects=EFFECTS) -> list[Move]:
    if s.winner is not None:
        return []
    if s.window is not None:
        return _response_moves(s, effects)
    if s.phase in (Phase.MAIN1, Phase.MAIN2):
        moves = _main_moves(s, effects)
    elif s.phase == Phase.BATTLE:
        moves = _battle_moves(s)
    else:
        return []
    if s.phase != Phase.MAIN2:                 # in Main 2, next phase = end turn
        moves.append(Move(MT.NEXT_PHASE))
    moves.append(Move(MT.END_TURN))
    return moves


def _main_moves(s: GameState, effects) -> list[Move]:
    me = s.me
    moves: list[Move] = []
    field_uids = [m.uid for m in me.field_monsters()]
    seen_names = set()

    # Cards in hand: one set of moves per distinct card name (copies are equivalent).
    for c in me.hand:
        if c.data.name in seen_names:
            continue
        seen_names.add(c.data.name)

        if c.data.kind == Kind.MONSTER:
            if me.normal_summon_used:                                   # R-SUM-01/03
                continue
            n = tributes_needed(c.data.level)
            if n == 0:
                if me.free_monster_zone() is not None:
                    moves += [Move(MT.NORMAL_SUMMON, c.uid), Move(MT.SET_MONSTER, c.uid)]
            else:
                for trib in combinations(field_uids, n):                # R-SUM-02
                    moves += [Move(MT.TRIBUTE_SUMMON, c.uid, tributes=trib),
                              Move(MT.SET_MONSTER, c.uid, tributes=trib)]
        else:
            if me.free_spell_zone() is None:                            # R-FLD-03
                continue
            moves.append(Move(MT.SET_ST, c.uid))
            if c.data.kind == Kind.SPELL:                               # R-SPL-01/02
                moves += _activations(s, c, effects)

    # Spells already Set: activatable even the turn they were Set (R-SPL-03).
    for st in me.field_spells():
        if st.data.kind == Kind.SPELL:
            moves += _activations(s, st, effects)

    # Monsters on the field.
    for m in me.field_monsters():
        if m.turn_placed >= s.turn or m.pos_changed:                    # R-POS-02
            continue
        if m.pos == Pos.SET:
            moves.append(Move(MT.FLIP_SUMMON, m.uid))                   # R-SUM-04
        elif not m.attacked:
            moves.append(Move(MT.CHANGE_POS, m.uid))                    # R-POS-01
    return moves


def _activations(s: GameState, card, effects) -> list[Move]:
    eff = effects.get(card.data.effect) if card.data.effect else None
    if eff is None:
        return []
    return [Move(MT.ACTIVATE, card.uid, targets=tg) for tg in eff.target_options(s, card)]


def _battle_moves(s: GameState) -> list[Move]:
    moves: list[Move] = []
    defenders = s.opp.field_monsters()
    for m in s.me.field_monsters():
        if m.pos != Pos.ATK or m.attacked:                              # R-BAT-01
            continue
        if not defenders:
            moves.append(Move(MT.DIRECT_ATTACK, m.uid))                 # R-BAT-05
        for d in defenders:
            moves.append(Move(MT.ATTACK, m.uid, targets=(d.uid,)))      # R-BAT-02
    return moves


def _response_moves(s: GameState, effects) -> list[Move]:
    """R-TRP-03: one eligible Set trap, or pass. Nothing else during a window."""
    w = s.window
    moves: list[Move] = []
    for t in s.players[w.responder].field_spells():
        if t.data.kind != Kind.TRAP or t.turn_placed >= s.turn:         # R-TRP-01
            continue
        eff = effects.get(t.data.effect) if t.data.effect else None
        if eff is None or not eff.can_respond(s, t, w):
            continue
        moves += [Move(MT.RESPOND, t.uid, targets=tg) for tg in eff.target_options(s, t)]
    moves.append(Move(MT.PASS))
    return moves


# --------------------------------------------------------------------- describe
PHASE_NAMES = {Phase.BATTLE: "the Battle Phase", Phase.MAIN2: "Main Phase 2",
               Phase.END: "the End Phase"}


def card_label(s: GameState, uid: int, viewer: int | None) -> str:
    """How `viewer` refers to a card: never reveals an opponent's face-down card.
    viewer=None gives the public label used in the shared move log (hides every face-down card)."""
    c = s.find(uid)
    if viewer is None:
        side = f"player {c.controller}'s"
    else:
        side = "your" if c.controller == viewer else "the opponent's"
    hidden = c.pos == Pos.SET and (viewer is None or c.controller != viewer)
    pl = s.players[c.controller]
    zone_of = lambda zones: next((i + 1 for i, z in enumerate(zones) if z is c), None)
    if zone_of(pl.monsters):
        zone = zone_of(pl.monsters)
        if hidden:
            return f"{side} face-down monster in zone {zone}"
        stats = f"ATK {c.atk}" if c.pos == Pos.ATK else f"DEF {c.defense}"
        state = {"atk": "attack position", "def": "defense position",
                 "set": "face-down"}[c.pos.value]
        return f"{side} {c.data.name} ({stats}, {state})"
    if zone_of(pl.spells):
        zone = zone_of(pl.spells)
        if hidden:
            return f"{side} face-down Spell/Trap in zone {zone}"
        return f"{side} {c.data.name}"
    if any(g is c for g in s.players[c.owner].graveyard):
        if viewer is None:
            owner = f"player {c.owner}'s"
        else:
            owner = "your" if c.owner == viewer else "the opponent's"
        return f"{c.data.name} from {owner} graveyard"
    return c.data.name                                   # in the viewer's hand


def describe(m: Move, s: GameState, viewer: int | None = None) -> str:
    """Natural-language description for the LLM agent and the demo (wording to agree with Dylan)."""
    if viewer is None:
        viewer = s.window.responder if s.window else s.active
    label = lambda uid: card_label(s, uid, viewer)
    name = lambda uid: s.find(uid).data.name

    def stats(uid):
        d = s.find(uid).data
        return f"Level {d.level}, ATK {d.atk} / DEF {d.defense}"

    def tributing():
        return " by tributing " + " and ".join(label(t) for t in m.tributes)

    targeting = (" targeting " + " and ".join(label(t) for t in m.targets)) if m.targets else ""

    match m.type:
        case MT.NORMAL_SUMMON:
            return f"Normal Summon {name(m.card)} ({stats(m.card)}) in attack position"
        case MT.TRIBUTE_SUMMON:
            return f"Tribute Summon {name(m.card)} ({stats(m.card)}){tributing()}"
        case MT.SET_MONSTER:
            return (f"Set {name(m.card)} ({stats(m.card)}) face-down in defense position"
                    + (tributing() if m.tributes else ""))
        case MT.SET_ST:
            return f"Set {name(m.card)} face-down in your Spell & Trap Zone"
        case MT.ACTIVATE:
            return f"Activate {name(m.card)}{targeting}"
        case MT.FLIP_SUMMON:
            return f"Flip Summon {label(m.card)} to face-up attack position"
        case MT.CHANGE_POS:
            to = "defense" if s.find(m.card).pos == Pos.ATK else "attack"
            return f"Change {label(m.card)} to {to} position"
        case MT.ATTACK:
            return f"Attack {label(m.targets[0])} with {label(m.card)}"
        case MT.DIRECT_ATTACK:
            return f"Attack the opponent directly with {label(m.card)}"
        case MT.RESPOND:
            return f"Activate your face-down trap {name(m.card)} in response{targeting}"
        case MT.PASS:
            return "Do not activate a trap"
        case MT.NEXT_PHASE:
            return f"Go to {PHASE_NAMES[next_phase_of(s)]}"
        case MT.END_TURN:
            return "End your turn"
