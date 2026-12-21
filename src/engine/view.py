"""What one player sees (F7): the contract with the agent. See docs/engine_contract.md.

Everything here is built from one player's side of the table:
- the opponent's hand, both decks and the opponent's face-down cards are hidden;
- a response window is only shown to the player who can respond;
- card effect texts are NOT included: the agent must call check_card / check_rules.
Every value is JSON-serialisable.
"""
import re

from .cards import Kind
from .moves import MT, card_label, describe
from .state import Phase, Pos

LOG_SIZE = 30            # number of past events sent to the agent (decision D)

PHASE_NAMES = {Phase.DRAW: "Draw Phase", Phase.MAIN1: "Main Phase 1", Phase.BATTLE: "Battle Phase",
               Phase.MAIN2: "Main Phase 2", Phase.END: "End Phase"}
_POS = {Pos.ATK: "attack", Pos.DEF: "defense", Pos.SET: "face-down defense"}


def card_view(c, hidden: bool = False) -> dict | None:
    if c is None:
        return None
    if hidden:
        return {"uid": c.uid, "face_down": True}
    d = {"uid": c.uid, "name": c.data.name, "kind": c.data.kind.value}
    if c.data.kind == Kind.MONSTER:
        d.update(level=c.data.level, atk=c.atk, defense=c.defense)
    if c.pos is not None:
        d["position"] = "face-down" if c.pos == Pos.SET and c.data.kind != Kind.MONSTER \
            else _POS[c.pos]
    return d


def _for_viewer(text: str, viewer: int) -> str:
    """Rewrite 'Player 0 / player 0's' from the viewer's side: 'You', 'your', 'the opponent'."""
    me, opp = viewer, 1 - viewer
    text = re.sub(rf"\b[Pp]layer {me}'s\b", "your", text)
    text = re.sub(rf"\b[Pp]layer {opp}'s\b", "the opponent's", text)
    text = re.sub(rf"^Player {me}\b", "You", text)
    text = re.sub(rf"^Player {opp}\b", "The opponent", text)
    text = re.sub(rf"\b[Pp]layer {me}\b", "you", text)
    text = re.sub(rf"\b[Pp]layer {opp}\b", "the opponent", text)
    return text[0].upper() + text[1:]


def log_line(e: dict, viewer: int) -> str | None:
    """One log entry as a sentence for `viewer`, or None if it is not worth sending."""
    who = "You" if e["player"] == viewer else "The opponent"
    match e["kind"]:
        case "game_start":
            return "The duel starts: " + ("you go first" if e["first"] == viewer else "the opponent goes first")
        case "phase" | "tribute":
            return None              # phase changes are noise; a tribute is already in the summon line
        case "draw":
            return f"{who} drew a card"
        case "discard":
            return f"{who} discarded {e['card']} (hand limit)"
        case "game_over":
            return ("You won" if e["winner"] == viewer else "You lost") + f" ({e['reason']})"
    if "text" in e:
        return _for_viewer(e["text"], viewer)
    return None


def window_view(eng, viewer: int) -> dict | None:
    s = eng.s
    w = s.window
    if w is None or w.responder != viewer:
        return None
    source = card_label(s, w.source_uid, viewer)
    if w.event == "summon":
        text = f"The opponent just summoned {source}"
    elif w.target_uid is None:
        text = f"The opponent declared a direct attack with {source}"
    else:
        text = f"The opponent declared an attack on {card_label(s, w.target_uid, viewer)} with {source}"
    return {"event": w.event, "source": w.source_uid, "target": w.target_uid,
            "description": text + ". You may activate one Set trap or pass."}


def view(eng, player: int, log_size: int = LOG_SIZE) -> dict:
    s = eng.s
    me, opp = s.players[player], s.players[1 - player]
    lines, turn = [], 0
    for e in s.log:
        if e["turn"] != turn and e["kind"] != "game_start":
            turn = e["turn"]
            whose = "your" if e["player"] == player else "the opponent's"
            lines.append(f"--- Turn {turn}: {whose} turn ---")
        line = log_line(e, player)
        if line is not None:
            lines.append(line)
    return {
        "you_are": player,
        "turn": s.turn,
        "phase": s.phase.value,
        "phase_name": PHASE_NAMES[s.phase],
        "your_turn": s.active == player,
        "window": window_view(eng, player),
        "you": {
            "lp": me.lp, "deck_size": len(me.deck),
            "normal_summon_used": me.normal_summon_used if s.active == player else None,
            "hand": [card_view(c) for c in me.hand],
            "monsters": [card_view(c) for c in me.monsters],
            "spells_traps": [card_view(c) for c in me.spells],
            "graveyard": [c.data.name for c in me.graveyard],
        },
        "opponent": {
            "lp": opp.lp, "deck_size": len(opp.deck), "hand_size": len(opp.hand),
            "monsters": [card_view(c, hidden=c is not None and c.pos == Pos.SET) for c in opp.monsters],
            "spells_traps": [card_view(c, hidden=c is not None and c.pos == Pos.SET) for c in opp.spells],
            "graveyard": [c.data.name for c in opp.graveyard],
        },
        "log": lines[-log_size:] if log_size else [],
        "winner": s.winner,
    }


def target_view(s, uid: int, viewer: int) -> dict:
    """A targeted card as `viewer` sees it: an opponent's face-down card stays hidden.
    Graveyard cards are public, so their name and stats are shown."""
    c = s.find(uid)
    return card_view(c, hidden=c.controller != viewer and c.pos == Pos.SET)


def move_dicts(eng, player: int) -> list[dict]:
    """The legal moves for `player`, as dicts. Empty if it is not this player's decision."""
    s = eng.s
    if s.winner is not None or eng.decider() != player:
        return []
    out = []
    for i, m in enumerate(eng.legal_moves()):
        c = s.find(m.card) if m.card is not None else None
        d = {"index": i, "type": m.type.value, "description": describe(m, s, viewer=player),
             "card": m.card, "card_name": c.data.name if c is not None else None,
             "targets": list(m.targets),
             "target_cards": [target_view(s, t, player) for t in m.targets],
             "tributes": list(m.tributes),
             "atk": c.atk if c is not None and c.data.kind == Kind.MONSTER else None,
             "target_value": None}
        if m.type == MT.ATTACK:
            t = s.find(m.targets[0])
            d["target_value"] = None if t.pos == Pos.SET else (t.atk if t.pos == Pos.ATK else t.defense)
        elif m.type == MT.DIRECT_ATTACK:
            d["target_value"] = 0
        out.append(d)
    return out
