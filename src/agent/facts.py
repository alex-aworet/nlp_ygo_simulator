"""Agent v3: what a Main Phase move does, written after the move as v2 does for an attack.

The calculator of agent v2 (outcomes.py) covers the attacks only. In the Main Phases the model reads the
names and the numbers and compares nothing: in 95 % of its summons it takes the first monster of the
list (docs/agent.md, 9.10). Here each Main Phase move ends with what it does by the rules:
- a monster in attack position: what it can attack this turn, and which monster can destroy it;
- a monster in defense position: that it does not attack, and which monster can destroy it;
- a spell: what it destroys, brings back or gives (R-EFF-01 to 08);
- a trap, a phase move: when it can be used, who can still attack.

Everything comes from the view and the rules. It is a description of the move, not advice: nothing says
which move is better. `deck` is the name of the opponent's deck, as in outcomes.py.
"""
from .outcomes import hidden_monsters, opponent_waboku

BUG, TRAP_MASTER = "Man-Eater Bug", "Trap Master"
FLIP = {BUG: "destroys the opponent's strongest monster",                                 # R-EFF-15
        TRAP_MASTER: "destroys a face-down Trap of the opponent, if there is one"}        # R-EFF-16


def _cards(zones: list) -> list[dict]:
    return [c for c in zones if c is not None]


def _foes(view: dict) -> list[dict]:
    """The opponent's face-up monsters, the strongest first."""
    up = [c for c in _cards(view["opponent"]["monsters"]) if not c.get("face_down")]
    return sorted(up, key=lambda c: -c["atk"])


def _battle_left(view: dict) -> bool:
    """True if the player still has a Battle Phase this turn (none on the first turn, R-TRN-04)."""
    return view["phase"] == "main1" and view["turn"] > 1


def _attackers(view: dict) -> int:
    return sum(c["position"] == "attack" for c in _cards(view["you"]["monsters"]))


def _danger(view: dict, value: int, attack: bool) -> str:
    """Who can destroy a monster whose ATK (in attack position) or DEF (in defense) is `value`.
    Two equal ATK destroy each other (R-BAT-06); an ATK equal to the DEF destroys nothing (R-BAT-07)."""
    foes = _foes(view)
    if not foes:
        return ""
    if foes[0]["atk"] > value or (attack and foes[0]["atk"] == value):
        return f"; the opponent's {foes[0]['name']} (ATK {foes[0]['atk']}) can destroy it"
    return "; no face-up monster of the opponent can destroy it"


def _fights(view: dict, atk: int, deck: str | None) -> str:
    """What a monster in attack position can do this turn."""
    if not _battle_left(view):
        return "it cannot attack this turn"
    if not _cards(view["opponent"]["monsters"]):
        return f"it can attack directly this turn, for {atk} LP"
    beaten = [c for c in _foes(view) if atk > (c["atk"] if c["position"] == "attack" else c["defense"])]
    if beaten and not opponent_waboku(view):
        return f"it can destroy the opponent's {beaten[0]['name']} this turn"
    hidden = len(_foes(view)) < len(_cards(view["opponent"]["monsters"]))
    there = hidden_monsters(view, deck) if hidden and deck else []
    if there:
        return (f"it can attack a face-down monster this turn and destroys {sum(d < atk for d in there)} "
                f"of the {len(there)} that may be hidden there")
    if hidden:
        return "it can attack a face-down monster this turn"
    even = [c for c in _foes(view) if c["position"] == "attack" and c["atk"] == atk]
    if even and not opponent_waboku(view):
        return f"it can only destroy the opponent's {even[0]['name']} together with itself this turn"
    return "it can destroy no monster of the opponent this turn"


def _in_attack(view: dict, atk: int, deck: str | None) -> str:
    return _fights(view, atk, deck) + _danger(view, atk, True)


def _in_defense(view: dict, defense: int) -> str:
    return "it cannot attack this turn" + _danger(view, defense, False)


def _spell(view: dict, move: dict, deck: str | None) -> str | None:
    name, target = move["card_name"], (move["target_cards"] or [None])[0]
    mine, theirs = (_cards(view[side]["monsters"]) for side in ("you", "opponent"))
    own = {c["uid"]: c for c in _cards(view["you"]["spells_traps"])}
    card = own.get(move["targets"][0]) if move["targets"] else None      # one of the player's own cards
    if name == "Dark Hole":
        return f"it destroys {len(theirs)} of the opponent's monsters and {len(mine)} of yours"
    if name == "Fissure":
        weakest = min(_foes(view), key=lambda c: c["atk"])
        return f"it destroys the opponent's {weakest['name']} (ATK {weakest['atk']})"
    if name == "Monster Reborn":
        return f"you get {target['name']} in attack position; {_in_attack(view, target['atk'], deck)}"
    if name == "Dian Keto the Cure Master":
        return "you gain 1000 LP"
    if name in ("De-Spell", "Remove Trap"):
        kind = "spell" if name == "De-Spell" else "trap"
        if card:
            return (f"it destroys your own {card['name']}" if card["kind"] == kind
                    else f"nothing, your own {card['name']} is not a {kind.capitalize()}")
        return f"the opponent's face-down card is destroyed if it is a {kind.capitalize()}"
    if name == "Mystical Space Typhoon":
        return f"it destroys your own {card['name']}" if card else "the opponent's face-down card is destroyed"
    if name == "Giant Trunade":
        gone = len([c for c in own if c != move["card"]])
        return (f"{len(_cards(view['opponent']['spells_traps']))} face-down cards of the opponent and "
                f"{gone} of yours go back to the hand")
    return None


def fact(view: dict, move: dict, deck: str | None = None) -> str | None:
    """What a Main Phase move does, in one sentence without its full stop; None for another move."""
    if view.get("window") or view["phase"] not in ("main1", "main2"):
        return None
    kind, name = move["type"], move["card_name"]
    you = view["you"]
    card = next((c for c in you["hand"] + _cards(you["monsters"]) + _cards(you["spells_traps"])
                 if c["uid"] == move["card"]), None)
    if kind in ("normal_summon", "tribute_summon"):
        return _in_attack(view, move["atk"], deck)
    if kind == "flip_summon":
        if name == BUG and _cards(view["opponent"]["monsters"]):
            return f"its effect {FLIP[name]}"                # what it can attack then is not known
        flip = f"its effect {FLIP[name]}; " \
            if name == TRAP_MASTER and _cards(view["opponent"]["spells_traps"]) else ""
        return flip + _in_attack(view, move["atk"], deck)
    if kind == "set_monster":
        if name == BUG:                       # an attacker is destroyed before the battle (R-BAT-04)
            return f"it cannot attack this turn; if it is attacked, its effect {FLIP[name]}"
        flip = f"; if it is attacked, its effect {FLIP[name]}" if name in FLIP else ""
        return _in_defense(view, card["defense"]) + flip
    if kind == "change_position":
        to_defense = card["position"] == "attack"
        return _in_defense(view, card["defense"]) if to_defense else _in_attack(view, card["atk"], deck)
    if kind == "activate":
        return _spell(view, move, deck)
    if kind == "set_spell_trap":
        return ("you can activate it from the opponent's next turn" if card["kind"] == "trap"
                else "a Spell does nothing while it is face-down")
    n = _attackers(view)
    if kind == "next_phase":                               # from Main Phase 1 only
        if view["turn"] == 1:
            return "there is no Battle Phase on the first turn"
        return f"{n} of your monsters can attack" if n else "you have no monster that can attack"
    if kind == "end_turn":
        return (f"{n} of your monsters could attack and will not" if n and _battle_left(view)
                else "the opponent plays")
    return None


def with_facts(view: dict, moves: list[dict], deck: str | None = None) -> list[dict]:
    """The moves, each Main Phase move's description followed by what it does (copies)."""
    out = []
    for m in moves:
        text = fact(view, m, deck)
        out.append(m if text is None else {**m, "description": f"{m['description']}. Result: {text}."})
    return out
