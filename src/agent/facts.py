"""Agent v3: what a Main Phase move or a trap does, written after the move as v2 does for an attack.

The calculator of agent v2 (outcomes.py) covers the attacks only. In the Main Phases the model hardly
compares the moves: with several monsters to summon or Set, it takes the first of the list 91 % of the
time (docs/agent.md, 9.10). Here each Main Phase move ends with what it does by the rules:
- a monster in attack position: whether a monster can destroy it, and what it can attack this turn;
- a monster in defense position: the same, and that it does not attack;
- a spell: what it destroys, brings back or gives (R-EFF-01 to 08);
- a trap: when it can be used;
- a phase move: who can attack, and what the player gives up (its Normal Summon, its defense).

In a response window, each answer (a trap, or none) ends with what follows (R-EFF-09 to 14):
- to an attack: the result of the battle after this answer, in the words of agent v2;
- to a summon: what the trap destroys or changes, and whether the player has a monster that can destroy
  the new one in battle.

Everything comes from the view and the rules. It is a description of the move, not advice: nothing says
which move is better. `deck` is the name of the opponent's deck, as in outcomes.py.

The same results tell which moves bring nothing (is_useless): the option `useful` does not offer them.
"""
from .outcomes import SET_LEVEL, hidden_monsters, in_words, waboku_played

PLAYS = {"normal_summon", "tribute_summon", "set_monster"}       # one of these per turn (R-SUM-01)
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
    """Whether a monster whose ATK (in attack position) or DEF (in defense) is `value` can be destroyed
    in battle, with the verdict first, as the results of agent v2.
    Two equal ATK destroy each other (R-BAT-06); an ATK equal to the DEF destroys nothing (R-BAT-07)."""
    foes = _foes(view)
    if not foes:
        return "it is safe for now: the opponent has no face-up monster"
    if foes[0]["atk"] > value or (attack and foes[0]["atk"] == value):
        return f"it is in danger: the opponent's {foes[0]['name']} (ATK {foes[0]['atk']}) can destroy it"
    return "it is safe for now: no face-up monster of the opponent can destroy it"


def _fights(view: dict, atk: int, deck: str | None) -> str:
    """What a monster in attack position can do this turn."""
    if not _battle_left(view):
        return "it cannot attack this turn"
    if not _cards(view["opponent"]["monsters"]):
        return f"it can attack directly this turn, for {atk} LP"
    beaten = [c for c in _foes(view) if atk > (c["atk"] if c["position"] == "attack" else c["defense"])]
    if beaten and not waboku_played(view):
        return f"it can destroy the opponent's {beaten[0]['name']} this turn"
    hidden = len(_foes(view)) < len(_cards(view["opponent"]["monsters"]))
    there = hidden_monsters(view, deck) if hidden and deck else []
    if there:
        return (f"it can attack a face-down monster this turn and destroys {sum(d < atk for d in there)} "
                f"of the {len(there)} that may be hidden there")
    if hidden:
        return "it can attack a face-down monster this turn"
    even = [c for c in _foes(view) if c["position"] == "attack" and c["atk"] == atk]
    if even and not waboku_played(view):
        return f"it can only destroy the opponent's {even[0]['name']} together with itself this turn"
    return "it can destroy no monster of the opponent this turn"


def _in_attack(view: dict, atk: int, deck: str | None) -> str:
    return f"{_danger(view, atk, True)}; {_fights(view, atk, deck)}"


def _in_defense(view: dict, defense: int) -> str:
    return f"{_danger(view, defense, False)}; it cannot attack this turn"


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


def _stop(view: dict, kind: str, playable: bool) -> str:
    """A phase move, from a Main Phase. `playable`: a monster of the hand can still be played this turn."""
    n = _attackers(view)
    if kind == "next_phase":                               # from Main Phase 1 only
        if view["turn"] == 1:
            return "nothing happens, there is no Battle Phase on the first turn"
        return (f"{n} of your monsters can attack" if n else "you have no monster that can attack") \
            + ("; a monster you play after that cannot attack this turn" if playable else "")
    parts, foes = [], _foes(view)
    if foes and not _cards(view["you"]["monsters"]):
        parts.append(f"you are in danger: you have no monster and the opponent's {foes[0]['name']} "
                     f"(ATK {foes[0]['atk']}) can attack you directly")
    if playable:
        parts.append("you give up your Normal Summon of this turn")
    if n and _battle_left(view):
        parts.append(f"{n} of your monsters could attack and will not")
    return "; ".join(parts) or "the opponent plays"


# --------------------------------------------------------------------- the answers in a response window
BONUS = {"Reinforcements": "atk", "Castle Walls": "defense"}                               # R-EFF-11, 12


def _window_cards(view: dict) -> tuple[dict, dict | None]:
    """The monster that opened the window, and the player's monster it attacks (None: no attack, or a
    direct one)."""
    cards = {c["uid"]: c for side in ("you", "opponent") for c in _cards(view[side]["monsters"])}
    return cards[view["window"]["source"]], cards.get(view["window"]["target"])


def _assault(view: dict, bonus: dict | None = None, waboku: bool = False) -> dict:
    """The result of the attack that was just declared, for the player who is attacked, in the form of
    outcomes.battle_result. `bonus`: {uid: (added ATK, added DEF)}."""
    a, d = _window_cards(view)
    more = lambda c, stat: (bonus or {}).get(c["uid"], (0, 0))[stat]
    r = {"known": True, "opp_destroyed": False, "own_destroyed": False, "dealt": 0, "taken": 0}
    atk = a["atk"] + more(a, 0)
    if d is None:                                                                # R-BAT-05
        r["taken"] = atk
    elif d["position"] == "attack":                                              # R-BAT-06
        mine = d["atk"] + more(d, 0)
        r.update(own_destroyed=atk >= mine, opp_destroyed=atk <= mine,
                 taken=max(0, atk - mine), dealt=max(0, mine - atk))
    else:                                                                        # R-BAT-07
        mine = d["defense"] + more(d, 1)
        r.update(own_destroyed=atk > mine, dealt=max(0, mine - atk))
    if waboku or waboku_played(view, "You"):                                   # R-EFF-13
        r.update(own_destroyed=False, taken=0)
    return r


def _battle(view: dict, r: dict) -> str:
    a, d = _window_cards(view)
    if d is not None and d["name"] == BUG and d["position"].startswith("face-down"):
        return f"your {BUG} is flipped face-up and its effect {FLIP[BUG]}"       # before the battle
    return in_words(view, r, d and d["name"], a["name"], True)


def _stronger(view: dict, atk: int) -> dict | None:
    """The strongest monster of the player that destroys, in battle, a monster in attack position with
    this ATK: on the field first, then in the hand if it needs no Tribute."""
    you = view["you"]
    hand = [c for c in you["hand"] if c["kind"] == "monster" and c["level"] <= SET_LEVEL]
    for group in (_cards(you["monsters"]), hand):
        best = max(group, key=lambda c: c["atk"], default=None)
        if best and best["atk"] > atk:
            return best
    return None


def _answer(view: dict, move: dict) -> str | None:
    """What follows an answer in a response window: a trap, or none ("pass")."""
    name, attack = move["card_name"], view["window"]["event"] == "attack"
    source, target = _window_cards(view)
    theirs = _cards(view["opponent"]["monsters"])
    before = _battle(view, _assault(view)) if attack else ""
    beaten = _stronger(view, source["atk"])
    by = f"your {beaten['name']} (ATK {beaten['atk']})" if beaten else "none of your monsters"
    if move["type"] == "pass":
        return before or (f"the opponent's {source['name']} (ATK {source['atk']}) stays on the field; "
                          f"{by} can destroy it in battle")
    if name == "Trap Hole":
        return f"it destroys the opponent's {source['name']} (ATK {source['atk']}), which {by} can destroy in battle"
    if name == "Just Desserts":
        lost = 500 * len(theirs)
        won = ", so you win the duel" if lost >= view["opponent"]["lp"] else ""
        return f"the opponent loses {lost} LP{won}" + (f"; it does not change this battle: {before}" if attack else "")
    if name == "Two-Pronged Attack":
        gone = {c["uid"] for c in move["target_cards"]}
        text = "it destroys 2 of your monsters and 1 of the opponent's"
        if not attack:
            return text
        return f"{text}; " + ("the attack stops" if gone & {view["window"]["source"], view["window"]["target"]} else before)
    if name == "Waboku":
        after = _assault(view, waboku=True)
        if after == _assault(view):
            return f"it does not change this battle: {before}"
        return "your monsters are not destroyed by battle and you lose no LP in battle this turn"
    if name in BONUS:
        uid, stat = move["targets"][0], BONUS[name]
        what = "ATK" if stat == "atk" else "DEF"
        if attack:
            after = _assault(view, {uid: (500, 0) if stat == "atk" else (0, 500)})
            return _battle(view, after) if after != _assault(view) else f"it does not change this battle: {before}"
        if uid in {c["uid"] for c in theirs}:
            return f"the opponent's monster has 500 more {what} until the end of the turn"
        return f"there is no battle now, and the 500 more {what} end with this turn"
    return None


def fact(view: dict, move: dict, deck: str | None = None, playable: bool = False) -> str | None:
    """What a Main Phase move or an answer in a response window does, in one sentence without its full
    stop; None for a move of the Battle Phase. `playable`: a monster of the hand can be played."""
    if view.get("window"):
        return _answer(view, move)
    if view["phase"] not in ("main1", "main2"):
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
    return _stop(view, kind, playable) if kind in ("next_phase", "end_turn") else None


def _costs_less(view: dict, other: dict, move: dict) -> bool:
    """True if `other` is the same play as `move` for a smaller Tribute (R-SUM-02): one monster differs, and
    it is weaker in ATK and in DEF. A monster whose flip effect is still to come does not count as weaker,
    nor does one that can attack when the stronger one, in defense, does not."""
    if (other["type"], other["card"]) != (move["type"], move["card"]):
        return False
    mine = {c["uid"]: c for c in _cards(view["you"]["monsters"])}
    less, more = set(other["tributes"]) - set(move["tributes"]), set(move["tributes"]) - set(other["tributes"])
    if len(less) != 1:
        return False
    weak, strong = mine[less.pop()], mine[more.pop()]
    stats = [(c["atk"], c["defense"]) for c in (weak, strong)]
    return (stats[0] != stats[1] and all(a <= b for a, b in zip(*stats))
            and not (weak["name"] in FLIP and weak["position"].startswith("face-down"))
            and not (weak["position"] == "attack" != strong["position"]))


def is_useless(view: dict, move: dict, moves: list[dict]) -> bool:
    """True for a move that brings its player nothing, or that helps the opponent (option `useful`):
    - Reinforcements or Castle Walls, unless it changes the battle of the window in the player's favour: the
      trap can wait for a battle that it changes (R-EFF-11, 12);
    - a spell that takes nothing from the opponent: De-Spell or Mystical Space Typhoon on a card of one's own,
      Dark Hole or Giant Trunade when the opponent has no card for it (R-EFF-01, 05, 07, 08);
    - a Tribute, when a weaker monster would do for the same play. `moves`: all the legal moves."""
    name, target = move["card_name"], (move["targets"] or [None])[0]
    you, opp = view["you"], view["opponent"]
    if view.get("window"):
        if name not in BONUS:
            return False
        more = {target: (500, 0) if BONUS[name] == "atk" else (0, 500)}
        return (view["window"]["event"] != "attack" or target in {c["uid"] for c in _cards(opp["monsters"])}
                or _assault(view, more) == _assault(view))
    if move["type"] == "activate":
        if name in ("Dark Hole", "Giant Trunade"):
            return not _cards(opp["monsters" if name == "Dark Hole" else "spells_traps"])
        return target in {c["uid"] for c in _cards(you["spells_traps"])}
    return bool(move["tributes"]) and any(_costs_less(view, other, move) for other in moves)


def with_facts(view: dict, moves: list[dict], deck: str | None = None) -> list[dict]:
    """The moves, each description followed by what the move does (copies)."""
    out, playable = [], any(m["type"] in PLAYS for m in moves)
    for m in moves:
        text = fact(view, m, deck, playable)
        out.append(m if text is None else {**m, "description": f"{m['description']}. Result: {text}."})
    return out
