"""Battle resolution (F5). Rules references (R-...) point to data/rules/RULES.md."""
from .state import Pos


def resolve_attack(eng, attacker_uid: int, target_uid: int | None):
    """Resolve a declared attack, after its response window (if any) has closed."""
    s = eng.s
    a = s.find_on_field(attacker_uid)
    if a is None or a.pos != Pos.ATK:
        eng._log("attack_stopped", text="The attack stops: the attacking monster left the field")
        return
    defender = 1 - a.controller

    if target_uid is None:                                         # R-BAT-05
        eng.damage(defender, a.atk, battle=True)
        return

    d = s.find_on_field(target_uid)
    if d is None:                                                  # R-BAT-03: no replay
        eng._log("attack_lost", text="The attack is lost: its target left the field")
        return

    if d.pos == Pos.SET:                                           # R-BAT-04
        eng.flip_face_up(d, Pos.DEF)                               # flip effect resolves now
        if s.winner is not None or s.find_on_field(a.uid) is None or s.find_on_field(d.uid) is None:
            return

    if d.pos == Pos.ATK:                                           # R-BAT-06
        if a.atk > d.atk:
            eng.destroy(d, by_battle=True)
            eng.damage(d.controller, a.atk - d.atk, battle=True)
        elif a.atk == d.atk:
            eng.destroy(a, by_battle=True)
            eng.destroy(d, by_battle=True)
        else:
            eng.destroy(a, by_battle=True)
            eng.damage(a.controller, d.atk - a.atk, battle=True)
    else:                                                          # R-BAT-07
        if a.atk > d.defense:
            eng.destroy(d, by_battle=True)
        elif a.atk < d.defense:
            eng.damage(a.controller, d.defense - a.atk, battle=True)
