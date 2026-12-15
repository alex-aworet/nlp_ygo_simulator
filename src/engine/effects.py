"""Scripted card effects (F6).

One Effect subclass per card listed in cards.SCRIPTED, registered under the card's
exact name. Effects only change the game through Engine primitives (destroy, damage,
heal, special_summon, return_to_hand, boost), so they cannot break the rules.
Behaviour follows data/rules/RULES.md, section 14 (R-EFF-xx). A card with no
registered effect can only be Set.
"""
from itertools import combinations

from .cards import Kind
from .state import GameState, Pos, Window

EFFECTS: dict[str, "Effect"] = {}


def register(name: str):
    """Class decorator: @register("Dark Hole") adds an instance to EFFECTS."""
    def deco(cls):
        EFFECTS[name] = cls()
        return cls
    return deco


class Effect:
    # Traps: the window they answer: "summon", "attack" or "any". None for spells and flip monsters.
    window: str | None = None

    def target_options(self, s: GameState, card) -> list[tuple[int, ...]]:
        """Every legal choice of targets, one tuple of uids each.
        [()] means "activatable, no target"; [] means "cannot be activated now"."""
        return [()]

    def can_respond(self, s: GameState, card, window: Window) -> bool:
        """Traps only: can this Set trap be activated in this response window?"""
        return self.window is not None and self.window in ("any", window.event)

    def resolve(self, eng, card, targets: tuple[int, ...]):
        raise NotImplementedError


# ------------------------------------------------------------------- helpers
def _opp(card) -> int:
    return 1 - card.controller


def _face_up_monsters(s: GameState, players=(0, 1)):
    return [m for p in players for m in s.players[p].field_monsters() if m.face_up]


def _set_spell_traps(s: GameState, players=(0, 1), exclude=None):
    """Face-down Spell/Trap cards (face-up ones only exist while resolving)."""
    return [c for p in players for c in s.players[p].field_spells()
            if c.pos == Pos.SET and c is not exclude]


# -------------------------------------------------------------------- spells
@register("Dark Hole")
class DarkHole(Effect):
    """R-EFF-01: destroy all monsters on the field."""
    def target_options(self, s, card):
        return [()] if any(p.field_monsters() for p in s.players) else []

    def resolve(self, eng, card, targets):
        for p in eng.s.players:
            for m in p.field_monsters():
                eng.destroy(m)


@register("Monster Reborn")
class MonsterReborn(Effect):
    """R-EFF-02: Special Summon 1 monster from either graveyard, face-up attack, no window."""
    def target_options(self, s, card):
        if s.players[card.controller].free_monster_zone() is None:
            return []
        seen, options = set(), []
        for p in (card.controller, _opp(card)):
            for c in s.players[p].graveyard:
                key = (p, c.data.name)                 # copies in one graveyard are equivalent
                if c.data.kind == Kind.MONSTER and key not in seen:
                    seen.add(key)
                    options.append((c.uid,))
        return options

    def resolve(self, eng, card, targets):
        eng.special_summon(targets[0], controller=card.controller)


@register("Fissure")
class Fissure(Effect):
    """R-EFF-03: destroy the opponent's face-up monster with the lowest ATK (first if tied)."""
    def target_options(self, s, card):
        return [()] if _face_up_monsters(s, (_opp(card),)) else []

    def resolve(self, eng, card, targets):
        monsters = _face_up_monsters(eng.s, (_opp(card),))
        if monsters:
            eng.destroy(min(monsters, key=lambda m: m.atk))


@register("Dian Keto the Cure Master")
class DianKeto(Effect):
    """R-EFF-04: gain 1000 LP."""
    def resolve(self, eng, card, targets):
        eng.heal(card.controller, 1000)


@register("De-Spell")
class DeSpell(Effect):
    """R-EFF-05: target 1 Set Spell/Trap; destroy it if it is a Spell, a Trap stays."""
    def target_options(self, s, card):
        return [(c.uid,) for c in _set_spell_traps(s, exclude=card)]

    def resolve(self, eng, card, targets):
        t = eng.s.find(targets[0])
        if t.data.kind == Kind.SPELL:
            eng.destroy(t)
        else:
            eng._log("no_effect", uid=t.uid,
                     text="The target was not a Spell, it stays face-down")


@register("Remove Trap")
class RemoveTrap(Effect):
    """R-EFF-06 (simplified): target 1 Set card of the opponent; destroy it if it is a Trap."""
    def target_options(self, s, card):
        return [(c.uid,) for c in _set_spell_traps(s, (_opp(card),))]

    def resolve(self, eng, card, targets):
        t = eng.s.find(targets[0])
        if t.data.kind == Kind.TRAP:
            eng.destroy(t)
        else:
            eng._log("no_effect", uid=t.uid,
                     text="The target was not a Trap, it stays face-down")


@register("Mystical Space Typhoon")
class MysticalSpaceTyphoon(Effect):
    """R-EFF-07: destroy 1 Spell/Trap on the field (played like a Normal Spell)."""
    def target_options(self, s, card):
        return [(c.uid,) for c in _set_spell_traps(s, exclude=card)]

    def resolve(self, eng, card, targets):
        eng.destroy(eng.s.find(targets[0]))


@register("Giant Trunade")
class GiantTrunade(Effect):
    """R-EFF-08: return all other Spells/Traps on the field to their owners' hands."""
    def resolve(self, eng, card, targets):
        for c in _set_spell_traps(eng.s, exclude=card):
            eng.return_to_hand(c)


# --------------------------------------------------------------------- traps
@register("Trap Hole")
class TrapHole(Effect):
    """R-EFF-09: destroy the monster just Normal/Tribute/Flip Summoned with 1000+ ATK."""
    window = "summon"

    def can_respond(self, s, card, window):
        m = s.find_on_field(window.source_uid)
        return window.event == "summon" and m is not None and m.atk >= 1000

    def resolve(self, eng, card, targets):
        m = eng.s.find_on_field(eng.s.window.source_uid)
        if m is not None:
            eng.destroy(m)


@register("Just Desserts")
class JustDesserts(Effect):
    """R-EFF-10: 500 effect damage per monster the opponent controls."""
    window = "any"

    def resolve(self, eng, card, targets):
        n = len(eng.s.players[_opp(card)].field_monsters())
        eng.damage(_opp(card), 500 * n, battle=False)


@register("Reinforcements")
class Reinforcements(Effect):
    """R-EFF-11: 1 face-up monster gains 500 ATK until the end of the turn."""
    window = "any"

    def target_options(self, s, card):
        return [(m.uid,) for m in _face_up_monsters(s)]

    def resolve(self, eng, card, targets):
        eng.boost(eng.s.find(targets[0]), atk=500)


@register("Castle Walls")
class CastleWalls(Effect):
    """R-EFF-12: 1 face-up monster gains 500 DEF until the end of the turn."""
    window = "any"

    def target_options(self, s, card):
        return [(m.uid,) for m in _face_up_monsters(s)]

    def resolve(self, eng, card, targets):
        eng.boost(eng.s.find(targets[0]), defense=500)


@register("Waboku")
class Waboku(Effect):
    """R-EFF-13: no battle damage and no destruction by battle for you this turn."""
    window = "attack"

    def resolve(self, eng, card, targets):
        p = eng.s.players[card.controller]
        p.no_battle_damage = p.no_battle_destroy = True
        eng._log("waboku", text=f"Player {card.controller} takes no battle damage and their "
                                "monsters cannot be destroyed by battle this turn")


@register("Two-Pronged Attack")
class TwoProngedAttack(Effect):
    """R-EFF-14: destroy 2 of your monsters and 1 of the opponent's monsters."""
    window = "any"

    def target_options(self, s, card):
        mine = [m.uid for m in s.players[card.controller].field_monsters()]
        theirs = [m.uid for m in s.players[_opp(card)].field_monsters()]
        return [pair + (o,) for pair in combinations(mine, 2) for o in theirs]

    def resolve(self, eng, card, targets):
        for uid in targets:
            m = eng.s.find_on_field(uid)
            if m is not None:
                eng.destroy(m)


# ------------------------------------------------------------- flip monsters
@register("Man-Eater Bug")
class ManEaterBug(Effect):
    """R-EFF-15 (simplified): FLIP: destroy the opponent's monster with the highest ATK."""
    def resolve(self, eng, card, targets):
        monsters = eng.s.players[_opp(card)].field_monsters()
        if monsters:
            eng.destroy(max(monsters, key=lambda m: m.atk))


@register("Trap Master")
class TrapMaster(Effect):
    """R-EFF-16 (simplified): FLIP: destroy the opponent's first Set Trap."""
    def resolve(self, eng, card, targets):
        traps = [c for c in _set_spell_traps(eng.s, (_opp(card),)) if c.data.kind == Kind.TRAP]
        if traps:
            eng.destroy(traps[0])
