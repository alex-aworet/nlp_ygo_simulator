"""Scripted card effects.

F4 provides the base class and the registry so legal_moves() can ask each card
for its targets. F6 adds one Effect subclass per card listed in cards.SCRIPTED.
A card with no registered effect can only be Set (its effect is not playable).
"""
from .state import GameState, Window

EFFECTS: dict[str, "Effect"] = {}


def register(name: str):
    """Class decorator: @register("Dark Hole") adds an instance to EFFECTS."""
    def deco(cls):
        EFFECTS[name] = cls()
        return cls
    return deco


class Effect:
    # For traps: "summon", "attack" or "any" (both windows). None for spells and flip monsters.
    window: str | None = None

    def target_options(self, s: GameState, card) -> list[tuple[int, ...]]:
        """Every legal choice of targets, one tuple of uids each.
        [()] means "activatable, no target"; [] means "cannot be activated now"."""
        return [()]

    def can_respond(self, s: GameState, card, window: Window) -> bool:
        """Traps only: can this Set trap be activated in this response window?"""
        return False

    def resolve(self, eng, card, targets: tuple[int, ...]):
        raise NotImplementedError
