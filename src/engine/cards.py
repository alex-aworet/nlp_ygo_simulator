"""Card data for the game engine (F1).

Holds the card classification (scripted / vanilla / removed), the CardData
type the engine works with, and load_deck() to read a playable deck file.
See data/decks/effects.md for the reasoning behind each choice.
"""
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

DECK_SIZE = 40
MAX_COPIES = 3

# Cards whose effect is coded in the engine (src/engine/effects.py, F6).
SCRIPTED = frozenset({
    "Dark Hole",
    "Monster Reborn",
    "Trap Hole",
    "Fissure",
    "Dian Keto the Cure Master",
    "Just Desserts",
    "Reinforcements",
    "Waboku",
    "Castle Walls",
    "Man-Eater Bug",
    "Trap Master",
    "De-Spell",
    "Remove Trap",
    "Mystical Space Typhoon",
    "Giant Trunade",
    "Two-Pronged Attack",
})

# Effect monsters played as vanilla: their effect is ignored, their stats are kept.
VANILLA = frozenset({
    "Wall of Illusion",
    "Mysterious Puppeteer",
    "The Wicked Worm Beast",
    "Night Assailant",
    "Lord of D.",
    "Kaibaman",
})

# Spells and traps taken out of the decks, with the reason.
# Each one is replaced by a copy of a monster already in the same deck.
REMOVED = {
    "Book of Secret Arts": "equip spell: needs a lasting ATK/DEF modifier tied to the equipped monster",
    "Sword of Dark Destruction": "equip spell: needs a lasting ATK/DEF modifier tied to the equipped monster",
    "Dark Energy": "equip spell: needs a lasting ATK/DEF modifier tied to the equipped monster",
    "Yami": "field spell: needs a continuous modifier based on monster type",
    "Sogen": "field spell: needs a continuous modifier based on monster type",
    "Card Destruction": "discards and redraws whole hands: low value, complex for the agent to evaluate",
    "Soul Exchange": "tributes an opponent's monster and skips the Battle Phase: special-case rules",
    "Reverse Trap": "inverts every ATK/DEF change this turn: depends on modifier ordering",
    "Dragon Capture Jar": "continuous trap: forces and locks Dragon monsters in defense",
    "The Flute of Summoning Dragon": "needs Lord of D. on the field, whose effect is not scripted",
}


class Kind(str, Enum):
    MONSTER = "monster"
    SPELL = "spell"
    TRAP = "trap"


@dataclass(frozen=True)
class CardData:
    id: int
    name: str
    kind: Kind
    level: int = 0
    atk: int = 0
    defense: int = 0
    text: str = ""
    effect: str | None = None  # key in the effect registry, None = vanilla


def kind_of(raw_type: str) -> Kind:
    """Map the YGOPRODeck "type" field (e.g. "Flip Effect Monster") to a Kind."""
    if "Spell" in raw_type:
        return Kind.SPELL
    if "Trap" in raw_type:
        return Kind.TRAP
    return Kind.MONSTER


def to_card_data(c: dict, scripted: frozenset[str] = SCRIPTED) -> CardData:
    """Convert one YGOPRODeck card dict into CardData."""
    return CardData(
        id=int(c["id"]),
        name=c["name"],
        kind=kind_of(c["type"]),
        level=c.get("level") or 0,
        atk=c.get("atk") or 0,
        defense=c.get("def") or 0,
        text=c.get("desc", ""),
        effect=c["name"] if c["name"] in scripted else None,
    )


def load_deck(path: Path | str, scripted: frozenset[str] = SCRIPTED) -> list[CardData]:
    """Load a deck file written by build_decks.py or adapt_decks.py."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [to_card_data(c, scripted) for c in raw]
