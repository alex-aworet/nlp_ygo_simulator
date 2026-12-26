"""Card preprocessing pipeline for check_card retrieval.

Transforms raw YGOPRODeck JSON entries into clean, indexable documents
and structured metadata. Every cleaning step is grounded in notebooks/01_card_eda.ipynb.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

NON_PLAYABLE_TYPES = frozenset({"Skill Card", "Token"})
NON_PLAYABLE_NAMES = frozenset({"???"})

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class CardDocument:
    """Processed card ready for indexing and metadata filtering."""

    card_id: int
    name: str
    kind: str  # "monster", "spell", or "trap"
    card_type: str  # raw YGOPRODeck "type", e.g. "Effect Monster"
    race: str
    attribute: str | None
    level: int | None
    atk: int | None
    defense: int | None
    archetype: str | None
    clean_desc: str
    text: str  # full indexed document string

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def kind_of(raw_type: str) -> str:
    """Map YGOPRODeck card type to broad category (matches src/engine/cards.py)."""
    if "Spell" in raw_type:
        return "spell"
    if "Trap" in raw_type:
        return "trap"
    return "monster"


def clean_text(raw_text: str) -> str:
    """Normalize line breaks, decode HTML entities, and collapse extra whitespace."""
    text = html.unescape(raw_text or "")
    text = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return _WHITESPACE_RE.sub(" ", text).strip()


def format_indexed_document(card: dict[str, Any], clean_desc: str) -> str:
    """Build the searchable text representation of a card.

    Order follows the project plan:
    Name | Type line | Attribute | Race | Level | ATK/DEF | Cleaned effect text.
    Missing fields (e.g., ATK/DEF on Spells/Traps, DEF on Link Monsters) are omitted.
    """
    parts: list[str] = [card["name"].strip()]

    typeline = card.get("typeline")
    if isinstance(typeline, list) and typeline:
        parts.append(" / ".join(str(t) for t in typeline))
    elif card.get("type"):
        parts.append(str(card["type"]))

    if card.get("attribute"):
        parts.append(f"Attribute: {card['attribute']}")

    if card.get("race"):
        parts.append(f"Type: {card['race']}")

    if card.get("level") is not None:
        parts.append(f"Level: {int(card['level'])}")

    stats: list[str] = []
    if card.get("atk") is not None:
        stats.append(f"ATK {int(card['atk'])}")
    if card.get("def") is not None:
        stats.append(f"DEF {int(card['def'])}")
    if stats:
        parts.append(" / ".join(stats))

    if card.get("archetype"):
        parts.append(f"Archetype: {card['archetype']}")

    header = " | ".join(parts)
    return f"{header}. {clean_desc}" if clean_desc else header


def load_and_preprocess_cards(
    json_path: Path | str = "data/cards.json",
    exclude_non_playable: bool = True,
) -> list[CardDocument]:
    """Load raw YGOPRODeck JSON and return deduplicated CardDocument objects."""
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    entries = raw["data"] if isinstance(raw, dict) and "data" in raw else raw

    docs: list[CardDocument] = []
    seen_ids: set[int] = set()

    for card in entries:
        card_id = int(card["id"])
        if card_id in seen_ids:
            continue

        raw_type = str(card.get("type", ""))
        name = str(card.get("name", "")).strip()

        if exclude_non_playable and (
            raw_type in NON_PLAYABLE_TYPES or name in NON_PLAYABLE_NAMES
        ):
            continue

        seen_ids.add(card_id)
        cleaned_desc = clean_text(card.get("desc", ""))
        indexed_text = format_indexed_document(card, cleaned_desc)

        docs.append(
            CardDocument(
                card_id=card_id,
                name=name,
                kind=kind_of(raw_type),
                card_type=raw_type,
                race=str(card.get("race", "")),
                attribute=card.get("attribute"),
                level=int(card["level"]) if card.get("level") is not None else None,
                atk=int(card["atk"]) if card.get("atk") is not None else None,
                defense=int(card["def"]) if card.get("def") is not None else None,
                archetype=card.get("archetype"),
                clean_desc=cleaned_desc,
                text=indexed_text,
            )
        )

    return docs


if __name__ == "__main__":
    documents = load_and_preprocess_cards("data/cards.json")
    print(f"Preprocessed {len(documents)} playable cards.")
    for sample in documents[:3]:
        print(f"\n[{sample.card_id}] ({sample.kind}) {sample.name}")
        print(f"  {sample.text[:220]}...")