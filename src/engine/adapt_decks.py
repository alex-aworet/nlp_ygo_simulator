"""Make the starter decks playable (F1).

Reads the original decklists written by build_decks.py (data/decks/<name>.json),
removes the cards listed in cards.REMOVED and replaces each one with a copy of a
monster already in the same deck, picked at random (seeded) while respecting the
3-copies limit. Writes data/decks/<name>_playable.json, the files the engine loads.

Usage:
    python -m src.engine.adapt_decks --seed 42
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from src.engine.cards import DECK_SIZE, MAX_COPIES, REMOVED, Kind, kind_of

DECKS_DIR = Path("data/decks")
DECK_NAMES = ("yugi", "kaiba")


def adapt_deck(deck: list[dict], rng: random.Random,
               removed=REMOVED, max_copies: int = MAX_COPIES):
    """Return (playable_deck, removed_names, added_names)."""
    kept = [c for c in deck if c["name"] not in removed]
    dropped = [c["name"] for c in deck if c["name"] in removed]

    counts = Counter(c["name"] for c in kept)
    # Unique monsters, in deck order so the seeded choice is reproducible.
    monsters = list({c["name"]: c for c in kept if kind_of(c["type"]) == Kind.MONSTER}.values())

    added = []
    for _ in dropped:
        candidates = [m for m in monsters if counts[m["name"]] < max_copies]
        if not candidates:
            raise ValueError("No monster left under the copy limit to replace a removed card")
        pick = rng.choice(candidates)
        kept.append(pick)
        counts[pick["name"]] += 1
        added.append(pick["name"])
    return kept, dropped, added


def main(seed: int):
    for name in DECK_NAMES:
        deck = json.loads((DECKS_DIR / f"{name}.json").read_text(encoding="utf-8"))
        # One RNG per deck, so changing one deck never changes the other's picks.
        rng = random.Random(f"{seed}-{name}")
        playable, dropped, added = adapt_deck(deck, rng)

        counts = Counter(c["name"] for c in playable)
        assert len(playable) == DECK_SIZE, f"{name}: {len(playable)} cards"
        assert max(counts.values()) <= MAX_COPIES, f"{name}: more than {MAX_COPIES} copies"

        out = DECKS_DIR / f"{name}_playable.json"
        out.write_text(json.dumps(playable, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"\n{name}: {len(dropped)} removed -> {out}")
        print("| Removed | Replaced by |\n|---|---|")
        for d, a in zip(dropped, added):
            print(f"| {d} | {a} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args().seed)
