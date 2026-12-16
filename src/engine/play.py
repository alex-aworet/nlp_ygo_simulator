"""Play a duel in the terminal, to try the engine by hand.

    python -m src.engine.play                  # you play both sides (hot seat)
    python -m src.engine.play --you 0          # you play Yugi, a random player plays Kaiba
    python -m src.engine.play --you none       # watch two random players
    python -m src.engine.play --seed 7 --first 1

At each prompt, type the number of a move. Other commands: l (full log), q (quit).
The board is always shown from the point of view of the player who must choose:
the opponent's hand and face-down cards stay hidden.
"""
import argparse
import random

from .cards import load_deck
from .engine import Engine
from .moves import card_label, describe
from .state import Pos

DECKS = {"Yugi": "data/decks/yugi_playable.json", "Kaiba": "data/decks/kaiba_playable.json"}
NAMES = list(DECKS)


def zone_str(s, c, viewer):
    if c is None:
        return "-"
    if c.controller != viewer and c.pos == Pos.SET:
        return "[face-down]"
    if c.data.kind.value == "monster":
        pos = {"atk": "ATK", "def": "DEF", "set": "SET"}[c.pos.value]
        return f"{c.data.name} {c.atk}/{c.defense} ({pos})"
    return f"{c.data.name}" + (" (set)" if c.pos == Pos.SET else "")


def show_board(eng, viewer):
    s = eng.s
    me, opp = s.players[viewer], s.players[1 - viewer]
    print("\n" + "=" * 78)
    print(f"Turn {s.turn} | {s.phase.value.upper()} | "
          f"{NAMES[s.active]} is the turn player | you are {NAMES[viewer]}")
    print("-" * 78)
    print(f"OPPONENT {NAMES[1 - viewer]}: {opp.lp} LP | hand {len(opp.hand)} | deck {len(opp.deck)}")
    print("  Spells/Traps:", " | ".join(zone_str(s, c, viewer) for c in opp.spells))
    print("  Monsters:    ", " | ".join(zone_str(s, c, viewer) for c in opp.monsters))
    print("  Graveyard:   ", ", ".join(c.data.name for c in opp.graveyard) or "-")
    print("-" * 78)
    print("  Graveyard:   ", ", ".join(c.data.name for c in me.graveyard) or "-")
    print("  Monsters:    ", " | ".join(zone_str(s, c, viewer) for c in me.monsters))
    print("  Spells/Traps:", " | ".join(zone_str(s, c, viewer) for c in me.spells))
    print(f"YOU {NAMES[viewer]}: {me.lp} LP | deck {len(me.deck)}")
    print("  Hand:", ", ".join(
        f"{c.data.name}" + (f" (L{c.data.level} {c.data.atk}/{c.data.defense})"
                            if c.data.kind.value == "monster" else f" ({c.data.kind.value})")
        for c in me.hand) or "-")
    if s.window:
        what = "summoned" if s.window.event == "summon" else "attacked with"
        print(f"\n>>> RESPONSE WINDOW: your opponent {what} "
              f"{card_label(s, s.window.source_uid, viewer)}")


def print_new_log(eng, start):
    for e in eng.s.log[start:]:
        if "text" in e:
            text = e["text"]
            for i, n in enumerate(NAMES):
                text = text.replace(f"Player {i}", n).replace(f"player {i}", n)
            print("  ·", text)
        elif e["kind"] == "draw":
            print(f"  · {NAMES[e['player']]} drew a card")
        elif e["kind"] == "discard":
            print(f"  · {NAMES[e['player']]} discarded {e['card']} (hand limit)")
    return len(eng.s.log)


def main():
    ap = argparse.ArgumentParser(description="Play a duel in the terminal.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--first", type=int, choices=[0, 1], default=0)
    ap.add_argument("--you", choices=["0", "1", "both", "none"], default="both",
                    help="0 = Yugi, 1 = Kaiba; the other seats play random moves")
    a = ap.parse_args()

    humans = {"0": {0}, "1": {1}, "both": {0, 1}, "none": set()}[a.you]
    rng = random.Random(a.seed)
    eng = Engine(load_deck(DECKS["Yugi"]), load_deck(DECKS["Kaiba"]), seed=a.seed, first=a.first)
    seen = 0

    while eng.s.winner is None:
        p = eng.decider()
        moves = eng.legal_moves()
        if p not in humans:                                     # random player
            non_end = [m for m in moves if m.type.value != "end_turn"]
            eng.step(rng.choice(non_end if non_end and rng.random() < 0.8 else moves))
            continue

        seen = print_new_log(eng, seen)
        show_board(eng, p)
        print()
        for i, m in enumerate(moves):
            print(f"  [{i}] {describe(m, eng.s, viewer=p)}")
        try:
            cmd = input(f"\n{NAMES[p]} > ").strip().lower()
        except EOFError:
            return
        if cmd == "q":
            return
        if cmd == "l":
            print_new_log(eng, 0)
            continue
        if cmd.isdigit() and int(cmd) < len(moves):
            eng.step(moves[int(cmd)])
        else:
            print("Type a move number, l (log) or q (quit).")

    print_new_log(eng, seen)
    over = eng.s.log[-1]
    print(f"\n*** {NAMES[eng.s.winner]} wins ({over['reason']}) on turn {eng.s.turn} ***")


if __name__ == "__main__":
    main()
