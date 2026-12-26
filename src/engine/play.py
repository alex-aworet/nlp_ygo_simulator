"""Play or watch a duel in the terminal, to try the engine by hand.

    python -m src.engine.play                            # you play both sides (hot seat)
    python -m src.engine.play --you 0                    # you play Yugi against a random bot
    python -m src.engine.play --you 0 --bot scripted     # you play Yugi against ScriptedBot
    python -m src.engine.play --you none --bot scripted  # watch two ScriptedBots, turn by turn
    python -m src.engine.play --replay results/replays/<file>.json   # watch a saved game again
    python -m src.engine.play --seed 7 --first 1

When you play, type the number of a move. Other commands: l (full log), q (quit).
The board is shown from the point of view of the player who must choose: the opponent's
hand and face-down cards stay hidden.

When you watch (--you none), the game is played first, then shown one turn per screen:
the board at the start of the turn (everything visible), then what happened during it.
Press Enter for the next turn, q to quit.

Every game is saved as a replay in results/replays/ (one JSON file per game).
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from .bots import RandomBot, ScriptedBot
from .cards import load_deck
from .engine import Engine
from .moves import card_label, describe
from .state import Pos
from .view import card_view

DECKS = {"Yugi": "data/decks/yugi_playable.json", "Kaiba": "data/decks/kaiba_playable.json"}
NAMES = list(DECKS)
REPLAY_DIR = Path("results/replays")
WIDTH = 78


# ------------------------------------------------------------------ log text
def entry_text(e) -> str | None:
    """One log entry as a sentence with the players' names, or None if not worth showing."""
    if "text" in e:
        text = e["text"]
        for i, n in enumerate(NAMES):
            text = text.replace(f"Player {i}", n).replace(f"player {i}", n)
        return text
    if e["kind"] == "draw":
        return f"{NAMES[e['player']]} drew a card"
    if e["kind"] == "discard":
        return f"{NAMES[e['player']]} discarded {e['card']} (hand limit)"
    return None


def log_lines(eng, start) -> list[str]:
    return [t for e in eng.s.log[start:] if (t := entry_text(e)) is not None]


def print_new_log(eng, start, delay=0.0):
    for line in log_lines(eng, start):
        print("  ·", line)
        if delay:
            time.sleep(delay)
    return len(eng.s.log)


# ------------------------------------------------------- player's board (play)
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
    print("\n" + "=" * WIDTH)
    print(f"Turn {s.turn} | {s.phase.value.upper()} | "
          f"{NAMES[s.active]} is the turn player | you are {NAMES[viewer]}")
    print("-" * WIDTH)
    print(f"OPPONENT {NAMES[1 - viewer]}: {opp.lp} LP | hand {len(opp.hand)} | deck {len(opp.deck)}")
    print("  Spells/Traps:", " | ".join(zone_str(s, c, viewer) for c in opp.spells))
    print("  Monsters:    ", " | ".join(zone_str(s, c, viewer) for c in opp.monsters))
    print("  Graveyard:   ", ", ".join(c.data.name for c in opp.graveyard) or "-")
    print("-" * WIDTH)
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


# -------------------------------------------------------------------- replays
def snapshot(s) -> dict:
    """The whole board, nothing hidden (replays are watched after the game)."""
    return {NAMES[i]: {"lp": p.lp, "deck_size": len(p.deck),
                       "hand": [card_view(c) for c in p.hand],
                       "monsters": [card_view(c) for c in p.monsters],
                       "spells_traps": [card_view(c) for c in p.spells],
                       "graveyard": [c.data.name for c in p.graveyard]}
            for i, p in enumerate(s.players)}


class Recorder:
    """Builds the replay: one entry per turn with the board when the turn player starts
    acting (after the draw), the moves chosen, and what happened."""

    def __init__(self, seed, first, controllers):
        self.meta = {"seed": seed, "first": NAMES[first],
                     "players": {NAMES[i]: c for i, c in enumerate(controllers)}}
        self.turns: dict[int, dict] = {}

    def before_move(self, eng, p, move):
        s = eng.s
        if s.turn not in self.turns:
            self.turns[s.turn] = {"turn": s.turn, "player": NAMES[s.active],
                                  "board_at_start": snapshot(s), "moves": [], "actions": []}
        self.turns[s.turn]["moves"].append(
            {"player": NAMES[p], "phase": s.phase.value, "move": describe(move, s, viewer=p)})

    def finish(self, eng) -> dict:
        s = eng.s
        for e in s.log:
            text = entry_text(e)
            if text is not None and e["turn"] in self.turns:
                self.turns[e["turn"]]["actions"].append(text)
        return {**self.meta, "winner": NAMES[s.winner], "reason": s.log[-1]["reason"],
                "last_turn": s.turn, "turns": [self.turns[t] for t in sorted(self.turns)],
                "final_board": snapshot(s)}


def save_replay(replay: dict) -> Path:
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    who = "-vs-".join(replay["players"][n] for n in NAMES)
    path = REPLAY_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_seed{replay['seed']}_{who}.json"
    path.write_text(json.dumps(replay, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# ------------------------------------------------------------ watch a replay
def card_str(c, in_hand=False) -> str:
    if c is None:
        return "-"
    if c["kind"] == "monster":
        if in_hand:
            return f"{c['name']} (L{c['level']} {c['atk']}/{c['defense']})"
        pos = {"attack": "ATK", "defense": "DEF", "face-down defense": "SET"}[c["position"]]
        return f"{c['name']} {c['atk']}/{c['defense']} ({pos})"
    if in_hand:
        return f"{c['name']} ({c['kind']})"
    return c["name"] + (" (set)" if c.get("position") == "face-down" else "")


def show_snapshot(snap: dict):
    for name in reversed(NAMES):                       # Kaiba on top, Yugi at the bottom
        p = snap[name]
        print("-" * WIDTH)
        print(f"{name.upper()}: {p['lp']} LP | deck {p['deck_size']} | "
              f"graveyard: {', '.join(p['graveyard']) or '-'}")
        print("  Hand:        ", ", ".join(card_str(c, in_hand=True) for c in p["hand"]) or "-")
        rows = [("Spells/Traps:", p["spells_traps"]), ("Monsters:    ", p["monsters"])]
        for label, zones in (rows if name == NAMES[1] else rows[::-1]):
            print(" ", label, " | ".join(map(card_str, zones)))
    print("-" * WIDTH)


def watch(replay: dict):
    """Show a replay one turn per screen; Enter for the next turn, q to quit."""
    turns = replay["turns"]
    for k, t in enumerate(turns, 1):
        print("\033[2J\033[H", end="")                 # clear the terminal
        print("=" * WIDTH)
        print(f"TURN {t['turn']}: {t['player']}'s turn   ({k}/{len(turns)})")
        print("=" * WIDTH)
        print("Board at the start of the turn (after the draw):")
        show_snapshot(t["board_at_start"])
        print(f"\nWhat happened during turn {t['turn']}:")
        for line in t["actions"]:
            print("  ·", line)
        try:
            if input("\n[Enter] next turn   [q] quit > ").strip().lower() == "q":
                return
        except EOFError:
            print()
    print("\033[2J\033[H", end="")
    print("=" * WIDTH)
    print("FINAL BOARD")
    show_snapshot(replay["final_board"])
    print(f"\n*** {replay['winner']} wins ({replay['reason']}) on turn {replay['last_turn']} ***")


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Play or watch a duel in the terminal.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--first", type=int, choices=[0, 1], default=0)
    ap.add_argument("--you", choices=["0", "1", "both", "none"], default="both",
                    help="0 = Yugi, 1 = Kaiba, none = watch; other seats are played by --bot")
    ap.add_argument("--bot", choices=["random", "scripted"], default="random",
                    help="who plays the seats you do not play")
    ap.add_argument("--delay", type=float, default=0.5,
                    help="when you play: seconds between the bot's actions")
    ap.add_argument("--replay", type=Path, help="watch a saved replay instead of playing")
    a = ap.parse_args()

    if a.replay:
        watch(json.loads(a.replay.read_text(encoding="utf-8")))
        return

    humans = {"0": {0}, "1": {1}, "both": {0, 1}, "none": set()}[a.you]
    bots = {p: RandomBot(seed=a.seed + p) if a.bot == "random" else ScriptedBot() for p in (0, 1)}
    eng = Engine(load_deck(DECKS["Yugi"]), load_deck(DECKS["Kaiba"]), seed=a.seed, first=a.first)
    rec = Recorder(a.seed, a.first, ["human" if p in humans else a.bot for p in (0, 1)])
    watching = not humans
    seen = 0

    while eng.s.winner is None:
        p = eng.decider()
        moves = eng.legal_moves()
        if p not in humans:                                     # bot player
            i = bots[p].choose(eng.view(p), eng.moves_for(p))
            rec.before_move(eng, p, moves[i])
            eng.step_index(i)
            if not watching:
                seen = print_new_log(eng, seen, a.delay)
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
            rec.before_move(eng, p, moves[int(cmd)])
            eng.step(moves[int(cmd)])
        else:
            print("Type a move number, l (log) or q (quit).")

    replay = rec.finish(eng)
    path = save_replay(replay)
    if watching:
        watch(replay)
    else:
        print_new_log(eng, seen)
        print(f"\n*** {replay['winner']} wins ({replay['reason']}) on turn {replay['last_turn']} ***")
    print(f"Replay saved to {path}")


if __name__ == "__main__":
    main()
