"""One duel in the terminal, for the demo: you against an agent, or two players to watch.

    python -m src.agent.duel --yugi human --kaiba llm:tools            # you play Yugi
    python -m src.agent.duel --yugi llm:no-rules --kaiba human         # you play Kaiba
    python -m src.agent.duel --yugi llm:tools --kaiba llm:no-rules     # watch two agents
    python -m src.agent.duel --yugi llm:outcomes --kaiba llm           # agent v2 against v1
    python -m src.agent.duel --yugi llm --kaiba scripted --seed 7 --first 1

Players: see src/agent/players.py. Seat 0 holds Yugi's deck and seat 1 Kaiba's, as in Alex's
terminal duel (src/engine/play.py), whose board, log lines and replays are reused here. What this
adds: any player in any seat, and after each decision of an agent, one line on how it chose.

- When you watch, the line shows everything: the move, the lookups and their results, and the
  probabilities of the agent's best moves.
- When you play, it only shows what you are allowed to see: the move as your view describes it
  and how sure the agent was. A lookup or a probability could name a card the agent holds or
  has set, so they stay hidden until the end; the full decisions are saved in
  results/agent_logs/duels/ next to the replay (results/replays/).
"""
import argparse
from datetime import datetime
from pathlib import Path

from src.engine.cards import load_deck
from src.engine.engine import Engine
from src.engine.moves import MT, describe
from src.engine.play import DECKS, NAMES, Recorder, print_new_log, save_replay, show_board
from src.engine.player import default_move

from .llm import DEFAULT_MODEL
from .players import factory, label, make_agent, parse

LOG_DIR = Path("results/agent_logs/duels")


def explain(rec: dict, full: bool) -> str | None:
    """How an agent chose, in one line (lookups first, then its probabilities). None when the
    model was not asked: one legal move, or only phase moves (pruning)."""
    if rec["mode"] != "llm":
        return None
    probs = rec.get("probs") or {}
    sure = f"{probs.get(rec['answer'], 0):.0%} sure" if probs else "no probabilities"
    if not full:
        n = sum(1 for c in rec["tool_calls"] if c.get("tool"))
        return sure + (f", after {n} lookup(s)" if n else "")
    parts = []
    for c in rec["tool_calls"]:
        if c.get("tool") == "check_card":
            parts.append(f'check_card("{c["query"]}") in {c["pool"]}: {", ".join(c["results"]) or "nothing"}')
        elif c.get("tool") == "card_text":
            parts.append(f'card text of {c["query"]}')
        elif c.get("tool") == "check_rules":
            parts.append(f'check_rules("{c["question"]}"): {", ".join(c["results"]) or "nothing"}')
    others = ", ".join(f"[{i}] {p:.0%}" for i, p in probs.items() if i != rec["answer"])
    return " | ".join(parts + [sure + (f" (then {others})" if others else "")])


def seen_by(viewer: int, move, state) -> str:
    """A move of either player as `viewer` sees it, before it is played. describe() speaks to the player
    who decides and always names the card, so the other player gets another text for a card Set
    face-down, and for what is said to "you"."""
    text = describe(move, state, viewer=viewer)
    if viewer == (state.window.responder if state.window else state.active):
        return text
    match move.type:
        case MT.SET_MONSTER:
            return "Set a monster face-down in defense position"
        case MT.SET_ST:
            return "Set a card face-down in the Spell & Trap Zone"
        case MT.DIRECT_ATTACK:
            return text.replace("Attack the opponent directly", "Attack you directly")
        case MT.RESPOND:
            return text.replace("your face-down trap", "the face-down trap")
        case MT.END_TURN:
            return "End the turn"
    return text


def file_safe(spec: str) -> str:
    return spec.replace(":", "-").replace(",", "-")


def make_players(specs: list[str], model_id: str, stamp: str) -> dict:
    """seat -> player; agents get their hat (their deck and the opponent's) and a decision log."""
    players = {}
    for p, spec in enumerate(specs):
        kind = parse(spec).kind
        if kind == "human":
            continue
        if kind == "llm":
            me, opp = NAMES[p].lower(), NAMES[1 - p].lower()
            players[p] = make_agent(spec, model_id=model_id, decks={"me": me, "opponent": opp},
                                    log_path=LOG_DIR / f"{stamp}_{NAMES[p]}_{file_safe(spec)}.jsonl")
        else:
            players[p] = factory(spec)(p)
    return players


def play(specs: list[str], players: dict, seed: int, first: int, delay: float = 0.0,
         ask=input, out=print) -> dict:
    """Play one duel; specs[p] is the spec of seat p (0 Yugi, 1 Kaiba). Returns the replay."""
    eng = Engine(load_deck(DECKS["Yugi"]), load_deck(DECKS["Kaiba"]), seed=seed, first=first)
    rec = Recorder(seed, first, [file_safe(s) for s in specs])
    humans = {p for p in (0, 1) if parse(specs[p]).kind == "human"}
    watching = not humans
    seen, shown_turn = 0, None

    while eng.s.winner is None:
        p = eng.decider()
        moves = eng.legal_moves()
        if p not in humans:
            if watching and eng.s.turn != shown_turn:          # a spectator sees each new turn
                shown_turn = eng.s.turn
                show_board(eng, eng.s.active)
            dicts = eng.moves_for(p)
            i = players[p].choose(eng.view(p), dicts)
            if not 0 <= i < len(moves):                        # never with scoring; kept for safety
                out(f"  ! {NAMES[p]} gave {i!r}: the engine plays its default move")
                i = default_move(dicts)
            move_text = seen_by(p if watching else 1 - p, moves[i], eng.s)
            rec.before_move(eng, p, moves[i])
            eng.step_index(i)
            why = explain(players[p].records[-1], full=watching) if hasattr(players[p], "records") else None
            if why and (watching or moves[i].type is not MT.PASS):   # a pass would tell of a trap
                out(f"\n  {NAMES[p]} ({label(specs[p])}): {move_text}\n    -> {why}")
            seen = print_new_log(eng, seen, delay)
            continue

        seen = print_new_log(eng, seen)
        show_board(eng, p)
        out("")
        for j, m in enumerate(moves):
            out(f"  [{j}] {describe(m, eng.s, viewer=p)}")
        try:
            cmd = ask(f"\n{NAMES[p]} > ").strip().lower()
        except EOFError:
            return {}
        if cmd == "q":
            return {}
        if cmd == "l":
            print_new_log(eng, 0)
            continue
        if cmd.isdigit() and int(cmd) < len(moves):
            rec.before_move(eng, p, moves[int(cmd)])
            eng.step(moves[int(cmd)])
        else:
            out("Type a move number, l (log) or q (quit).")

    print_new_log(eng, seen)
    replay = rec.finish(eng)
    out(f"\n*** {replay['winner']} wins ({replay['reason']}) on turn {replay['last_turn']} ***")
    return replay


def main(argv=None):
    ap = argparse.ArgumentParser(description="One duel in the terminal: you, the agents or the bots.")
    ap.add_argument("--yugi", default="human", help="who plays Yugi's deck (seat 0); default: you")
    ap.add_argument("--kaiba", default="llm:tools", help="who plays Kaiba's deck (seat 1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--first", type=int, choices=[0, 1], default=0, help="0 = Yugi starts")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="model of every agent in the duel")
    ap.add_argument("--delay", type=float, default=0.5,
                    help="seconds between two lines of the log when you play")
    a = ap.parse_args(argv)

    specs = [a.yugi, a.kaiba]
    for s in specs:
        try:
            parse(s)                                            # fail early on a typo
        except ValueError as e:
            ap.error(str(e))
    if any(parse(s).kind == "llm" for s in specs):
        print(f"Loading {a.model.split('/')[-1]} (about 30 s for the 1.5B, 13 s for the 0.5B)...")
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    players = make_players(specs, a.model, stamp)
    print(f"Yugi: {label(a.yugi)}  |  Kaiba: {label(a.kaiba)}  |  seed {a.seed}, "
          f"{NAMES[a.first]} starts")
    watching = all(parse(s).kind != "human" for s in specs)
    replay = play(specs, players, a.seed, a.first, delay=0.0 if watching else a.delay)
    if not replay:
        return
    path = save_replay(replay)
    print(f"Replay saved to {path}")
    for p, player in players.items():
        if hasattr(player, "records"):
            model = [r for r in player.records if r["mode"] == "llm"]
            calls = sum(1 for r in model for c in r["tool_calls"] if c.get("tool"))
            secs = sum(r["latency_s"] for r in model) / max(len(model), 1)
            print(f"{NAMES[p]} ({label(specs[p])}): {len(player.records)} decisions, "
                  f"{len(model)} by the model, {calls} lookup(s), {secs:.1f} s per model decision; "
                  f"details in {player.log_path}")


if __name__ == "__main__":
    main()
