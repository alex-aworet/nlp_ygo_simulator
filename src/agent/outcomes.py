"""Agent v2: the result of each attack, written in the text of the move (a battle calculator).

The decision benchmark showed that the 1.5B model does not compare two numbers: it attacks
whenever an attack is legal, also a 1800 ATK monster with a 1400 ATK one, although both values
are in the move text (docs/agent.md, 6.3 and 6.4). Comparing numbers is what a program does
well and a small language model does badly, so the agent gets the comparison done for it, as a
calculator: each attack move ends with what the battle would do (R-BAT-05 to R-BAT-07).

The result is computed from the view and the move only, so it uses nothing the agent cannot see:
- a face-down target keeps its DEF hidden, so the result is "unknown";
- the opponent may still answer with a Set trap; the result is the one without an answer, and the
  system prompt says so (prompts.RESULTS_LINE);
- a Waboku activated by the opponent this turn is in the log the agent sees, and is applied:
  the opponent's monsters are not destroyed by battle and it takes no battle damage.
The engine resolves battles in src/engine/battle.py; tests/agent/test_outcomes.py checks that both
give the same result on every attack of the generated battle positions.

Two variants were added after the first dev run of v2 (docs/agent.md, 9.4):
- `verdict`: the result starts with its verdict ("you lose this battle: ..."), the same facts
  said in a way that needs no reading of the details;
- `losing`: an attack that can only lose (it destroys nothing of the opponent's and deals no
  damage, but destroys the attacker or costs LP) is never better than not attacking. The agent's
  option `mask` removes such attacks from the moves it is offered (action masking).
"""


def opponent_waboku(view: dict) -> bool:
    """True if the opponent activated Waboku during the current turn (seen in the log)."""
    log = view.get("log") or []
    start = max((i for i, line in enumerate(log) if line.startswith(f"--- Turn {view['turn']}:")),
                default=None)
    if start is None:
        return False
    return any(line.startswith("The opponent activated the trap Waboku") for line in log[start:])


def battle_result(view: dict, move: dict) -> dict | None:
    """What an attack would do if the opponent does not answer it.

    None for a move that is not an attack; {"known": False} when the target is face-down;
    otherwise {"known": True, "opp_destroyed", "own_destroyed", "dealt", "taken"}, where dealt and
    taken are the LP the opponent and the agent would lose.
    """
    if move["type"] not in ("attack", "direct_attack"):
        return None
    r = {"known": True, "opp_destroyed": False, "own_destroyed": False, "dealt": 0, "taken": 0}
    a = move["atk"]
    if move["type"] == "direct_attack":                              # R-BAT-05
        r["dealt"] = a
    else:
        target = move["target_cards"][0]
        v = move["target_value"]
        if target.get("face_down") or v is None:                     # R-BAT-04: DEF hidden
            return {"known": False}
        if target["position"] == "attack":                           # R-BAT-06
            if a > v:
                r.update(opp_destroyed=True, dealt=a - v)
            elif a == v:
                r.update(opp_destroyed=True, own_destroyed=True)
            else:
                r.update(own_destroyed=True, taken=v - a)
        elif a > v:                                                  # R-BAT-07: defense
            r["opp_destroyed"] = True
        elif a < v:
            r["taken"] = v - a
    if opponent_waboku(view):                                        # R-EFF-13
        r.update(opp_destroyed=False, dealt=0)
    return r


def verdict_of(r: dict, won: bool, lost: bool) -> str:
    """One verdict for a known result: the end of the duel first, then gains against losses."""
    if won:
        return "you win the duel"
    if lost:
        return "you lose the duel"
    gain = r["opp_destroyed"] or r["dealt"] > 0
    loss = r["own_destroyed"] or r["taken"] > 0
    if gain and loss:
        return "it is a draw"
    return "you win this battle" if gain else "you lose this battle" if loss else "nothing happens"


def losing(view: dict, move: dict) -> bool:
    """True for an attack that can only lose: nothing of the opponent's is destroyed and no
    damage is dealt, but the attacker is destroyed or LP are lost."""
    r = battle_result(view, move)
    return bool(r and r["known"] and (r["own_destroyed"] or r["taken"] > 0)
                and not (r["opp_destroyed"] or r["dealt"] > 0))


def result_text(view: dict, move: dict, verdict: bool = False) -> str | None:
    """The result of an attack in words, or None for a move that is not an attack.
    With verdict, the words start with the verdict (verdict_of) and the end of the duel is said
    there instead of after the LP."""
    r = battle_result(view, move)
    if r is None:
        return None
    if not r["known"]:
        return "unknown, the face-down monster's DEF is hidden"
    mine = move["card_name"]
    theirs = move["target_cards"][0]["name"] if move["target_cards"] else None
    if r["opp_destroyed"] and r["own_destroyed"]:
        parts = ["both monsters are destroyed"]
    else:
        parts = ([f"the opponent's {theirs} is destroyed"] if r["opp_destroyed"] else []) \
            + ([f"your {mine} is destroyed"] if r["own_destroyed"] else [])
    won = r["dealt"] > 0 and r["dealt"] >= view["opponent"]["lp"]
    lost = r["taken"] > 0 and r["taken"] >= view["you"]["lp"]
    if r["dealt"]:
        parts.append(f"the opponent loses {r['dealt']} LP"
                     + (", so you win the duel" if won and not verdict else ""))
    if r["taken"]:
        parts.append(f"you lose {r['taken']} LP"
                     + (", so you lose the duel" if lost and not verdict else ""))
    details = " and ".join(parts) if parts else "no monster is destroyed and no LP are lost"
    return f"{verdict_of(r, won, lost)}: {details}" if verdict else details


def with_results(view: dict, moves: list[dict], verdict: bool = False) -> list[dict]:
    """The moves, each attack's description followed by its result (the moves are not changed)."""
    out = []
    for m in moves:
        text = result_text(view, m, verdict)
        out.append(m if text is None else {**m, "description": f"{m['description']}. Result: {text}."})
    return out
