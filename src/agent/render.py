"""Turn the engine's view and moves into the short text the LLM reads.

The view (docs/engine_contract.md) is JSON. Sending it raw costs about twice as many tokens as the
same facts written as lines of text (measured in docs/agent.md), and every token is prefill time on
a CPU. This renderer keeps every fact of the view, drops the noise (empty zones, uids, nulls) and
only uses what the view contains, so it cannot leak hidden information.
"""
SEATS = {0: "Yugi", 1: "Kaiba"}
LOG_LINES = 8          # recent events shown to the LLM (the view holds up to 30)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"     # one token each for Qwen2.5
LIST_TITLE = "Legal moves:\n"


def card_text(c: dict) -> str:
    if c.get("face_down"):
        return "face-down card"
    if c["kind"] == "monster":
        s = f"{c['name']} (L{c['level']}, ATK {c['atk']}/DEF {c['defense']}"
        return s + (f", {c['position']} position)" if c.get("position") else ")")
    s = f"{c['name']} ({c['kind']}"
    return s + (", set)" if c.get("position") == "face-down" else ")")


def zones_text(zones: list, monsters: bool) -> str:
    parts = []
    for i, c in enumerate(zones, start=1):
        if c is None:
            continue
        txt = card_text(c)
        if monsters and c.get("face_down"):
            txt = "face-down monster (defense position)"
        parts.append(f"zone {i} {txt}")
    return "; ".join(parts) or "none"


def graveyard_text(names: list[str]) -> str:
    return ", ".join(names) if names else "empty"


def render_board(view: dict, log_lines: int = LOG_LINES) -> str:
    me, opp = view["you"], view["opponent"]
    whose = "your turn" if view["your_turn"] else "the opponent's turn"
    head = f"Turn {view['turn']}, {view['phase_name']}, {whose}. You play {SEATS[view['you_are']]}."
    if view["your_turn"] and view["phase"] in ("main1", "main2"):
        head += " Normal Summon: " + ("already used this turn." if me["normal_summon_used"]
                                      else "available.")
    lines = [
        head,
        f"YOU: {me['lp']} LP, {me['deck_size']} cards in deck",
        "  Hand: " + ("; ".join(card_text(c) for c in me["hand"]) or "empty"),
        "  Monsters: " + zones_text(me["monsters"], True),
        "  Spells/Traps: " + zones_text(me["spells_traps"], False),
        "  Graveyard: " + graveyard_text(me["graveyard"]),
        f"OPPONENT: {opp['lp']} LP, {opp['hand_size']} cards in hand, {opp['deck_size']} cards in deck",
        "  Monsters: " + zones_text(opp["monsters"], True),
        "  Spells/Traps: " + zones_text(opp["spells_traps"], False),
        "  Graveyard: " + graveyard_text(opp["graveyard"]),
    ]
    if view.get("window"):
        lines.append("RESPONSE WINDOW: " + view["window"]["description"])
    if log_lines and view.get("log"):
        lines.append("Recent events:")
        lines += [f"- {e}" for e in view["log"][-log_lines:]]
    return "\n".join(lines)


def option_labels(n: int, letters: bool = False) -> list[str]:
    """Labels of n options: numbers padded to the same width ("0".."9", or "00".."15" with more than
    ten options). With letters (agent v3): A to Z, then a to z, one token each whatever the length of
    the list; numbers again beyond 52 options.

    Equal-length labels are prefix-free ("1" is not the start of "12"), so the model's answer can
    be scored token by token without an end-of-answer token (see llm.Session.score).
    """
    if letters and n <= len(LETTERS):
        return list(LETTERS[:n])
    width = len(str(max(n - 1, 0)))
    return [f"{i:0{width}d}" for i in range(n)]


def move_labels(moves: list[dict], letters: bool = False) -> list[str]:
    """The label of each move: its index, or its letter."""
    labels = option_labels(len(moves), letters)
    return [labels[m["index"]] for m in moves]


def render_moves(moves: list[dict], view: dict | None = None, outcomes: bool = False,
                 verdict: bool = False, deck: str | None = None, facts: bool = False,
                 letters: bool = False) -> str:
    """One line per legal move. With outcomes (agent v2), each attack ends with its result,
    computed from the view (outcomes.py); with verdict, the result starts with its verdict.
    Agent v3: with the opponent's deck, the result of an attack on a face-down monster counts what
    may be there; with facts, a Main Phase move ends with what it does (facts.py)."""
    return "\n".join(f"{lab}: {m['description']}" for lab, m in zip(
        move_labels(moves, letters), described(moves, view, outcomes, verdict, deck, facts)))


def described(moves: list[dict], view: dict | None, outcomes: bool = False, verdict: bool = False,
              deck: str | None = None, facts: bool = False) -> list[dict]:
    """The moves with their results written after them (copies), as the options ask."""
    if outcomes:
        from .outcomes import with_results
        moves = with_results(view, moves, verdict, deck)
    if facts:
        from .facts import with_facts
        moves = with_facts(view, moves, deck)
    return moves


def render_content_free(labels: list[str]) -> str:
    """The same message with no content: board and every move replaced by "N/A" (calibration).

    Only the labels stay, so what the model still prefers here is a preference for a label, not a
    reading of the game (Zhao et al., 2021).
    """
    return "N/A\nLegal moves:\n" + "\n".join(f"{lab}: N/A" for lab in labels)


def render_turn(view: dict, moves: list[dict], log_lines: int = LOG_LINES,
                outcomes: bool = False, verdict: bool = False, deck: str | None = None,
                facts: bool = False, letters: bool = False) -> str:
    """Board, then legal moves: the user message of one decision."""
    text = (render_board(view, log_lines) + "\n" + LIST_TITLE
            + render_moves(moves, view, outcomes, verdict, deck, facts, letters))
    if view.get("error"):
        text += f"\nYour previous answer was refused: {view['error']}"
    return text
