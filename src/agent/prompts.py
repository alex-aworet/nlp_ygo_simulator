"""Prompts of the agent: system prompt, few-shot examples, tool menu.

Kept short on purpose: every token of the system prompt is read once per game (prefix caching),
but every token of the per-decision message is read at every decision.
The system prompt gives the rules the model needs to compare moves, not a strategy: the
comparison zero-shot / few-shot / tools must measure the model, not hand-written advice.
"""
from .positions import build, good_indices, load_positions
from .render import move_labels, render_turn

GOAL = "You play a simplified Yu-Gi-Oh! duel. You win when the opponent's LP reach 0."
RULES = """Key rules:
- Main Phase: one Normal Summon or Set per turn. A Level 5-6 monster needs 1 tribute, Level 7+ needs 2.
- Battle: each monster in attack position can attack once. Against a monster in attack position, the lower ATK is destroyed and its player loses the difference; equal ATK destroys both, with no damage. Against a monster in defense position, ATK higher than DEF destroys it with no damage; DEF higher than ATK costs the attacker's player the difference; equal: nothing happens.
- A direct attack is possible only when the opponent has no monster.
- Traps are set first; on the opponent's summon or attack you may activate one or pass."""
INTERFACE = """The view never shows card effects: you may look them up when allowed.
Answer with the number of exactly one legal move."""
SYSTEM = f"{GOAL}\n{RULES}\n- {INTERFACE}"     # the system prompt of every benchmark result


def system_prompt(rules: bool = True) -> str:
    """With rules=False the agent is not told the rules: only the goal and the answer format stay.
    The few-shot examples are kept, so it still sees 3 solved decisions."""
    return SYSTEM if rules else f"{GOAL}\n{INTERFACE}"

ASK_MOVE = "Which move do you play? Answer with its number only."

TOOL_MENU_INTRO = ("Before choosing, you may look up a card effect or a rule. "
                   "Answer with the number of one option only.")


def tool_menu_text(options: list[str]) -> str:
    return TOOL_MENU_INTRO + "\n" + "\n".join(f"{i}: {o}" for i, o in enumerate(options))


ASK_RULE_QUESTION = "Write your rules question in one short sentence."


# ------------------------------------------------------------------ few-shot examples
# The examples are the "train" positions of data/agent_bench/positions.json: built with the real
# engine from the real decks and rendered by the same renderer as live decisions, so they cannot
# drift from what the model sees in a game, and they never appear in the dev or test positions.
def _examples() -> list[tuple[str, str, str]]:
    """(user message, answer label, why) for each training position."""
    out = []
    for spec in load_positions("train"):
        eng = build(spec)
        moves = eng.moves_for(spec["seat"])
        good = good_indices(spec, eng, moves)
        assert len(good) == 1, f"{spec['id']}: a few-shot example needs exactly one good move"
        answer = move_labels(moves)[good.pop()]
        out.append((render_turn(eng.view(spec["seat"]), moves), answer, spec["why"]))
    return out


def build_prefix(few_shot: bool, rules: bool = True) -> str:
    """System prompt, then (few-shot) the examples as earlier turns of the conversation."""
    from .llm import assistant_start, chat_block, END

    text = chat_block("system", system_prompt(rules))
    if few_shot:
        for user, answer, _why in _examples():
            text += chat_block("user", user + "\n" + ASK_MOVE)
            text += assistant_start() + f"{answer}{END}\n"
    return text
