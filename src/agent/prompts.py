"""Prompts of the agent: system prompt, few-shot examples, tool menu.

Kept short on purpose: every token of the system prompt is read once per game (prefix caching),
but every token of the per-decision message is read at every decision.
The system prompt gives the rules the model needs to compare moves, not a strategy: the
comparison zero-shot / few-shot / tools must measure the model, not hand-written advice.
"""
from .lookup import SEAT_DECK
from .positions import build, good_indices, load_positions
from .render import described, move_labels, option_labels, render_board, render_turn

GOAL = "You play a simplified Yu-Gi-Oh! duel. You win when the opponent's LP reach 0."
RULES = """Key rules:
- Main Phase: one Normal Summon or Set per turn. A Level 5-6 monster needs 1 tribute, Level 7+ needs 2.
- Battle: each monster in attack position can attack once. Against a monster in attack position, the lower ATK is destroyed and its player loses the difference; equal ATK destroys both, with no damage. Against a monster in defense position, ATK higher than DEF destroys it with no damage; DEF higher than ATK costs the attacker's player the difference; equal: nothing happens.
- A direct attack is possible only when the opponent has no monster.
- Traps are set first; on the opponent's summon or attack you may activate one or pass."""
INTERFACE = """The view never shows card effects: you may look them up when allowed.
Answer with the number of exactly one legal move."""
SYSTEM = f"{GOAL}\n{RULES}\n- {INTERFACE}"     # the system prompt of every benchmark result
ANSWER_LINE = "Answer with the number of exactly one legal move."
RESULTS_LINE = ("Each attack move ends with its result if the opponent does not answer it with a "
                "trap, computed by the rules from the ATK and DEF you see.")


# Agent v3: what the results say beyond the attacks on face-up monsters.
FACTS_LINE = ("Attacks and Main Phase moves end with their result, computed by the rules from the cards "
              "you see, if the opponent does not answer with a trap.")
ODDS_LINE = ("When the monster is face-down, the result counts the monsters of the opponent's deck "
             "that may be hidden there.")


def system_prompt(rules: bool = True, outcomes: bool = False, odds: bool = False,
                  facts: bool = False, letters: bool = False) -> str:
    """With rules=False the agent is not told the rules: only the goal and the answer format stay.
    The few-shot examples are kept, so it still sees 3 solved decisions.
    With outcomes=True (agent v2), one line says what the result written after each attack is;
    agent v3 says it for every move (facts) and for the face-down monsters (odds)."""
    text = SYSTEM if rules else f"{GOAL}\n{INTERFACE}"
    lines = ([FACTS_LINE] if facts else [RESULTS_LINE] if outcomes else []) + ([ODDS_LINE] if odds else [])
    text = text.replace(ANSWER_LINE, "\n".join([*lines, ANSWER_LINE]))
    return in_letters(text) if letters else text


ASK_MOVE = "Which move do you play? Answer with its number only."

TOOL_MENU_INTRO = ("Before choosing, you may look up a card effect or a rule. "
                   "Answer with the number of one option only.")


def in_letters(text: str) -> str:
    """The same instruction when the options have letters: the only numbers it asks for are labels."""
    return text.replace("with the number of", "with the letter of").replace("with its number", "with its letter")


def ask_move(letters: bool = False) -> str:
    return in_letters(ASK_MOVE) if letters else ASK_MOVE


# Agent v3, option `judge`: no list, the model says of each move whether it is the one to play.
JUDGE_LINE = "You are shown one legal move at a time. Answer yes if it is the best move now, no if it is not."
ASK_JUDGE = "Is it the best move now? Answer yes or no."


def judge_question(description: str) -> str:
    return f"Move: {description}\n{ASK_JUDGE}"


def tool_menu_text(options: list[str], letters: bool = False) -> str:
    intro = in_letters(TOOL_MENU_INTRO) if letters else TOOL_MENU_INTRO
    labels = option_labels(len(options), letters)
    return intro + "\n" + "\n".join(f"{lab}: {o}" for lab, o in zip(labels, options))


ASK_RULE_QUESTION = "Write your rules question in one short sentence."


# ------------------------------------------------------------------ few-shot examples
# The examples are the "train" positions of data/agent_bench/positions.json: built with the real
# engine from the real decks and rendered by the same renderer as live decisions, so they cannot
# drift from what the model sees in a game, and they never appear in the dev or test positions.
def _examples(outcomes: bool = False, verdict: bool = False, odds: bool = False, facts: bool = False,
              letters: bool = False) -> list[tuple[str, str, str]]:
    """(user message, answer label, why) for each training position."""
    out = []
    for spec in load_positions("train"):
        eng = build(spec)
        moves = eng.moves_for(spec["seat"])
        good = good_indices(spec, eng, moves)
        assert len(good) == 1, f"{spec['id']}: a few-shot example needs exactly one good move"
        answer = move_labels(moves, letters)[good.pop()]
        deck = SEAT_DECK[1 - spec["seat"]] if odds else None
        out.append((render_turn(eng.view(spec["seat"]), moves, outcomes=outcomes, verdict=verdict,
                                deck=deck, facts=facts, letters=letters), answer, spec["why"]))
    return out


def _judged_examples(outcomes: bool, verdict: bool, odds: bool, facts: bool) -> list[tuple]:
    """The same training positions for the option `judge`: (board, [(move, "yes" or "no"), ...]). Each
    one shows its good move and its first other move, in turn first and second."""
    out = []
    for n, spec in enumerate(load_positions("train")):
        eng = build(spec)
        view, moves = eng.view(spec["seat"]), eng.moves_for(spec["seat"])
        good = next(iter(good_indices(spec, eng, moves)))
        other = next(i for i in range(len(moves)) if i != good)
        deck = SEAT_DECK[1 - spec["seat"]] if odds else None
        said = described(moves, view, outcomes, verdict, deck, facts)
        pair = [(said[good]["description"], "yes"), (said[other]["description"], "no")]
        out.append((render_board(view), pair if n % 2 else pair[::-1]))
    return out


def judge_prefix(rules: bool, outcomes: bool, verdict: bool, odds: bool, facts: bool) -> str:
    """System prompt and examples of the option `judge`: a board, then a question for each move."""
    from .llm import assistant_start, chat_block
    system = system_prompt(rules, outcomes, odds, facts).replace(ANSWER_LINE, JUDGE_LINE)
    text = chat_block("system", system)
    for board, pair in _judged_examples(outcomes, verdict, odds, facts):
        for n, (move, answer) in enumerate(pair):
            text += chat_block("user", ("" if n else board + "\n") + judge_question(move))
            text += assistant_start() + f"{answer}<|im_end|>\n"
    return text


def build_prefix(few_shot: bool, rules: bool = True, outcomes: bool = False,
                 verdict: bool = False, odds: bool = False, facts: bool = False,
                 letters: bool = False) -> str:
    """System prompt, then (few-shot) the examples as earlier turns of the conversation.
    With outcomes (agent v2) the examples show the attack results too, as live decisions do, in
    the same wording (verdict or not); the options of agent v3 (odds, facts, letters) apply to them
    in the same way."""
    from .llm import assistant_start, chat_block, END

    text = chat_block("system", system_prompt(rules, outcomes, odds, facts, letters))
    if few_shot:
        for user, answer, _why in _examples(outcomes, verdict, odds, facts, letters):
            text += chat_block("user", user + "\n" + ask_move(letters))
            text += assistant_start() + f"{answer}{END}\n"
    return text
