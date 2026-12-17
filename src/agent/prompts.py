"""Prompts of the agent: system prompt, few-shot examples, tool menu.

Kept short on purpose: every token of the system prompt is read once per game (prefix caching),
but every token of the per-decision message is read at every decision.
The system prompt gives the rules the model needs to compare moves, not a strategy: the
comparison zero-shot / few-shot / tools must measure the model, not hand-written advice.
"""
from src.engine.cards import CardData, Kind
from src.engine.state import Phase, Pos

from .positions import Position
from .render import render_turn

SYSTEM = """You play a simplified Yu-Gi-Oh! duel. You win when the opponent's LP reach 0.
Key rules:
- Main Phase: one Normal Summon or Set per turn. A Level 5-6 monster needs 1 tribute, Level 7+ needs 2.
- Battle: a monster in attack position attacks once. Attack vs attack position: the lower ATK is destroyed and its player loses the difference. Attack vs defense position: the defender is destroyed if ATK > DEF, no damage to the defender; if DEF > ATK the attacker's player loses the difference.
- A direct attack is possible only when the opponent has no monster.
- Traps are set first; on the opponent's summon or attack you may activate one or pass.
- The view never shows card effects: you may look them up when allowed.
Answer with the number of exactly one legal move."""

ASK_MOVE = "Which move do you play? Answer with its number only."

TOOL_MENU_INTRO = ("Before choosing, you may look up a card effect or a rule. "
                   "Answer with the number of one option only.")


def tool_menu_text(options: list[str]) -> str:
    return TOOL_MENU_INTRO + "\n" + "\n".join(f"{i}: {o}" for i, o in enumerate(options))


ASK_RULE_QUESTION = "Write your rules question in one short sentence."


# ------------------------------------------------------------------ few-shot examples
# Built from real engine positions and rendered by the same renderer as live decisions, so the
# examples cannot drift from the format the model sees in a game.
_CG = CardData(1, "Celtic Guardian", Kind.MONSTER, level=4, atk=1400, defense=1200)
_OX = CardData(2, "Battle Ox", Kind.MONSTER, level=4, atk=1700, defense=1000)
_BEWD = CardData(3, "Blue-Eyes White Dragon", Kind.MONSTER, level=8, atk=3000, defense=2500)
_TH = CardData(4, "Trap Hole", Kind.TRAP, effect="Trap Hole")
_MEB = CardData(5, "Mystical Elf", Kind.MONSTER, level=4, atk=800, defense=2000)


def _examples() -> list[tuple[str, int, str]]:
    """(user message, answer index, why)."""
    out = []
    # 1. Attack a weaker attack-position monster with the monster that wins the battle.
    b = Position(turn=5, phase=Phase.BATTLE)
    b.monster(_MEB, p=0)
    b.monster(_OX, p=0)
    b.monster(_CG, p=1)
    b.deck(_CG, p=0, n=20); b.deck(_CG, p=1, n=20)
    eng = b.engine()
    moves = eng.moves_for(0)
    good = next(m["index"] for m in moves if m["type"] == "attack" and m["atk"] == 1700)
    out.append((render_turn(eng.view(0), moves), good,
                "1700 ATK beats 1400 ATK: the opponent's monster is destroyed and they lose 300 LP; "
                "Mystical Elf (800 ATK) would lose the battle."))

    # 2. Do not attack a stronger monster; with an empty hand there is nothing to do: end the turn.
    b = Position(turn=7, phase=Phase.BATTLE)
    b.monster(_CG, p=0)
    b.monster(_OX, p=1)
    b.deck(_CG, p=0, n=20); b.deck(_CG, p=1, n=20)
    eng = b.engine()
    moves = eng.moves_for(0)
    good = next(m["index"] for m in moves if m["type"] == "end_turn")
    out.append((render_turn(eng.view(0), moves), good,
                "1400 ATK against 1700 ATK would destroy my own monster and cost 300 LP."))

    # 3. Respond with Trap Hole to the summon of a strong monster.
    b = Position(turn=8, phase=Phase.MAIN1, active=1)
    b.spell_trap(_TH, p=0, placed=6)
    b.monster(_MEB, p=0, pos=Pos.DEF)
    b.hand(_BEWD, p=1)
    b.monster(_CG, p=1); b.monster(_OX, p=1)
    b.deck(_CG, p=0, n=20); b.deck(_CG, p=1, n=20)
    eng = b.engine()
    summon = next(m for m in eng.moves_for(1) if m["type"] == "tribute_summon")
    eng.step_index(summon["index"])
    moves = eng.moves_for(0)
    good = next(m["index"] for m in moves if m["type"] == "respond")
    out.append((render_turn(eng.view(0), moves), good,
                "Trap Hole destroys the 3000 ATK monster that was just summoned."))
    return out


def build_prefix(few_shot: bool) -> str:
    """System prompt, then (few-shot) the examples as earlier turns of the conversation."""
    from .llm import assistant_start, chat_block, END

    text = chat_block("system", SYSTEM)
    if few_shot:
        for user, answer, _why in _examples():
            text += chat_block("user", user + "\n" + ASK_MOVE)
            text += assistant_start() + f"{answer}{END}\n"
    return text
