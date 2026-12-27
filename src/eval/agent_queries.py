"""What does the agent search during its games, and do the tools answer it?

    python -m src.eval.agent_queries judge     # grade every different query (billed, restartable)
    python -m src.eval.agent_queries report    # the numbers, from the saved games and grades

Reads the games played with tools (results/games/<condition>.jsonl). A judge model grades each
different query once, with the results that the agent has read:
- check_rules: do the sections contain the answer to the question? (yes / partly / no)
- check_card: which of the cards returned answer the query?
Grades: reports/agent_queries.json.
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.eval.annotation import load_pools
from src.eval.rag_faithfulness import JUDGE_MODEL, judge, sections_text
from src.preprocessing.rules_chunking import chunk_by_section

GAMES = Path("results/games/llm-mistral-medium-latest_tools-on_vs_scripted.jsonl")
OUT = Path("reports/agent_queries.json")
ANSWERED = ("yes", "partly", "no")
RULES_PROMPT = ("A player of a simplified Yu-Gi-Oh! card game asks a rules question during a duel and "
                "reads the rule sections found by a search tool. Say whether these sections contain "
                "the answer.\n- yes: they state or directly imply the full answer.\n- partly: they "
                "answer a part of the question only.\n- no: the answer is not in them.")
CARD_PROMPT = ("A player of the Yu-Gi-Oh! card game describes the card that they are looking for, and "
               "a search tool returns a card of the deck. Say whether this card answers the query, "
               "judging its printed text and stats. It is enough that it can meet the need in a "
               "normal game situation.\n- yes: it does.\n- no: it does not.")


def calls(path: Path = GAMES) -> list[dict]:
    """Every search of the agent, with its game and the move played after it."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        game = json.loads(line)
        for t in game["agent_traces"]:
            for c in t["tool_calls"]:
                out.append({"game": game["game"], "tool": c["tool"], "option": c["option"],
                            "query": c.get("query") or c.get("question"), "results": c["results"],
                            "move": t["type"], "latency_s": c["latency_s"]})
    return out


def key(c: dict) -> str:
    """The same text can give other results in the other deck."""
    return " | ".join([c["option"], c["query"], ", ".join(c["results"])])


def card_text(c: dict) -> str:
    stats = f"Level {c.get('level')}, ATK {c.get('atk')}, DEF {c.get('def')}" if "Monster" in c["type"] else ""
    return f"{c['name']} ({c['type']}) {stats}\n{c['desc']}"


def grade_all() -> None:
    from src.agent.mistral import MistralLLM
    done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    todo = {key(c): c for c in calls() if key(c) not in done}
    llm = MistralLLM(JUDGE_MODEL)
    rules = {r["id"]: r for r in chunk_by_section()}
    cards = {c["name"]: c for pool in load_pools().values() for c in pool.values()}

    def grade(c):
        if c["tool"] == "check_rules":
            g = judge(llm, RULES_PROMPT, f"Question: {c['query']}\n\nSections:\n"
                      f"{sections_text(c['results'], rules)}", dict.fromkeys(ANSWERED))
            return {"answered": g["grade"], "reason": g["reason"]}
        return {"relevant": [n for n in c["results"] if judge(
            llm, CARD_PROMPT, f"Query: {c['query']}\n\nCard: {card_text(cards[n])}",
            {"yes": 1, "no": 0})["grade"] == "yes"]}

    with ThreadPoolExecutor(8) as pool:
        for (k, c), g in zip(todo.items(), pool.map(grade, todo.values())):
            done[k] = {"tool": c["tool"], "option": c["option"], "query": c["query"],
                       "results": c["results"], **g}
            OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(done)} different searches graded;", llm.usage)


def summary(cs: list[dict], grades: dict) -> dict:
    """Each different search counts once in the grades."""
    rules = [g for g in grades.values() if g["tool"] == "check_rules"]
    out = {"searches": len(cs), "by_option": dict(Counter(c["option"] for c in cs)),
           "repeated_in_the_same_game": len(cs) - len({(c["game"], c["option"], c["query"]) for c in cs}),
           "rules_questions": len(rules),
           "rules_answered": dict(Counter(g["answered"] for g in rules)),
           "rules_starting_with_can_i": sum(c["query"].startswith("Can I") for c in cs if c["option"] == "rules")}
    for option in ("my_card", "opp_card"):
        gs = [g for g in grades.values() if g["option"] == option]
        out[option] = {"queries": len(gs),
                       "first_card_relevant": sum(g["results"][0] in g["relevant"] for g in gs),
                       "one_relevant_in_3": sum(bool(g["relevant"]) for g in gs),
                       "relevant_cards": sum(len(g["relevant"]) for g in gs),
                       "cards": sum(len(g["results"]) for g in gs)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["judge", "report"])
    if ap.parse_args().command == "judge":
        grade_all()
    print(json.dumps(summary(calls(), json.loads(OUT.read_text(encoding="utf-8"))), indent=1))


if __name__ == "__main__":
    main()
