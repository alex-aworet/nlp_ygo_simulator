"""Does reading the rules help? Rules questions answered with and without check_rules.

    python -m src.eval.rag_faithfulness run --split dev        # answers, then the judge
    python -m src.eval.rag_faithfulness check-judge            # the judge on answers known in advance
    python -m src.eval.rag_faithfulness run --split test       # once, with the prompts fixed on dev
    python -m src.eval.rag_faithfulness human                  # the 30 answers to grade by hand
    python -m src.eval.rag_faithfulness agreement              # judge against human

The same model answers each question of data/testsets/rules.jsonl in three conditions:
- closed_book: the question only;
- rag: the question and the 2 sections found by check_rules, as the agent reads them;
- gold: the question and the sections labelled as relevant. The gap between rag and gold is due to
  the search, the errors left in gold are due to the writing.

A larger model then grades them, in two separate requests:
- correctness (correct / partial / wrong), against the reference answer and the labelled sections.
  The judge is not told the condition, and the citations are removed from the answer;
- faithfulness (supported / partly / unsupported), against the sections that the model has read.
  Not defined for closed_book, which reads nothing.

Answers and grades are saved one by one in results/rag_<split>.jsonl: a stopped run restarts where
it stopped. Everything goes to reports/rag_eval_<split>.json at the end. Requests are billed
(MISTRAL_API_KEY, see src/agent/mistral.py).
"""
import argparse
import csv
import json
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.eval.compare_retrievers import paired_diff
from src.eval.retrieval import load_queries
from src.eval.retrieval_metrics import bootstrap_ci
from src.preprocessing.rules_chunking import chunk_by_section

ANSWER_MODEL, JUDGE_MODEL = "mistral-medium-2604", "mistral-large-4-0"
CONDITIONS = ("closed_book", "rag", "gold")
K = 2                                   # sections read, as the agent (AgentConfig.rules_k)
WORKERS = 8
POINTS = {"correct": 1.0, "partial": 0.5, "wrong": 0.0}
SUPPORT = {"supported": 1.0, "partly": 0.5, "unsupported": 0.0}
HUMAN_FILE = Path("data/annotation/rag_human_review.csv")
RULE_ID = re.compile(r"R-[A-Z]+-\d+")

ANSWER_SYSTEM = ("You answer questions about the rules of a simplified version of the Yu-Gi-Oh! "
                 "Trading Card Game, played with two starter decks. Answer in one to three short "
                 "sentences, in plain text. Start with the direct answer.")
ANSWER_RAG = ("Use only the rule sections given with the question, and cite the ones you use by "
              "their ID in square brackets, for example [R-ABC-01]. If they do not contain the "
              "answer, say so.")
JUDGE_CORRECT = ("You grade answers to rules questions about a simplified version of the Yu-Gi-Oh! "
                 "card game. The reference answer and the rule sections are the truth, even where "
                 "the official game differs.\n"
                 "- correct: gives the same answer as the reference, and nothing in it contradicts "
                 "the rule sections. Fewer or more details are fine: a statement that the "
                 "sections do not mention is not a contradiction, nor is a shorter wording.\n"
                 "- partial: the main answer is right but an important part of the reference is "
                 "missing, or a secondary statement contradicts the rule sections.\n"
                 "- wrong: the main answer contradicts the reference, or the question is not "
                 "answered.")
JUDGE_FAITHFUL = ("You check whether an answer is supported by the rule sections its author has "
                  "read. Do not judge whether it is true: only whether the sections say it or "
                  "directly imply it.\n"
                  "- supported: every statement is supported. An answer that only says that the "
                  "sections do not contain the information is supported if this is so.\n"
                  "- partly: the main statement is supported, another one is not.\n"
                  "- unsupported: the main statement is not in the sections, or contradicts them.")


def sections_text(ids, rules) -> str:
    return "\n\n".join(f"[{i}] {rules[i]['title']}\n{rules[i]['text']}" for i in ids)


def answer_messages(question: str, ids: list[str], rules: dict) -> list[dict]:
    system = ANSWER_SYSTEM + (" " + ANSWER_RAG if ids else "")
    user = (f"Rule sections:\n{sections_text(ids, rules)}\n\n" if ids else "") + f"Question: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def without_citations(answer: str) -> str:
    """The answer without its rule IDs, which would tell the judge the condition."""
    text = re.sub(r"\s*[\[(][^\[\]()]*R-[A-Z]+-\d+[^\[\]()]*[\])]", "", answer)
    return RULE_ID.sub("the rules", text).strip()


def judge(llm, system: str, user: str, grades: dict) -> dict:
    schema = {"type": "object", "additionalProperties": False, "required": ["reason", "grade"],
              "properties": {"reason": {"type": "string", "description": "one sentence"},
                             "grade": {"type": "string", "enum": list(grades)}}}
    for seed in range(4):       # a grade cut before its end (rare) is asked again
        raw, _ = llm.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            reasoning_effort="low", max_tokens=4000, random_seed=seed, response_format={
                "type": "json_schema",
                "json_schema": {"name": "grade", "schema": schema, "strict": True}})
        try:
            res = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if res.get("grade") in grades:
            return res
    raise ValueError(f"no grade: {raw[:200]!r}")


def grade_correctness(llm, q: dict, answer: str, rules: dict) -> dict:
    return judge(llm, JUDGE_CORRECT,
                 f"Rule sections:\n{sections_text(q['relevant_chunk_ids'], rules)}\n\n"
                 f"Question: {q['question']}\nReference answer: {q['reference_answer']}\n\n"
                 f"Answer to grade: {without_citations(answer)}", POINTS)


def one(q: dict, condition: str, read: list[str], rules: dict, writer, grader) -> dict:
    answer, usage = writer.chat(answer_messages(q["question"], read, rules), max_tokens=300)
    answer = answer.strip()
    row = {"qid": q["qid"], "condition": condition, "question": q["question"],
           "query_type": q["query_type"], "reference": q["reference_answer"],
           "relevant": q["relevant_chunk_ids"], "read": read, "answer": answer,
           "cited": sorted(set(RULE_ID.findall(answer))), "answer_tokens": usage["completion_tokens"],
           "prompt_tokens": usage["prompt_tokens"],
           "correctness": grade_correctness(grader, q, answer, rules)}
    if read:
        row["faithfulness"] = judge(grader, JUDGE_FAITHFUL,
                                    f"Rule sections read:\n{sections_text(read, rules)}\n\n"
                                    f"Question: {q['question']}\nAnswer: {answer}", SUPPORT)
    return row


def differs_from_official(q: dict, rules: dict) -> bool:
    """The answer depends on a rule that this game simplifies: closed-book knowledge can be right
    about the official game and wrong here."""
    return (q["query_type"] == "simplification"
            or any("**Simplification" in rules[i]["text"] for i in q["relevant_chunk_ids"]))


def summarize(rows: list[dict], simplified: set[str]) -> dict:
    by = {c: {r["qid"]: r for r in rows if r["condition"] == c} for c in CONDITIONS}
    qids = sorted(by["closed_book"])
    out = {"answer_model": ANSWER_MODEL, "judge_model": JUDGE_MODEL, "k": K, "n": len(qids)}

    def points(c, ids=qids):
        return [POINTS[by[c][q]["correctness"]["grade"]] for q in ids]

    for c in CONDITIONS:
        rs = [by[c][q] for q in qids]
        full = [float(p == 1) for p in points(c)]
        s = {"grades": dict(Counter(r["correctness"]["grade"] for r in rs)),
             "correct": sum(full) / len(full), "correct_ci95": bootstrap_ci(full),
             "score": sum(points(c)) / len(qids)}
        if c != "closed_book":
            f = [SUPPORT[r["faithfulness"]["grade"]] for r in rs]
            s |= {"faithfulness_grades": dict(Counter(r["faithfulness"]["grade"] for r in rs)),
                  "supported": sum(x == 1 for x in f) / len(f),
                  "supported_ci95": bootstrap_ci([float(x == 1) for x in f]),
                  "cites_a_relevant_section": sum(bool(set(r["cited"]) & set(r["relevant"])) for r in rs) / len(rs),
                  "cites_a_section_not_read": sum(bool(set(r["cited"]) - set(r["read"])) for r in rs)}
        for name, ids in (("simplified_rules", [q for q in qids if q in simplified]),
                          ("official_rules", [q for q in qids if q not in simplified])):
            s[name] = {"n": len(ids), "correct": sum(p == 1 for p in points(c, ids)) / max(len(ids), 1)}
        out[c] = s
    out["differences_correct"] = {
        f"{b} - {a}": paired_diff([float(p == 1) for p in points(a)], [float(p == 1) for p in points(b)])
        for a, b in (("closed_book", "rag"), ("rag", "gold"), ("closed_book", "gold"))}
    found = [q for q in qids if set(by["rag"][q]["read"]) & set(by["rag"][q]["relevant"])]
    out["rag_by_search"] = {
        name: {"n": len(ids), "correct": sum(p == 1 for p in points("rag", ids)) / max(len(ids), 1)}
        for name, ids in (("found", found), ("missed", [q for q in qids if q not in found]))}
    return out


def run(split: str) -> dict:
    from src.agent.mistral import MistralLLM
    from src.retrieval.check_rules import check_rules

    rules = {c["id"]: c for c in chunk_by_section()}
    queries = load_queries(split)
    path = Path("results") / f"rag_{split}.jsonl"
    path.parent.mkdir(exist_ok=True)
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    done = {(r["qid"], r["condition"]) for r in rows}
    todo = [(q, c, {"closed_book": lambda: [], "gold": lambda: q["relevant_chunk_ids"],
                    "rag": lambda: [h["id"] for h in check_rules(q["question"], k=K)["results"]]}[c]())
            for q in queries for c in CONDITIONS if (q["qid"], c) not in done]
    if todo:
        writer, grader, lock = MistralLLM(ANSWER_MODEL), MistralLLM(JUDGE_MODEL), threading.Lock()

        def work(item):
            row = one(*item, rules, writer, grader)
            with lock:
                rows.append(row)
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(work, todo))
        print("answers:", writer.usage, "\njudge:  ", grader.usage)
    order = {q["qid"]: i for i, q in enumerate(queries)}
    rows.sort(key=lambda r: (order[r["qid"]], CONDITIONS.index(r["condition"])))
    summary = summarize(rows, {q["qid"] for q in queries if differs_from_official(q, rules)})
    Path(f"reports/rag_eval_{split}.json").write_text(
        json.dumps({"summary": summary, "per_answer": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    return summary


def check_judge() -> None:
    """The judge on dev answers whose grade is known: the reference itself (correct), and the
    reference of another question (wrong)."""
    from src.agent.mistral import MistralLLM
    rules, qs, llm = {c["id"]: c for c in chunk_by_section()}, load_queries("dev"), MistralLLM(JUDGE_MODEL)
    items = [(q, q["reference_answer"], "correct") for q in qs]
    items += [(q, qs[(i + 7) % len(qs)]["reference_answer"], "wrong") for i, q in enumerate(qs)]
    with ThreadPoolExecutor(WORKERS) as pool:
        got = list(pool.map(lambda x: grade_correctness(llm, x[0], x[1], rules), items))
    for expected in ("correct", "wrong"):
        ok = [g["grade"] == expected for g, x in zip(got, items) if x[2] == expected]
        print(f"expected {expected}: {sum(ok)}/{len(ok)}")
    for g, (q, a, expected) in zip(got, items):
        if g["grade"] != expected:
            print(f"  {q['qid']} {g['grade']} instead of {expected}: {q['question']} | {a} | {g['reason']}")


def human_file(seed: int = 42) -> None:
    """30 test answers, 10 per condition, on different questions, without the judge's grades."""
    if HUMAN_FILE.exists():
        raise SystemExit(f"{HUMAN_FILE} exists: it may hold grades, move it first")
    rows = json.loads(Path("reports/rag_eval_test.json").read_text(encoding="utf-8"))["per_answer"]
    rng = random.Random(seed)
    qids = rng.sample(sorted({r["qid"] for r in rows}), 30)
    pick = {(q, CONDITIONS[i % 3]) for i, q in enumerate(qids)}
    chosen = [r for r in rows if (r["qid"], r["condition"]) in pick]
    rng.shuffle(chosen)
    rules = {c["id"]: c for c in chunk_by_section()}
    with HUMAN_FILE.open("w", newline="", encoding="utf-8-sig") as f:       # utf-8-sig: for Excel
        w = csv.writer(f)
        w.writerow(["qid", "question", "reference_answer", "answer", "correctness (correct/partial/wrong)",
                    "sections_read", "faithfulness (supported/partly/unsupported, empty if nothing read)"])
        for r in chosen:
            w.writerow([r["qid"], r["question"], r["reference"], r["answer"], "",
                        sections_text(r["read"], rules), ""])
    print(f"{len(chosen)} answers in {HUMAN_FILE}")


def agreement() -> None:
    from sklearn.metrics import cohen_kappa_score
    rows = json.loads(Path("reports/rag_eval_test.json").read_text(encoding="utf-8"))["per_answer"]
    judge_of = {(r["qid"], r["answer"]): r for r in rows}
    with HUMAN_FILE.open(encoding="utf-8-sig", newline="") as f:
        human = list(csv.DictReader(f))
    for name, grades in (("correctness", POINTS), ("faithfulness", SUPPORT)):
        col = next(c for c in human[0] if c.startswith(name))
        pairs = [(h[col].strip().lower(), judge_of[h["qid"], h["answer"]].get(name, {}).get("grade"))
                 for h in human if h[col].strip()]
        if not pairs:
            print(f"{name}: no human grade yet")
            continue
        assert all(a in grades for a, _ in pairs), f"{name}: grades are {list(grades)}"
        a, b = zip(*[p for p in pairs if p[1]])
        print(f"{name}: {sum(x == y for x, y in zip(a, b))}/{len(a)} equal, "
              f"kappa {cohen_kappa_score(a, b):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["run", "check-judge", "human", "agreement"])
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    a = ap.parse_args()
    if a.command == "run":
        print(json.dumps(run(a.split), indent=1))
    else:
        {"check-judge": check_judge, "human": human_file, "agreement": agreement}[a.command]()


if __name__ == "__main__":
    main()
