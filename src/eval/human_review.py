"""The page used to annotate by hand: 30 RAG answers and 30 card queries.

    python -m src.eval.human_review        # writes results/annotation/human_review.html

Open the page in a browser: nothing is sent, the progress is kept by the browser. It shows neither
the grades of the judge nor the existing labels of the card queries. Each tab downloads one file, to
move to data/annotation/:
- rag_human_review.jsonl, then `python -m src.eval.rag_faithfulness agreement`
- cards_second_annotation.jsonl, then `python -m src.eval.annotation kappa
  --a data/annotation/queries/cards.jsonl --b data/annotation/cards_second_annotation.jsonl`

The page holds card texts, so it stays out of git like data/cards.json.
"""
import json
from pathlib import Path

from src.eval.annotation import QUERY_DIR, blind, load_jsonl, load_pools
from src.eval.rag_faithfulness import human_sample, sections_text
from src.preprocessing.rules_chunking import chunk_by_section

TEMPLATE = Path(__file__).with_suffix(".html")
OUT = Path("results/annotation/human_review.html")


def card_entry(c: dict) -> dict:
    line = c["type"]
    if "Monster" in c["type"]:
        line += (f" · {c.get('attribute')} · {c.get('race')} · Level {c.get('level')} · "
                 f"ATK {c.get('atk')} / DEF {c.get('def')}")
    elif c.get("race"):
        line += f" · {c['race']}"
    return {"id": c["id"], "name": c["name"], "line": line, "text": c["desc"]}


def page_data() -> dict:
    rules = {c["id"]: c for c in chunk_by_section()}
    return {
        "rag": [{"qid": r["qid"], "question": r["question"], "reference": r["reference"],
                 "answer": r["answer"], "read": sections_text(r["read"], rules),
                 "truth": sections_text(r["relevant"], rules)} for r in human_sample()],
        "cards": [{k: r[k] for k in ("qid", "query", "pool")}
                  for r in blind(load_jsonl(QUERY_DIR / "cards.jsonl"), 30)],
        "pools": {name: [card_entry(c) for c in sorted(pool.values(), key=lambda c: (c["type"], c["name"]))]
                  for name, pool in load_pools().items()}}


def main():
    data = json.dumps(page_data(), ensure_ascii=False).replace("</", "<\\/")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/", data), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
