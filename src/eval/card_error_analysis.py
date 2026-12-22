"""Error analysis helper comparing BM25 and Rerank card retrieval reports."""

from __future__ import annotations

import json
from pathlib import Path


def load_id_to_name(cards_path: Path = Path("data/cards.json")) -> dict[int, str]:
    raw = json.loads(cards_path.read_text(encoding="utf-8"))
    entries = raw["data"] if isinstance(raw, dict) and "data" in raw else raw
    return {int(c["id"]): str(c["name"]) for c in entries}


def main() -> None:
    id_to_name = load_id_to_name()
    bm25 = json.loads(Path("reports/card_eval_bm25.json").read_text(encoding="utf-8"))["per_query"]
    rerank = json.loads(Path("reports/card_eval_rerank.json").read_text(encoding="utf-8"))["per_query"]

    print("=== WORST RERANK FAILURES BY QUERY TYPE ===")
    for qtype in ["attribute", "descriptive", "functional", "name"]:
        failures = sorted(
            [q for q in rerank if q["type"] == qtype and q["rr"] < 0.5],
            key=lambda x: x["rr"],
        )[:3]
        print(f"\n--- {qtype.upper()} (showing {len(failures)}) ---")
        for q in failures:
            expected_names = [id_to_name.get(cid, str(cid)) for cid in q["relevant_ids"]]
            print(f"{q['qid']} | RR={q['rr']} | pool={q['pool']} | Q: {q['query']}")
            print(f"   Expected : {expected_names}")
            print(f"   Got top3 : {q['top5_names'][:3]}")

    print("\n=== BIGGEST WINS: RERANK OVER BM25 ===")
    wins = [
        (b, r) for b, r in zip(bm25, rerank) if (r["rr"] - b["rr"]) >= 0.5
    ]
    wins.sort(key=lambda pair: pair[1]["rr"] - pair[0]["rr"], reverse=True)
    for b, r in wins[:5]:
        expected_names = [id_to_name.get(cid, str(cid)) for cid in r["relevant_ids"]]
        print(f"\n{r['qid']} ({r['type']}) | BM25 RR={b['rr']} -> Rerank RR={r['rr']} | Q: {r['query']}")
        print(f"   Expected    : {expected_names}")
        print(f"   BM25 top1   : {b['top5_names'][0]}")
        print(f"   Rerank top1 : {r['top5_names'][0]}")


if __name__ == "__main__":
    main()