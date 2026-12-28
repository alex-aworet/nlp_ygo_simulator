"""Evaluate a retriever of check_rules on the labelled rules questions.

Run from the repository root:
    python -m src.eval.retrieval --retriever bm25 --split dev --seed 42
    python -m src.eval.retrieval --retriever rerank --depth 20 --split dev

Prints MAP@10, nDCG@10, MRR and Recall@1/3/5 (with 95% bootstrap intervals
for MAP and MRR), lists the questions where the first result is wrong, and
saves everything to results/rules_<retriever>_<split>.json.
"""

import argparse
import json
import time
from pathlib import Path

from src.eval.retrieval_metrics import (average_precision, bootstrap_ci, ndcg_at_k,
                                        recall_at_k, reciprocal_rank)
from src.retrieval.check_rules import RETRIEVERS, get_retriever

QUERIES_PATH = Path("data/testsets/rules.jsonl")  # frozen, tag testsets-v2
TOP_N = 10


def load_queries(split, path=QUERIES_PATH):
    queries = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [q for q in queries if split == "all" or q["split"] == split]


def evaluate(retriever_name, split, seed, depth=None):
    retriever = get_retriever(retriever_name)  # built before timing
    if depth is not None:                      # re-ranker only: candidates read per question
        retriever.depth = depth
    retriever.search("warm-up question", TOP_N)  # first call is slower (model start-up): not timed
    rows = []
    for q in load_queries(split):
        start = time.perf_counter()
        hits = retriever.search(q["question"], TOP_N)
        latency_ms = (time.perf_counter() - start) * 1000
        ranked = [h["id"] for h in hits]
        relevant = set(q["relevant_chunk_ids"])
        rows.append({
            "qid": q["qid"], "question": q["question"], "query_type": q["query_type"],
            "relevant": q["relevant_chunk_ids"], "ranked": ranked,
            "ap": average_precision(ranked, relevant, TOP_N),
            "ndcg": ndcg_at_k(ranked, relevant, TOP_N),
            "rr": reciprocal_rank(ranked, relevant),
            "r1": recall_at_k(ranked, relevant, 1),
            "r3": recall_at_k(ranked, relevant, 3),
            "r5": recall_at_k(ranked, relevant, 5),
            "latency_ms": latency_ms,
        })

    def mean(key):
        return sum(r[key] for r in rows) / len(rows)

    summary = {
        "retriever": retriever_name, "split": split, "n_queries": len(rows), "seed": seed,
        "depth": getattr(retriever, "depth", None),
        "MAP@10": mean("ap"), "MAP@10_ci95": bootstrap_ci([r["ap"] for r in rows], seed=seed),
        "nDCG@10": mean("ndcg"),
        "MRR": mean("rr"), "MRR_ci95": bootstrap_ci([r["rr"] for r in rows], seed=seed),
        "Recall@1": mean("r1"), "Recall@3": mean("r3"), "Recall@5": mean("r5"),
        "latency_ms_mean": mean("latency_ms"),
    }
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--retriever", default="bm25", choices=sorted(RETRIEVERS))
    parser.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--depth", type=int, default=None,
                        help="rerank only: number of hybrid candidates the cross-encoder reads")
    args = parser.parse_args()
    if args.depth is not None and args.retriever != "rerank":
        parser.error("--depth only applies to --retriever rerank")

    summary, rows = evaluate(args.retriever, args.split, args.seed, args.depth)

    name = args.retriever + (f"{summary['depth']}" if args.retriever == "rerank" else "")
    print(f"check_rules · retriever={name} · split={args.split} · {summary['n_queries']} questions\n")
    lo, hi = summary["MAP@10_ci95"]
    print(f"  MAP@10    {summary['MAP@10']:.3f}   (95% CI {lo:.3f}-{hi:.3f})")
    print(f"  nDCG@10   {summary['nDCG@10']:.3f}")
    lo, hi = summary["MRR_ci95"]
    print(f"  MRR       {summary['MRR']:.3f}   (95% CI {lo:.3f}-{hi:.3f})")
    print(f"  Recall@1  {summary['Recall@1']:.3f}")
    print(f"  Recall@3  {summary['Recall@3']:.3f}")
    print(f"  Recall@5  {summary['Recall@5']:.3f}")
    print(f"  latency   {summary['latency_ms_mean']:.1f} ms per question\n")

    misses = [r for r in rows if r["rr"] < 1]
    print(f"First result wrong for {len(misses)} questions:")
    for r in misses:
        rank = f"rank {round(1 / r['rr'])}" if r["rr"] else "not in top 10"
        print(f"  {r['qid']} [{r['query_type']}] {r['question']}")
        print(f"      expected {', '.join(r['relevant'])} ({rank}); got {', '.join(r['ranked'][:3])}")

    out = Path("results") / f"rules_{name}_{args.split}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "per_query": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
