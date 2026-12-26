"""Reproducible card retrieval evaluation harness (check_card).

Reads a JSONL query file (e.g. testsets/cards.jsonl) and evaluates a card
retriever using MRR (with 95% bootstrap CI), Recall@1/5/10, per-query-type
breakdowns, and mean latency.

Examples:
    python -m src.eval.card_retrieval --retriever bm25 --split dev --seed 42
    python -m src.eval.card_retrieval --retriever bm25 --split dev --use-pool --seed 42
    python -m src.eval.card_retrieval --retriever rerank --split test --use-pool --decks-only
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.retrieval.base import CardRetriever


def load_jsonl_queries(path: Path, split: str = "dev") -> list[dict[str, Any]]:
    """Load queries from a JSONL file and optionally filter by split."""
    queries: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if split == "all" or item.get("split") == split:
                queries.append(item)
    return queries


def load_deck_pools(decks_dir: Path) -> dict[str, set[int]]:
    """Load card ID sets for each deck JSON found in decks_dir (e.g. yugi, kaiba)."""
    pools: dict[str, set[int]] = {}
    if not decks_dir.exists():
        return pools
    for json_file in decks_dir.glob("*.json"):
        cards = json.loads(json_file.read_text(encoding="utf-8"))
        pools[json_file.stem.lower()] = {int(c["id"]) for c in cards}
    return pools


def reciprocal_rank(retrieved_ids: list[int], relevant_ids: set[int]) -> float:
    """Return 1/rank of the first relevant card, or 0.0 if not found."""
    for rank, card_id in enumerate(retrieved_ids, start=1):
        if card_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def recall_at_k(retrieved_ids: list[int], relevant_ids: set[int], k: int) -> float:
    """Return fraction of relevant cards present in the top-k results."""
    if not relevant_ids:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def bootstrap_ci(
    values: list[float],
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute a 95% percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[indices].mean(axis=1)
    low = float(np.percentile(means, 100 * (alpha / 2)))
    high = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return (low, high)


def build_card_retriever(retriever_name: str, cards_path: Path | str) -> CardRetriever:
    """Lazy factory so BM25 runs without loading neural dependencies."""
    if retriever_name == "bm25":
        from src.retrieval.bm25_cards import BM25CardRetriever

        return BM25CardRetriever.from_json(cards_path)
    if retriever_name == "dense":
        from src.retrieval.dense_cards import DenseCardRetriever

        return DenseCardRetriever.from_json(cards_path)
    if retriever_name == "hybrid":
        from src.retrieval.hybrid_cards import HybridCardRetriever

        return HybridCardRetriever.from_json(cards_path)
    if retriever_name == "rerank":
        from src.retrieval.rerank_cards import RerankCardRetriever

        return RerankCardRetriever.from_json(cards_path)
    raise ValueError(f"Unknown card retriever: {retriever_name}")


def evaluate_card_retriever(
    retriever: CardRetriever,
    queries: list[dict[str, Any]],
    ks: tuple[int, ...] = (1, 5, 10),
    seed: int = 42,
    pools: dict[str, set[int]] | None = None,
) -> dict[str, Any]:
    """Evaluate a retriever over the full database or filtered by deck pool."""
    max_k = max(ks)
    rr_scores: list[float] = []
    recalls: dict[int, list[float]] = {k: [] for k in ks}
    latencies_ms: list[float] = []
    by_type: dict[str, list[float]] = defaultdict(list)
    per_query: list[dict[str, Any]] = []
    llm_drafted_count = 0

    for item in queries:
        query_text = item["query"]
        relevant = {int(cid) for cid in item["relevant_ids"]}
        qtype = str(item.get("type", "unknown"))
        if item.get("llm_drafted"):
            llm_drafted_count += 1

        pool_name = str(item.get("pool", "")).lower()
        filters = None
        if pools and pool_name in pools:
            filters = {"card_ids": pools[pool_name]}

        t0 = time.perf_counter()
        results = retriever.search(query_text, top_k=max_k, filters=filters)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        retrieved_ids = [r.card_id for r in results]
        rr = reciprocal_rank(retrieved_ids, relevant)
        rr_scores.append(rr)
        by_type[qtype].append(rr)
        latencies_ms.append(elapsed_ms)

        q_recalls = {}
        for k in ks:
            r_k = recall_at_k(retrieved_ids, relevant, k)
            recalls[k].append(r_k)
            q_recalls[f"recall@{k}"] = r_k

        per_query.append(
            {
                "qid": item.get("qid"),
                "query": query_text,
                "type": qtype,
                "pool": item.get("pool"),
                "llm_drafted": bool(item.get("llm_drafted", False)),
                "relevant_ids": sorted(relevant),
                "top5_ids": retrieved_ids[:5],
                "top5_names": [r.name for r in results[:5]],
                "rr": round(rr, 4),
                **{k_name: round(v, 4) for k_name, v in q_recalls.items()},
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    mrr = float(np.mean(rr_scores)) if rr_scores else 0.0
    mrr_ci = bootstrap_ci(rr_scores, seed=seed)
    n_total = len(queries)

    return {
        "retriever": retriever.name,
        "num_queries": n_total,
        "use_pool": pools is not None,
        "llm_drafted_count": llm_drafted_count,
        "llm_drafted_pct": round(100.0 * llm_drafted_count / n_total, 1) if n_total else 0.0,
        "mrr": round(mrr, 4),
        "mrr_ci95": [round(mrr_ci[0], 4), round(mrr_ci[1], 4)],
        **{
            f"recall@{k}": round(float(np.mean(recalls[k])), 4) if recalls[k] else 0.0
            for k in ks
        },
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
        "mrr_by_type": {
            qtype: {
                "count": len(vals),
                "mrr": round(float(np.mean(vals)), 4),
            }
            for qtype, vals in sorted(by_type.items())
        },
        "per_query": per_query,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate card retrieval models.")
    parser.add_argument(
        "--retriever",
        choices=["bm25", "dense", "hybrid", "rerank"],
        required=True,
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=Path("data/testsets/cards.jsonl"),
        help="Path to labelled card queries JSONL.",
    )
    parser.add_argument(
        "--split",
        choices=["dev", "test", "all"],
        default="dev",
        help="Dataset split to evaluate (default: dev; use test only for final eval).",
    )
    parser.add_argument("--cards", type=Path, default=Path("data/cards.json"))
    parser.add_argument(
        "--use-pool",
        action="store_true",
        help="Filter retrieval candidates to the query's deck pool (data/decks/<pool>.json).",
    )
    parser.add_argument("--decks-dir", type=Path, default=Path("data/decks"))
    parser.add_argument(
        "--decks-only",
        action="store_true",
        help="Index only the cards of the deck files (the index the duel agent uses).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON path to save detailed per-query results.",
    )
    args = parser.parse_args()

    queries = load_jsonl_queries(args.queries, split=args.split)
    if not queries:
        raise SystemExit(f"No queries found in {args.queries} for split='{args.split}'.")

    pools = load_deck_pools(args.decks_dir) if args.use_pool else None
    if args.use_pool and not pools:
        raise SystemExit(f"No deck JSON files found in {args.decks_dir}.")

    if args.decks_only:
        from src.retrieval.check_card import deck_documents, retriever_from_documents

        docs = deck_documents(args.cards, args.decks_dir)
        retriever = retriever_from_documents(args.retriever, docs)
    else:
        retriever = build_card_retriever(args.retriever, args.cards)
    report = evaluate_card_retriever(retriever, queries, seed=args.seed, pools=pools)

    mode = "pool-filtered" if args.use_pool else "full-db"
    if args.decks_only:
        mode += ", decks-only index"
    print(
        f"\n=== Card Retrieval: {report['retriever']} ({mode}) "
        f"| split={args.split} | n={report['num_queries']} "
        f"(LLM-drafted: {report['llm_drafted_count']} / {report['llm_drafted_pct']}%) ==="
    )
    print(
        f"MRR       : {report['mrr']:.4f}  "
        f"(95% CI: [{report['mrr_ci95'][0]:.4f}, {report['mrr_ci95'][1]:.4f}])"
    )
    print(f"Recall@1  : {report['recall@1']:.4f}")
    print(f"Recall@5  : {report['recall@5']:.4f}")
    print(f"Recall@10 : {report['recall@10']:.4f}")
    print(f"Latency   : {report['mean_latency_ms']:.2f} ms/query")

    print("\nMRR by query type:")
    for qtype, stats in report["mrr_by_type"].items():
        print(f"  {qtype:<20} n={stats['count']:<4} MRR={stats['mrr']:.4f}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved detailed report to {args.output}")


if __name__ == "__main__":
    main()