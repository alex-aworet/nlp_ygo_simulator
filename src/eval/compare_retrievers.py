"""Is a retriever really better than another one? Paired comparison on the same test queries.

    python -m src.eval.compare_retrievers

Reads the saved evaluations (reports/rules_eval_*.json, reports/card_eval_*_decks_only.json), so
nothing is searched again. For each query, the difference between the two retrievers is computed;
the 95 % interval comes from resampling the queries (paired bootstrap, 10,000 resamples, seed 42).
An interval that contains 0 means that the difference can come from the choice of the queries.
"""
import json
from pathlib import Path

import numpy as np

REPORTS = Path("reports")
NAMES = ("bm25", "dense", "hybrid", "rerank")
PAIRS = [("bm25", "dense"), ("bm25", "hybrid"), ("bm25", "rerank"), ("hybrid", "rerank")]
TOOLS = {   # tool -> (file, {metric: key of the per-query value})
    "check_rules": ("rules_eval_{}.json", {"MAP@10": "ap", "nDCG@10": "ndcg", "MRR": "rr"}),
    "check_card": ("card_eval_{}_decks_only.json", {"MRR": "rr", "Recall@10": "recall@10"}),
}


def paired_diff(a: list[float], b: list[float], n: int = 10_000, seed: int = 42):
    """Mean of b - a over the same queries, and its 95 % interval."""
    d = np.asarray(b, float) - np.asarray(a, float)
    means = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def table(tool: str) -> str:
    file, metrics = TOOLS[tool]
    rows = {n: {r["qid"]: r for r in json.loads((REPORTS / file.format(n)).read_text(
        encoding="utf-8"))["per_query"]} for n in NAMES}
    qids = list(rows["bm25"])
    assert all(set(r) == set(qids) for r in rows.values()), f"{tool}: not the same queries"
    out = [f"{tool} ({len(qids)} queries)", "",
           "| Comparison | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
    for a, b in PAIRS:
        cells = []
        for key in metrics.values():
            m, lo, hi = paired_diff(*([rows[n][q][key] for q in qids] for n in (a, b)))
            cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (" *" if lo > 0 or hi < 0 else ""))
        out.append(f"| {b} - {a} | " + " | ".join(cells) + " |")
    return "\n".join(out + ["", "\\* the interval does not contain 0", ""])


if __name__ == "__main__":
    for tool in TOOLS:
        print(table(tool))
