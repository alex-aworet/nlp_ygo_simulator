"""check_rules: the agent's tool for questions about the game rules.

The agent asks a question in plain English; the tool returns the most
relevant rule sections of data/rules/RULES.md, each with its stable ID so
the agent can cite it. Output format: docs/tools_contract.md (section 2).

Try it from the repository root:
    python -m src.retrieval.check_rules "how many tributes for a level 7 monster?"
"""

import sys
from functools import lru_cache

from src.preprocessing.rules_chunking import chunk_by_section
from src.retrieval.bm25 import BM25Retriever


def _dense(chunks):
    from src.retrieval.dense import DenseRetriever  # imported only when used (needs torch)
    return DenseRetriever(chunks)


def _hybrid(chunks):
    from src.retrieval.hybrid import HybridRetriever
    return HybridRetriever([get_retriever("bm25"), get_retriever("dense")])


def _rerank(chunks):
    from src.retrieval.rerank import RerankRetriever
    return RerankRetriever(get_retriever("hybrid"))


# Each retriever is built from the rule chunks.
RETRIEVERS = {
    "bm25": BM25Retriever,
    "dense": _dense,
    "hybrid": _hybrid,
    "rerank": _rerank,
}
DEFAULT_RETRIEVER = "rerank"  # best on the dev questions (MAP@10 0.798 vs 0.579 for BM25)


@lru_cache(maxsize=None)
def get_retriever(name=DEFAULT_RETRIEVER):
    """Build the index once per retriever, then reuse it."""
    return RETRIEVERS[name](chunk_by_section())


def check_rules(question, k=2, retriever=DEFAULT_RETRIEVER):
    """Return the k most relevant rules for the question, best first."""
    hits = get_retriever(retriever).search(question, k)
    return {
        "tool": "check_rules",
        "question": question,
        "results": [{"id": h["id"], "title": h["title"], "text": h["text"],
                     "score": round(h["score"], 4)} for h in hits],
    }


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "how many tributes for a level 7 monster?"
    print(f"Question: {question}\n")
    for rank, rule in enumerate(check_rules(question, k=3)["results"], start=1):
        print(f"{rank}. {rule['id']} {rule['title']}  (score {rule['score']:.2f})")
