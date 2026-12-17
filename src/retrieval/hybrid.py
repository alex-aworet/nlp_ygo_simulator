"""Hybrid retriever: BM25 and dense rankings merged with Reciprocal Rank Fusion (RRF).

BM25 is good when the question uses the rule's own words; dense is good when it
uses other words with the same meaning. RRF keeps the best of both: each rule
gets 1 / (RRF_K + rank) from each ranking, and the two are added. Only ranks
are used, so the very different BM25 and cosine scores need no rescaling.
RRF_K = 60 is the usual value from the original RRF paper (Cormack et al., 2009).
"""

RRF_K = 60
DEPTH = 50  # how many results of each ranking are fused


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers, rrf_k=RRF_K, depth=DEPTH):
        """retrievers: already built retrievers over the same docs (e.g. BM25 and dense)."""
        self.retrievers = retrievers
        self.rrf_k, self.depth = rrf_k, depth

    def search(self, query, k=5):
        fused, docs = {}, {}
        for r in self.retrievers:
            for rank, hit in enumerate(r.search(query, self.depth), start=1):
                fused[hit["id"]] = fused.get(hit["id"], 0.0) + 1.0 / (self.rrf_k + rank)
                docs[hit["id"]] = hit
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [{**docs[i], "score": fused[i]} for i in best]
