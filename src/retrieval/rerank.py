"""Re-ranker: a cross-encoder reads the question and each candidate rule together.

The hybrid retriever proposes the best DEPTH rules quickly. The cross-encoder then
reads each (question, rule) pair as one input and gives it a relevance score, which
is slower but more precise than comparing two separate vectors: it can see which
words of the question match which words of the rule. The candidates are sorted by
this score.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (22M parameters, trained to rank
passages for search questions), loaded with Hugging Face transformers.
"""

from src.retrieval.dense import clean

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Candidates taken from the hybrid retriever. Chosen on the dev questions: 10, 20 and 30 give
# the same Recall@1 (0.619) and MAP@10 0.798 / 0.809 / 0.809, at 301 / 876 / 1426 ms per question
# on a laptop CPU. 10 keeps a wide margin under the 1 s limit of docs/tools_contract.md.
DEPTH = 10
MAX_TOKENS = 512  # question + rule together


class CrossEncoderScorer:
    """(question, [rule texts]) -> one relevance score per rule (higher is better)."""

    def __init__(self, model_name=MODEL_NAME):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        # The weights are read in place in the file, at an address that can be misaligned: on an
        # Apple CPU every score was then NaN and the re-ranker changed nothing. A copy is aligned.
        for p in self.model.parameters():
            p.data = p.data.clone()
        self.model_name = model_name
        self.revision = getattr(self.model.config, "_commit_hash", None)  # exact weights used

    def __call__(self, question, texts, batch_size=16):
        scores = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                part = texts[i:i + batch_size]
                batch = self.tokenizer([question] * len(part), part, padding=True,
                                       truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
                scores.extend(self.model(**batch).logits[:, 0].tolist())
        if any(s != s for s in scores):     # NaN: sorting would silently keep the hybrid order
            raise RuntimeError("the re-ranker gave NaN scores")
        return scores


class RerankRetriever:
    name = "rerank"

    def __init__(self, first_stage, scorer=None, depth=DEPTH):
        """first_stage: a built retriever (the hybrid one); scorer: the cross-encoder by default."""
        self.first_stage = first_stage
        self.scorer = scorer or CrossEncoderScorer()
        self.depth = depth

    def search(self, query, k=5):
        """Re-rank the first `depth` candidates; if k > depth, the next ones keep their first-stage order."""
        candidates = self.first_stage.search(query, max(self.depth, k))
        head, tail = candidates[:self.depth], candidates[self.depth:]
        scores = self.scorer(clean(query), [clean(c["text"]) for c in head])
        order = sorted(range(len(head)), key=lambda i: scores[i], reverse=True)
        reranked = [{**head[i], "score": float(scores[i])} for i in order]
        lowest = min((r["score"] for r in reranked), default=0.0)
        rest = [{**c, "score": lowest - 1 - j} for j, c in enumerate(tail)]  # stay below the re-ranked ones
        return (reranked + rest)[:k]
