"""BM25 baseline retriever (no external library).

BM25 scores a document by how many query words it contains, giving more
weight to rare words (IDF) and less weight to very long documents.
It is the simple baseline that the neural retrievers must beat.

Same settings as the placeholder in src/agent/lookup.py (Okapi BM25,
k1=1.5, b=0.75, same stopwords), so the baseline we report is the one the
agent uses today.
"""

import math
import re
from collections import Counter

K1, B = 1.5, 0.75

# Function words that carry no meaning for matching. The list is short on purpose:
# words like "not", "can" or "attack" matter in rules questions and must stay.
STOPWORDS = frozenset("""a an the of to in on at for by with and or is are be it its this that
these those as from your you their do does if then so when what which who how""".split())


def tokenize(text):
    """Lowercase words and numbers, markdown and punctuation dropped, stopwords removed.

    "**Level 7** or higher: 2 tributes." -> ["level", "7", "higher", "2", "tributes"]
    """
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class BM25Retriever:
    name = "bm25"

    def __init__(self, docs, text_key="text", k1=K1, b=B):
        """docs: list of dicts; the text to index is docs[i][text_key]."""
        self.docs = docs
        self.k1, self.b = k1, b
        tokens = [tokenize(d[text_key]) for d in docs]
        self.tfs = [Counter(t) for t in tokens]
        self.lengths = [len(t) for t in tokens]
        self.avgdl = sum(self.lengths) / len(tokens)
        df = Counter(w for t in tokens for w in set(t))
        n = len(tokens)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def score(self, query_tokens, i):
        tf, dl = self.tfs[i], self.lengths[i]
        s = 0.0
        for w in query_tokens:
            if tf[w]:
                s += self.idf[w] * tf[w] * (self.k1 + 1) / (
                    tf[w] + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def search(self, query, k=5):
        """Return the k best documents, each with its score, best first."""
        q = tokenize(query)
        scores = [self.score(q, i) for i in range(len(self.docs))]
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [{**self.docs[i], "score": scores[i]} for i in best]
