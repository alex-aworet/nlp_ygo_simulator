"""Dense retriever: compares the meaning of the question and of each rule.

Each text is turned into a vector (an "embedding") by a small pretrained
sentence-embedding model; two texts with the same meaning get close vectors,
even when they share no words ("same attack points" / "equal ATK"). The score
of a rule is the cosine similarity between its vector and the question's.

Model: sentence-transformers/all-MiniLM-L6-v2 (22M parameters, runs on a laptop
CPU), loaded with Hugging Face transformers, as the agent's LLM is.
Search: with 73 rules, an exact dot product over all vectors (numpy) is instant,
so an approximate index such as FAISS would add a dependency and no speed.
"""

import re

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 256  # the model's limit; longer rules are cut (only the longest few)


def clean(text):
    """Drop markdown symbols (**, *, #, `) that carry no meaning for the model."""
    return re.sub(r"[*#`]", "", text)


class TransformerEncoder:
    """Text -> unit-length vector: mean of the token vectors, as the model was trained."""

    def __init__(self, model_name=MODEL_NAME):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval()
        self.model_name = model_name
        self.revision = getattr(self.model.config, "_commit_hash", None)  # exact weights used

    def __call__(self, texts, batch_size=32):
        vectors = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                                       max_length=MAX_TOKENS, return_tensors="pt")
                tokens = self.model(**batch).last_hidden_state          # (batch, tokens, dim)
                mask = batch["attention_mask"].unsqueeze(-1).float()     # ignore padding
                mean = (tokens * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                vectors.append(self.torch.nn.functional.normalize(mean, dim=1).numpy())
        return np.vstack(vectors)


class DenseRetriever:
    name = "dense"

    def __init__(self, docs, text_key="text", encoder=None):
        """docs: list of dicts; encoder: texts -> unit vectors (the model by default)."""
        self.docs = docs
        self.encoder = encoder or TransformerEncoder()
        self.doc_vectors = self.encoder([clean(d[text_key]) for d in docs])   # computed once

    def search(self, query, k=5):
        """Return the k most similar documents, each with its cosine score, best first."""
        q = self.encoder([clean(query)])[0]
        scores = self.doc_vectors @ q
        best = np.argsort(-scores)[:k]
        return [{**self.docs[i], "score": float(scores[i])} for i in best]
