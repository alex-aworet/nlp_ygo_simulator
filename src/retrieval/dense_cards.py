"""Dense bi-encoder retriever using SentenceTransformers and FAISS."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
# torch (through sentence_transformers) must be loaded before faiss: both ship their own OpenMP
# runtime, and when faiss's is initialised first, torch later crashes the process (segmentation
# fault on macOS as soon as the agent's or the rules' models run after a card search).
from sentence_transformers import SentenceTransformer  # noqa: I001  (order matters, see above)
import faiss  # noqa: E402

from src.preprocessing.cards import CardDocument, load_and_preprocess_cards
from src.retrieval.base import RetrievalResult, matches_filters

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_INDEX_DIR = Path("data/indexes/dense_bge_small")


class DenseCardRetriever:
    """Bi-encoder + FAISS cosine-similarity retriever over card documents."""

    name = "dense"

    def __init__(
        self,
        documents: list[CardDocument],
        model_name: str = DEFAULT_MODEL_NAME,
        index_dir: Path | str | None = DEFAULT_INDEX_DIR,
        batch_size: int = 128,
    ) -> None:
        self.documents = documents
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.index_dir = Path(index_dir) if index_dir is not None else None

        self._index = self._load_or_build_index(batch_size=batch_size)

    @classmethod
    def from_json(
        cls,
        json_path: Path | str = "data/cards.json",
        model_name: str = DEFAULT_MODEL_NAME,
        index_dir: Path | str | None = DEFAULT_INDEX_DIR,
        batch_size: int = 128,
    ) -> DenseCardRetriever:
        docs = load_and_preprocess_cards(json_path)
        return cls(docs, model_name=model_name, index_dir=index_dir, batch_size=batch_size)

    def _load_or_build_index(self, batch_size: int) -> faiss.IndexFlatIP:
        """Load cached FAISS index if metadata matches; otherwise encode and cache."""
        if self.index_dir is not None:
            index_path = self.index_dir / "cards.faiss"
            meta_path = self.index_dir / "meta.json"
            if index_path.exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (
                    meta.get("model_name") == self.model_name
                    and meta.get("num_docs") == len(self.documents)
                ):
                    return faiss.read_index(str(index_path))

        texts = [doc.text for doc in self.documents]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        if self.index_dir is not None:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            faiss.write_index(index, str(self.index_dir / "cards.faiss"))
            meta = {
                "model_name": self.model_name,
                "num_docs": len(self.documents),
                "dim": dim,
            }
            (self.index_dir / "meta.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )

        return index

    def _encode_query(self, query: str) -> np.ndarray:
        """Encode a single query (with BGE retrieval instruction when applicable)."""
        prompt = query
        if "bge-" in self.model_name.lower():
            prompt = f"Represent this sentence for searching relevant passages: {query}"
        vec = self.model.encode(
            [prompt],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")
        return vec

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        if not query.strip():
            return []

        q_vec = self._encode_query(query)

        if not filters:
            k = min(top_k, len(self.documents))
            scores, indices = self._index.search(q_vec, k)
            return [
                self._to_result(int(idx), float(score))
                for score, idx in zip(scores[0], indices[0])
                if idx >= 0
            ]

        # Filtered search: retrieve ranked pool and keep matching cards
        # If card_ids is small (e.g. a 40-card deck), score only valid candidates directly.
        valid_indices = [
            idx for idx, doc in enumerate(self.documents) if matches_filters(doc, filters)
        ]
        if not valid_indices:
            return []

        valid_vecs = np.vstack([self._index.reconstruct(i) for i in valid_indices])
        sims = (valid_vecs @ q_vec[0]).astype(float)
        order = np.argsort(sims)[::-1][:top_k]
        return [
            self._to_result(valid_indices[i], float(sims[i]))
            for i in order
        ]

    def _to_result(self, idx: int, score: float) -> RetrievalResult:
        doc = self.documents[idx]
        return RetrievalResult(
            card_id=doc.card_id,
            name=doc.name,
            score=score,
            kind=doc.kind,
            card_type=doc.card_type,
            text=doc.text,
        )


if __name__ == "__main__":
    retriever = DenseCardRetriever.from_json("data/cards.json")
    test_queries = [
        "trap that destroys a monster when it is summoned",
        "spell that destroys all monsters on the field",
        "special summon a monster from either graveyard",
    ]
    for q in test_queries:
        print(f"\nQuery: {q}")
        for rank, hit in enumerate(retriever.search(q, top_k=5), start=1):
            print(f"  {rank}. [{hit.card_id}] {hit.name} ({hit.kind}) — score={hit.score:.4f}")