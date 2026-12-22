### Card Retrieval (`check_card`)

* **Data & EDA:** Full YGOPRODeck card database (`data/export_cards.py`, 14,735 raw cards; EDA in `notebooks/01_cards_eda.ipynb`). Filtering out 231 non-playable entries (`Skill Card`, `Token`, placeholder `"???"`), normalizing line breaks (`\r\n` / `\n`), and dropping non-text fields yields **14,504 playable card documents** (`src/preprocessing/cards.py`).
* **Approaches compared:**
  1. `bm25` (`src/retrieval/bm25_cards.py`) — lexical BM25Okapi baseline.
  2. `dense` (`src/retrieval/dense_cards.py`) — `BAAI/bge-small-en-v1.5` bi-encoder + FAISS `IndexFlatIP`.
  3. `hybrid` (`src/retrieval/hybrid_cards.py`) — BM25 + Dense merged via Reciprocal Rank Fusion ($k=60$).
  4. `rerank` (`src/retrieval/rerank_cards.py`) — Hybrid top-50 re-ranked with `cross-encoder/ms-marco-MiniLM-L-6-v2` (**selected for `check_card`**).
* **Main test results (`data/testsets/cards.jsonl`, `test` split, $n=101$, pool-filtered, `seed=42`):**
  * BM25: MRR **0.6179** | Recall@1 **0.3612** | Recall@10 **0.7696** | 19.1 ms
  * Dense: MRR **0.5848** | Recall@1 **0.3606** | Recall@10 **0.7292** | 13.8 ms
  * Hybrid: MRR **0.6095** | Recall@1 **0.3545** | Recall@10 **0.8143** | 38.7 ms
  * **Hybrid + Rerank:** MRR **0.6972** [0.620, 0.771] | Recall@1 **0.4218** | Recall@10 **0.8641** | 212.5 ms
  * Full breakdown and error analysis: `reports/card_error_analysis.md`.

#### Reproducing Card Retrieval Experiments

```bash
# 1. Download card database (YGOPRODeck API v7)
python data/export_cards.py

# 2. Verify preprocessing pipeline
python -m src.preprocessing.cards

# 3. Evaluate any retriever on the test split (bm25 | dense | hybrid | rerank)
python -m src.eval.card_retrieval --retriever rerank --queries data/testsets/cards.jsonl --split test --use-pool --seed 42 --output reports/card_eval_rerank.json

# 4. Run error analysis summary (BM25 vs Rerank)
python -m src.eval.card_error_analysis