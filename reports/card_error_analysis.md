# Card Retrieval (`check_card`) — Results & Error Analysis

## 1. Test-Set Benchmark (`test` split, $n = 101$, pool-filtered, `seed = 42`)

All four approaches were evaluated on the held-out `test` split of `data/testsets/cards.jsonl` (101 queries, 100% LLM-drafted, pool-filtered to the target deck `yugi` or `kaiba`), over the 14,504 preprocessed playable cards from YGOPRODeck.

### Global Metrics

| Approach | MRR [95% Bootstrap CI] | Recall@1 | Recall@5 | Recall@10 | Latency (ms) | Model Size | Compute Cost | Interpretability |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. BM25** (baseline) | 0.6179 [0.5384, 0.7014] | 0.3612 | 0.6312 | 0.7696 | 19.14 | 0 MB | CPU only | High (exact lexical term weights) |
| **2. Dense** (`BAAI/bge-small-en-v1.5` + FAISS) | 0.5848 [0.5067, 0.6654] | 0.3606 | 0.5965 | 0.7292 | **13.79** | ~133 MB | CPU / 1-time index | Low (dense cosine similarity) |
| **3. Hybrid** (BM25 + Dense RRF, $k=60$) | 0.6095 [0.5331, 0.6877] | 0.3545 | 0.6787 | 0.8143 | 38.65 | ~133 MB | CPU only | Medium (rank fusion) |
| **4. Hybrid + Rerank** (`ms-marco-MiniLM-L-6-v2`, top 50) | **0.6972 [0.6201, 0.7709]** | **0.4218** | **0.7377** | **0.8641** | 212.52 | ~224 MB | CPU (top-50 cross-enc.) | Low (joint query–card attention) |

### MRR Breakdown by Query Type

| Approach | `attribute` ($n=35$) | `descriptive` ($n=25$) | `functional` ($n=31$) | `name` ($n=10$) |
| :--- | :--- | :--- | :--- | :--- |
| **BM25** | **0.7857** | 0.6170 | 0.3382 | 0.9000 |
| **Dense** | 0.5296 | 0.6894 | 0.4290 | **1.0000** |
| **Hybrid (RRF)** | 0.6413 | 0.7070 | 0.3971 | 0.9125 |
| **Hybrid + Rerank** | 0.7329 | **0.8163** | **0.4634** | **1.0000** |

### Model Selection Decision
We select **Hybrid + Cross-Encoder Rerank** for `check_card`. It outperforms the BM25 baseline on every global metric (**+0.0793 MRR**, **+0.0606 Recall@1**, **+0.0945 Recall@10**), achieves perfect retrieval on `name` queries (**1.0000 MRR**), and yields major gains on `descriptive` (**+0.1993**) and `functional` (**+0.1252**) queries. Its ~212 ms query latency is negligible relative to LLM inference time in a turn-based duel.

---

### Index of the two decks (what the agent uses)

The numbers above search the 14,504 cards, then keep those of the deck. The agent now searches an
index with only the 71 cards of the two decks (`--decks-only`). The filter was already applied before the
ranking, so the dense and re-ranker results do not change. Only BM25 changes, because the rarity of
a word is now counted in the decks, and the hybrid with it. Same 101 test queries:

| Method | MRR [95 % CI] | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|---|
| BM25 (baseline) | 0.584 [0.510, 0.664] | 0.360 | 0.633 | 0.780 |
| Dense (bge-small-en-v1.5) | 0.585 [0.507, 0.665] | 0.361 | 0.597 | 0.729 |
| Hybrid (BM25 + dense, RRF) | 0.618 [0.536, 0.698] | 0.360 | 0.639 | 0.827 |
| **Hybrid + re-ranker** (50 candidates) | 0.697 [0.620, 0.771] | 0.422 | 0.738 | 0.864 |

Difference between two methods on the same queries, with its 95 % interval
(`python -m src.eval.compare_retrievers`):

| Comparison | MRR | Recall@10 |
|---|---|---|
| dense - bm25 | +0.001 [-0.086, +0.088] | -0.051 [-0.128, +0.027] |
| hybrid - bm25 | +0.033 [-0.025, +0.091] | +0.047 [-0.009, +0.106] |
| rerank - bm25 | +0.113 [+0.044, +0.184] * | +0.084 [+0.041, +0.134] * |
| rerank - hybrid | +0.080 [+0.013, +0.149] * | +0.037 [-0.002, +0.078] |

\* the interval does not contain 0

The re-ranker is better than BM25 on both metrics, and better than the hybrid on MRR. Dense and hybrid
are not shown to be better than BM25.

---

## 2. Where Rerank Wins Over BM25

* **Tokenization / spacing mismatches (`name`):**
  * `c-042` — *"judgeman"* → Expected: *Judge Man*. BM25 fails (`RR=0.0`, returns *Uraby*) because `"judgeman"` does not match `"judge"` + `"man"`. Rerank ranks *Judge Man* 1st (`RR=1.0`).
* **Low-overlap semantic paraphrases (`descriptive`):**
  * `c-058` — *"spell whose only job is getting rid of a trap"* → Expected: *Remove Trap* (`BM25 RR=0.0` → `Rerank RR=1.0`).
  * `c-067` — *"trap that keeps monsters alive through every fight until the turn is over"* → Expected: *Waboku* (`BM25 RR=0.0` → `Rerank RR=1.0`), despite almost zero lexical overlap with Waboku's official text.
* **Strategic combat intent (`functional`):**
  * `c-012` — *"what could stop my monster from winning a fight when I attack"* and `c-142` — *"what can the opponent use to make their monster survive my attack"* → BM25 misses (`RR=0.125`), while Rerank promotes *Two-Pronged Attack* to rank 1 (`RR=1.0`).

---

## 3. Error Analysis by Query Type (`Hybrid + Rerank`)

### 1. `attribute` Queries (MRR = 0.7329)
* **Examples:**
  * `c-084` (`RR=0.0`): *"monsters with less than 1000 ATK"* — Expected: *Night Assailant*, *Kaibaman*. Got: *Trap Hole*, *Reinforcements*, *Mysterious Puppeteer*.
  * `c-115` (`RR=0.1667`): *"monsters whose DEF is higher than their ATK"* — Expected: *Giant Soldier of Stone*, *Wall of Illusion*, etc. Got: *Book of Secret Arts*, *Yami*, *Sword of Dark Destruction*.
  * `c-037` (`RR=0.2`): *"level 7 monsters that need two tributes"* — Expected: *Gaia The Fierce Knight*, *Dark Magician*. Got: *Soul Exchange*, *Two-Pronged Attack*.
* **Root Causes:**
  1. **No numeric comparison in text embeddings:** *Trap Hole* ranks #1 for *"less than 1000 ATK"* because its effect explicitly contains the tokens `"1000"` and `"ATK"` (*"with 1000 or more ATK"*). Similarly, equip/field spells mentioning `"ATK"` and `"DEF"` outrank vanilla monsters whose stats are simply digits.
  2. **Implicit game rules:** Monster cards do not state *"needs two tributes"* in their text, whereas *Soul Exchange* and *Two-Pronged Attack* explicitly contain the word `"Tribute"`.

### 2. `descriptive` Queries (MRR = 0.8163)
* **Examples:**
  * `c-063` (`RR=0.125`): *"card that lets the opponent reuse a monster from my discard pile"* — Expected: *Monster Reborn*. Got: *Night Assailant*, *Two-Pronged Attack*, *Trap Hole*.
  * `c-074` (`RR=0.2`): *"small monster that takes out a creature of your choice once it is revealed"* — Expected: *Man-Eater Bug*. Got: *Fissure*, *Two-Pronged Attack*, *Waboku*.
  * `c-055` (`RR=0.25`): *"spell that wipes out every monster, mine and the opponent's"* — Expected: *Dark Hole*. Got: *Fissure*, *Two-Pronged Attack*, *Trap Hole*.
* **Root Causes:**
  1. **Domain vocabulary mismatch:** Everyday TCG phrasing (*"discard pile"*, *"revealed"*, *"creature"*) differs from Konami's Problem-Solving Card Text (*"GY"*, *"FLIP:"*, *"monster"*).
  2. **Terse classic card texts:** *Dark Hole*'s entire effect is 6 words (*"Destroy all monsters on the field."*), giving fewer matching signals than longer destruction cards.

### 3. `functional` Queries (MRR = 0.4634 — hardest category)
* **Examples:**
  * `c-116` (`RR=0.0`): *"can the opponent summon a monster my Dark Magician (2500 ATK) cannot beat in battle"* — Expected: *Blue-Eyes White Dragon*.
  * `c-123` (`RR=0.0`): *"which opponent monsters would survive an attack from my Gaia The Fierce Knight (2300 ATK) in defense position"* — Expected: *Blue-Eyes White Dragon*.
  * `c-130` (`RR=0.0`): *"what can the opponent use to clear my whole backrow at once"* — Expected: *Giant Trunade*.
* **Root Causes:**
  1. **Multi-step numerical reasoning:** Finding a monster with $\text{ATK} \ge 2500$ or $\text{DEF} > 2300$ requires structured numeric filtering, not semantic text similarity—especially for Normal Monsters (*Blue-Eyes White Dragon*) whose description is lore flavor text rather than combat rules.
  2. **Community jargon:** *"backrow"* refers to Spell & Trap Zones, a term absent from official card texts.

### 4. `name` Queries (MRR = 1.0000)
* **0 failures** on the test set; the cross-encoder resolves all 10 name queries at rank 1, including minor spelling/spacing variations.

---

## 4. Takeaways & Future Improvements
* **Structured metadata filters** (e.g., `atk_min`, `atk_max`, `def_gt_atk`, `level`) exposed in `check_card` would immediately solve the `attribute` and stat-comparison `functional` failures that text retrieval alone cannot handle.
* **Domain query rewriting** (optional Approach 5 in the plan) mapping TCG slang (*"discard pile"* → *"GY"*, *"backrow"* → *"Spell and Trap cards"*) before retrieval would further lift `descriptive` and `functional` MRR.