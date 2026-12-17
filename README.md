# Yu-Gi-Oh! Duel Agent

## Game engine: decks and effects

The engine plays two early starter decks, Yugi and Kaiba, with simplified rules: Normal, Tribute
and Flip Summons, Set cards, position changes, battle and direct attacks, life points, 16 scripted
card effects, and one response window instead of chains. Each player only ever sees what their
side of the table would see: the move list and the game log never name a face-down card.

**Building the decks**

```bash
python src/engine/build_decks.py            # original decklists from the card database
python -m src.engine.adapt_decks --seed 42  # playable 40-card decks used by the engine
```

**Which effects are implemented, and why.** The brief targets 15 to 25 scripted effects so the
engine stays small and the time goes to the NLP work. The two decks contain 32 different effect
cards, so we sorted them (full list and reasons in [`data/decks/effects.md`](data/decks/effects.md)):

- **16 scripted effects**: the cards used in the example scenarios (Dark Hole, Monster Reborn,
  Trap Hole) and the effects that reduce to simple engine actions (destroy, damage, heal,
  temporary ATK/DEF change, return to hand).
  Each one is a small class in `src/engine/effects.py` that only calls the engine's actions, so
  an effect cannot break a rule; a test checks that the registered effects match the list in
  `src/engine/cards.py` exactly.
- **6 effect monsters played as vanilla**: an unscripted monster keeps its stats, so it stays useful.
- **10 spells and traps removed**: an unscripted spell or trap would do nothing. Equip spells and
  field spells are among them: they need modifiers that last while the card stays on the field,
  which the MVP engine does not have. They are the first cards we will add back if time allows.

**Replacements.** Each removed card is replaced by a copy of a monster already in the same deck,
drawn at random with a fixed seed (`--seed 42`), with at most 3 copies of any card. This keeps
both decks at 40 cards without adding cards from outside the original lists, and the draw is
reproducible.

## Game engine: simplified rules

The engine follows the official Yu-Gi-Oh! TCG Rulebook v9.0, with the simplifications below. The
full rules of the game, written as the corpus for the `check_rules` tool, are in
[`data/rules/RULES.md`](data/rules/RULES.md) (one section per rule, with a stable ID and the
rulebook page).

| Official rule | In our engine | Why |
|---|---|---|
| Draw, Standby, Main 1, Battle, Main 2, End phases | No Standby Phase | No card in the two decks uses it |
| Chains: both players respond to each other with Traps and Quick-Play Spells | No chains. The non-turn player gets one **response window** after a summon and after an attack declaration, and may activate one Set Trap | Chains are the most complex part of the rules and out of the MVP scope |
| Traps can be activated in almost any phase | Traps only in those two windows, during the opponent's turn | Follows from the response-window design |
| Quick-Play Spells can be used in any phase, and on the opponent's turn once Set | Played like Normal Spells, in your own Main Phase | No chains, so no need for fast spells |
| A Special Summon can be in face-up Attack or Defense Position | Always face-up Attack Position | One move per target instead of two |
| If the attack target leaves the field before damage, the attacker may choose a new target ("replay") | The attack is lost; the attacker counts as having attacked | Avoids a second declaration step |
| A FLIP effect triggered by an attack resolves after damage calculation | It resolves as soon as the monster is turned face-up, before damage | Simpler battle sequence; only 2 Flip monsters are affected |
| At the End Phase, the player chooses which cards to discard above 6 | Automatic discard, lowest ATK first (Spells/Traps count as 0) | Avoids a discard move type for a rare situation |
| Both players at 0 LP at once is a draw | Not handled | Damage always hits one player at a time with our cards; every game ends by LP or deck-out |
| A 0 ATK monster cannot destroy by battle | Not handled | No monster in the two decks has 0 ATK and no effect lowers ATK |

The engine also distinguishes **destroying** a card (battle or a "destroy" effect) from
**tributing** it (a cost), as the rulebook does, so the move log records each correctly.

## Engine ↔ agent contract

The agent plays through `Engine.view(player)` (what its player sees, as JSON) and
`Engine.moves_for(player)` (the legal moves, each with an index and an English description), and
answers with an index. The view hides the opponent's hand and face-down cards, and contains **no
card effect text**, so the agent must use `check_card` and `check_rules` to learn what a card does.
Format, examples and the invalid-answer rule: [`docs/engine_contract.md`](docs/engine_contract.md).

## LLM agent

The agent is the player of the contract above: at each decision it reads the view and the legal
moves, and returns the index of one move. It runs a small instruction-tuned language model,
Qwen2.5-Instruct (0.5B or 1.5B parameters), **locally on the CPU** with Hugging Face
`transformers`: no API and no external agent. Every choice, setting and measurement is explained
in [`docs/agent.md`](docs/agent.md), and the interface with the lookup tools is fixed in
[`docs/tools_contract.md`](docs/tools_contract.md).

### How one decision is made

1. **No model when the choice cannot matter.** With one legal move, it is played. With only "go to
   the next phase" and "end your turn", the next phase is played: ending the turn can never be
   better, since the next phase still allows it.
2. **The board as compact text** (`src/agent/render.py`). The view and the moves become plain
   English, about 600 tokens on average in a game, 58 % fewer than the raw JSON. Each move gets a
   label: `0`, `1`, … or `00`, `01`, … from 10 moves on, so that no label is the start of another.
3. **Optional lookups** (`--tools`). The model chooses from a short menu: no lookup,
   `check_card("<card name>")`, or `check_rules(<a question it writes>)`, at most 2 times per
   decision. The answer is added to the conversation with its rule ID (for example `[R-EFF-09]`).
4. **Constrained choice by scoring.** The model gives a probability to every legal label
   (log P(label | prompt), then a softmax over the legal moves only), and the most probable move is
   played. The answer is therefore always a legal move, and each move has a probability: the
   confidence shown in the demo. Free generation (`--choice generate`) is kept as a baseline.
5. **Decision log.** One JSON line per decision: the move, the probabilities, the lookups, the
   number of tokens read and the time.

The system prompt and the 3 solved examples (few-shot prompting) are the same at every decision:
they are read once when the model is loaded (key/value cache of the prefix), so a decision only
reads its own text.

### Install

Tested with Python 3.12 on Windows 11, CPU only (Intel i7-10810U, 6 cores, 16 GB of RAM).

```bash
python -m venv .venv
.venv\Scripts\activate                       # Windows; macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt              # includes torch and transformers
python data/export_cards.py                  # card database -> data/cards.json (not in git)
python src/engine/build_decks.py             # original decklists
python -m src.engine.adapt_decks --seed 42   # playable decks, used by the engine and the agent
python -m pytest tests/agent -q              # agent tests with a fake model: no download, a few seconds
```

**Models.** They are downloaded from Hugging Face the first time they are used, at a fixed commit
(`REVISIONS` in `src/agent/llm.py`), so everyone runs exactly the same weights.

| Model | On disk | RAM for the weights (float32) | Loading | Time per decision |
|---|---|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` (default of the scripts) | 1.0 GB | about 2 GB | about 13 s | about 3 s |
| `Qwen/Qwen2.5-1.5B-Instruct` (final configuration) | 2.9 GB | about 6 GB | about 28 s | 4 to 10 s |

Times were measured on the laptop above and change with its load (up to 2 times). Once the models
are downloaded, everything runs without network with `HF_HUB_OFFLINE=1` (PowerShell:
`$env:HF_HUB_OFFLINE = "1"`).

### Run it

| What | Command | Output |
|---|---|---|
| Agent tests | `python -m pytest tests/agent -q` | |
| 2 games against the random bot | `python -m src.agent.run_games --games 2 --seed 0` | `results/agent_logs/<run>/decisions.jsonl` and `games.jsonl` |
| The same with the final configuration | add `--model Qwen/Qwen2.5-1.5B-Instruct` | same |
| Other settings | `--zero-shot`, `--tools`, `--choice generate`, `--threads <physical cores>` | same |
| Decision benchmark, no-model baselines | `python -m src.agent.benchmark --split dev --baselines` | `results/agent_bench/` |
| Decision benchmark, one configuration | `python -m src.agent.benchmark --split dev --model Qwen/Qwen2.5-1.5B-Instruct` (about 5 min) | `results/agent_bench/` |
| The same with the moves shuffled | add `--shuffle 1`, then `--shuffle 2` (also for `--baselines`) | `results/agent_bench/` |
| Table of all saved runs | `python -m src.agent.benchmark --split dev --report baseline-first_dev` | printed |
| Mean over the 3 move orders | `python -m src.agent.benchmark --split dev --orders` | printed |

- A game lasts 7 to 12 min with the 0.5B on this CPU. The agent's seat and the first player
  alternate from one game to the next, so both decks and both turn orders are played.
- The benchmark's test positions were run once, with the settings fixed on dev beforehand
  (`docs/agent.md` §5). Any new experiment goes on `--split dev`.

### Use it from Python

```python
from src.agent.agent import AgentConfig, LLMAgent
from src.agent.bots import RandomBot
from src.agent.llm import LocalLLM
from src.engine.cards import load_deck
from src.engine.engine import Engine
from src.engine.player import play_game

llm = LocalLLM("Qwen/Qwen2.5-1.5B-Instruct")         # loaded once, reused for every decision
agent = LLMAgent(llm, AgentConfig(few_shot=True, tools=False),
                 log_path="results/agent_logs/example.jsonl")
decks = [load_deck("data/decks/yugi_playable.json"), load_deck("data/decks/kaiba_playable.json")]
eng = Engine(*decks, seed=0, first=0)
result = play_game(eng, [agent, RandomBot(seed=0)])    # the agent is seat 0 (Yugi)
print(result["winner"], result["reason"], result["turns"])

last = [r for r in agent.records if r["mode"] == "llm"][-1]
print(last["move"], last["probs"])                     # the move played, the 3 most probable moves
```

Every option of `AgentConfig` (few-shot, tools, scoring or generation, calibration, pruning) is
described with its value and its reason in `docs/agent.md` §3.

### Plugging in the real lookup tools

`src/agent/lookup.py` is a temporary backend (exact card names, then BM25) with the signatures of
`docs/tools_contract.md`. The agent only calls `lookup.check_card(name)` and
`lookup.check_rules(question)` (in `src/agent/agent.py`), so a real backend replaces it in one
place: import your function into `lookup.py` under the same name, or change these two calls. The
tests of the temporary backend (`tests/agent/test_lookup.py`) then need the same change.

What the agent reads in the answers:
- `check_card`: the first result's `name`, `kind`, `engine` (`scripted`, `vanilla` or `normal`)
  and `rules_id`. For a scripted card, the effect shown to the model is the `RULES.md` section of
  that ID.
- `check_rules`: the `id`, `title` and `text` of each result (the first 70 words of the text).

Then measure the effect on the same positions:

```bash
python -m pytest tests/agent -q
python -m src.agent.benchmark --split dev --tools --model Qwen/Qwen2.5-1.5B-Instruct --tag _real
python -m src.agent.benchmark --split dev --report Qwen2.5-1.5B-Instruct_fs_score_dev
```

The report compares each run with the run without lookups, position by position. With the
temporary backend, lookups cost the 1.5B 25 points on dev (`docs/agent.md` §6.2): this is the
number a real backend has to improve. Each call should stay under 1 s on a laptop CPU.

### Results so far

| | Dev (24 positions) | Test (24 positions, run once) |
|---|---|---|
| Final configuration: 1.5B, few-shot, scoring | 59.7 % | 40.3 % |
| Play the first legal move (no model) | 40.3 % | 43.1 % |
| Pass whenever possible (no model) | 8.3 % | 16.7 % |

Accuracy is the share of decisions where the chosen move is one of the moves labelled good by hand,
averaged over the engine's move order and 2 shuffled orders (`docs/agent.md` §5 and §6).

- The agent always plays a legal move: 0 invalid answers in every run.
- On the test positions it does not beat "play the first legal move" yet. Its main error is to
  attack whenever an attack is legal, even into a stronger monster; it also misses trap targets and
  two-step plans. The analysis and its causes are in `docs/agent.md` §6.3 to §6.5.
- In its first 2 full games against the random bot (0.5B, before the benchmark), it lost both.

### Where things are

```
src/agent/
  agent.py        the player: fast paths, lookups, scoring, decision log
  llm.py          local model: pinned revision, prefix cache, scoring of the labels
  render.py       view and moves as compact text, move labels
  prompts.py      system prompt and few-shot examples (built from the train positions)
  lookup.py       temporary check_card / check_rules, to be replaced by the real tools
  bots.py         random bot
  run_games.py    full games against the random bot
  positions.py    builds a benchmark position card by card with the engine
  benchmark.py    decision benchmark: baselines, shuffled orders, bootstrap intervals
data/agent_bench/positions.json   51 hand-labelled positions (3 train, 24 dev, 24 test)
docs/agent.md                     design, settings, measurements, protocol, results
docs/tools_contract.md            agent <-> tools contract
tests/agent/                      tests with a fake model (tests/agent/fake_llm.py)
```

### Common problems

- **Slow decisions.** Everything runs on the CPU. Use the 0.5B for long runs, set `--threads` to
  the number of physical cores, and close heavy programs: the same run can take twice as long on a
  busy laptop.
- **Not enough memory.** The 1.5B needs about 6 GB of free RAM for its weights in float32; the
  0.5B about 2 GB.
- **No network.** Run once with network so that the models are downloaded, then set
  `HF_HUB_OFFLINE=1`.
- **Why float32?** On this CPU, bfloat16 was much slower (`docs/agent.md` §3).
- **Other probabilities on another computer.** Decoding is greedy, so a run repeats exactly on one
  machine; another CPU or another number of threads can change the last decimals of the
  probabilities, and very rarely the chosen move.

## Trying the engine (development only)

> Temporary section for the team, until the LLM agent is connected. It will be replaced by the
> demo app instructions.

**1. Generate the decks** (they are not in git):

```bash
python data/export_cards.py                 # downloads data/cards.json (run from the repo root)
python src/engine/build_decks.py            # original decklists
python -m src.engine.adapt_decks --seed 42  # playable 40-card decks
```

**2. Run the tests:**

```bash
pytest -q                              # all engine tests
pytest tests/engine/test_step.py -v    # one file, one line per test
```

**3. Play a duel in the terminal:**

```bash
python -m src.engine.play                 # you play both sides (hot seat)
python -m src.engine.play --you 0         # you are Yugi, Kaiba plays random moves
python -m src.engine.play --you 1         # you are Kaiba
python -m src.engine.play --you none      # watch two random players
python -m src.engine.play --seed 7 --first 1
```

At each prompt, type the number of a move, `l` to print the whole log, or `q` to quit. The board
is shown from the side of the player who must choose: the opponent's hand and face-down cards
stay hidden, exactly as the agent will see them. During a response window, a
`>>> RESPONSE WINDOW` line shows what the opponent just did.
