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
moves, and returns the index of one move. By default the commands use **Mistral Medium through its
API** (key needed, see "Models" below). With `--model Qwen/Qwen2.5-1.5B-Instruct`, they use a small
language model **locally on the CPU** with Hugging Face `transformers`: every number in
`docs/agent.md` and in the results below comes from Qwen2.5-Instruct (0.5B or 1.5B). Every choice, setting and measurement is explained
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
   `check_card` in one of the two decks, or `check_rules`, with a query it writes, at most 2 times per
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

**Models.** The default is `mistral-medium-latest`, through the API: copy `.env.example` to `.env`,
write the key in it (it is never committed) and check it with `python -m src.agent.mistral`. Requests
are billed by Mistral. This model chooses a legal move but gives no probabilities, and it is much
larger than Qwen: compare its runs with each other, not with Qwen's (`src/agent/mistral.py`). The
demo page and `battle_bench` still use the local 1.5B.

The local models, chosen with `--model`, are downloaded from Hugging Face the first time they are used, at a fixed commit
(`REVISIONS` in `src/agent/llm.py`), so everyone runs exactly the same weights.

| Model | On disk | RAM for the weights (float32) | Loading | Time per decision |
|---|---|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | 1.0 GB | about 2 GB | about 13 s | about 3 s |
| `Qwen/Qwen2.5-1.5B-Instruct` (final local configuration) | 2.9 GB | about 6 GB | about 28 s | 4 to 10 s on the benchmark, about 12 s in full games |

Times were measured on the laptop above and change with its load (up to 2 times). Once the models
are downloaded, everything runs without network with `HF_HUB_OFFLINE=1` (PowerShell:
`$env:HF_HUB_OFFLINE = "1"`).

### Run it

| What | Command | Output |
|---|---|---|
| Agent tests | `python -m pytest tests/agent -q` | |
| 2 games against the random bot | `python -m src.agent.run_games --games 2 --seed 0` | `results/agent_logs/<run>/decisions.jsonl` and `games.jsonl` |
| The same with the final local configuration | add `--model Qwen/Qwen2.5-1.5B-Instruct` | same |
| Other settings | `--zero-shot`, `--tools`, `--choice generate`, `--threads <physical cores>` | same |
| Decision benchmark, no-model baselines | `python -m src.agent.benchmark --split dev --baselines` | `results/agent_bench/` |
| Decision benchmark, one configuration | `python -m src.agent.benchmark --split dev --model Qwen/Qwen2.5-1.5B-Instruct` (about 5 min) | `results/agent_bench/` |
| The same with the moves shuffled | add `--shuffle 1`, then `--shuffle 2` (also for `--baselines`) | `results/agent_bench/` |
| Table of all saved runs | `python -m src.agent.benchmark --split dev --report baseline-first_dev` | printed |
| Mean over the 3 move orders | `python -m src.agent.benchmark --split dev --orders` | printed |

- `run_games` was used for the first games (0.5B, 7 to 12 min each against the random bot); the
  series of the evaluation go through `src.agent.matches` (next section). With the 1.5B, a game
  against the scripted bot takes about 3 min.
- The benchmark's test positions were run once, with the settings fixed on dev beforehand
  (`docs/agent.md` §5). Any new experiment goes on `--split dev`.

### Matches: the agent against the bots, another agent or you

The agent comes in four versions, named by a short spec. They differ only in what they are told
(the key rules in the system prompt) and what they may do (look up cards and rules); the rest is
the same (few-shot, constrained choice). The results below were played by the local 1.5B: add
`--model Qwen/Qwen2.5-1.5B-Instruct` to play them again.

| Player | Told the rules | Lookups | What comparing it shows |
|---|---|---|---|
| `llm` | yes | no | the final configuration of the benchmark |
| `llm:tools` | yes | yes | what the lookups add (against `llm`: the tools ablation of the plan) |
| `llm:no-rules` | no | no | what the rules in the prompt add (against `llm`) |
| `llm:tools,no-rules` | no | yes | whether looking the rules up makes up for not being told them |
| `llm:outcomes` | yes | no | agent v2: each attack shows its result (next part); against `llm`, what this adds |
| `llm:outcomes,verdict,mask` | yes | no | agent v2 as it plays the games: the result starts with its verdict, and attacks that can only lose are not offered |
| `scripted`, `random` | | | Alex's bots (`src/engine/bots.py`) |
| `human` | | | you, in the terminal duel only |

**A series of games, for the evaluation.** `src.agent.matches` hands the players to the team's
game runner (`src/eval/games.py`, see "Game runner" below): game *i* uses seed 42 + *i* in every
condition, and the first player's turn order changes every game and its deck every two games. Each
condition therefore plays the same games, and `src.eval.winrate` compares two of them game by game.

```bash
python -m src.agent.matches --agent llm --opponent scripted --n 30
python -m src.agent.matches --agent llm:tools --opponent scripted --n 30
python -m src.agent.matches --agent llm:tools --opponent llm:no-rules --n 8   # agent against agent
python -m src.eval.winrate report                                              # win rates, McNemar tests
```

Results go to `results/games/<condition>.jsonl`, for example `llm_tools-on_vs_scripted.jsonl`,
one line per game with the agent's settings and, for each decision of the model, its lookups,
tokens and probability. A stopped run restarts where it stopped with the same command.

**One duel in the terminal, for the demo.** Seat 0 plays Yugi's deck and seat 1 Kaiba's, as in
Alex's terminal duel, whose board and replays are reused.

```bash
python -m src.agent.duel --yugi human --kaiba llm:tools           # you play Yugi against the agent with tools
python -m src.agent.duel --yugi llm:no-rules --kaiba human        # you play Kaiba against the agent not told the rules
python -m src.agent.duel --yugi llm:tools --kaiba llm:no-rules    # watch two agents
```

- When you watch, each decision of an agent is followed by one line: its lookups and their
  results, and its probabilities for its best moves. When you play, the line only says how sure
  it was and how many lookups it made, since a lookup could name a card it holds; everything is
  in `results/agent_logs/duels/`, and the replay in `results/replays/`.
- **The agent's "hat".** An agent knows which deck it plays and which deck it faces: when it
  looks up a card, it searches the deck of the card's owner (`pool` of `check_card`). In the
  terminal duel it is told; in a series of games it reads its deck from its own cards, since the
  runner gives it Yugi's deck in one game and Kaiba's in the next.
- All the agents of a command share one copy of the model, so an agent-against-agent match
  needs the memory of one model, not two.

**The demo page, to let other people try the agent.** One command starts a small web server on
this computer and opens the page; the model answers live. It needs no other package than the agent.

```bash
python -m app.demo                                        # the page in English
python -m app.demo --lang fr --players Ana,Ben,Chloe      # in French, with the people who vote
```

The page is a duel table with two sides. On the first side people see the duel, in 3D: a monster that
stands attacks, a monster that lies down defends, a hidden card is face-down. The table turns over
(key `T`), and the second side is the same duel as the model gets it: a text, cut into its tokens,
and its answer, one token with the probability of each move number.

1. *Who chooses best?* shows one of the 60 dev battle positions. Everybody picks a move, with the
   digit keys or by clicking on a move or on the monster to attack. Then the choice of agent v1 and
   the choice of agent v2 are played on the table one after the other, and taken back. At the end the
   page lists every move with the probability that each agent gave it, the result of each attack and
   the moves that the engine labels as good, and it keeps the score.
2. *A game against the agent* is a whole duel against v1 or v2. The page only shows what the player
   is allowed to see. The other side of the table is the exception: it is the agent's own text, so it
   also names the cards in its hand. Turn it over after the game, or to explain how the agent works.

- The agent is ready after about a minute, then takes 10 to 15 s per decision. In the first part
  it thinks while people vote, and prepares the next position while they look at the answers.
- Other keys: `Enter` for the main button, `Esc` to come back to the duel.
- The page only opens on this computer (`127.0.0.1`): for a call, share the screen.
- It is plain HTML, CSS and JavaScript, without any library or anything to load from the web. No
  card picture is used: the engraving of a card is drawn from its own Level, ATK and DEF.
- If the demo is stopped, the page says so and goes on by itself once the demo is started again.
- The weights stay in bfloat16 in memory (`low_memory`, see "Common problems").

### Agent v2: the battle calculator

The benchmark showed that the model does not compare two numbers: it attacks whenever an attack
is legal, also into a stronger monster (`docs/agent.md` §6). Agent v2 is the same agent, but each
attack move ends with its result, computed from what the agent sees (`src/agent/outcomes.py`),
like a calculator; one line of the system prompt says what this result is.

```
Attack the opponent's Rude Kaiser (ATK 1800, attack position) with your Celtic Guardian (ATK 1400, attack position). Result: your Celtic Guardian is destroyed and you lose 400 LP.
```

v2 is the option `outcomes`: `AgentConfig(outcomes=True)`, or `llm:outcomes` in matches and
duels (it goes with the other options: `llm:tools,outcomes`). Without it, the prompts are those
of v1 byte for byte, so every v1 result stays reproducible.

Two more options go with it, both chosen on the dev positions (`docs/agent.md` §9.4):
- `verdict`: each result starts with what it means for the player, "you win this battle", "you
  lose this battle", "it is a draw", "nothing happens", "you win the duel" or "you lose the duel":
  `Result: you lose this battle: your Celtic Guardian is destroyed and you lose 400 LP.`
- `mask`: the attacks that can only lose are not offered to the model. They destroy no monster of
  the opponent and deal no damage, but destroy the attacker or cost LP. When no attack is left, the
  decision is made without the model, like the decisions where only phase moves are legal.

The version that plays the games is `llm:outcomes,verdict,mask`.

v2 is measured on new positions, since the first benchmark's test positions were read to find
this error: 180 battle decisions from 600 games between the team's bots, labelled by the engine
itself (it plays the rest of the battle in every possible way), balanced between "do not attack",
"attack" and "choose the attacker or the target" (`docs/agent.md` §9).

```bash
python -m src.agent.battle_bench show 1053-33 --outcomes --verdict   # one position, as v2 reads it
python -m src.agent.battle_bench baselines --split test               # first move, pass, scripted bot
python -m src.agent.battle_bench run --split test                     # v1
python -m src.agent.battle_bench run --split test --outcomes --verdict          # v2
python -m src.agent.battle_bench run --split test --outcomes --verdict --mask   # v2 without losing attacks
python -m src.agent.battle_bench compare Qwen2.5-1.5B-Instruct_fs_test Qwen2.5-1.5B-Instruct_fs_outcomes_verdict_test
python -m src.agent.matches --agent llm:outcomes,verdict,mask --opponent scripted --n 30
python -m src.agent.duel --yugi human --kaiba llm:outcomes,verdict,mask
```

`run` takes about 25 min for the 120 test positions on a laptop CPU, and `--shuffle 1` shows the
moves in another order.

`python -m src.agent.battle_bench build` makes the positions again from the games (about 8 min,
no model); they are already in `data/agent_bench/battle_positions.json`, and a fingerprint of each
position checks that the engine still gives the same one.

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

### The lookup tools

The agent calls the team's retrieval systems through `src/agent/tools.py`: `check_card` (hybrid +
cross-encoder re-ranker, on the index of the deck cards) and `check_rules` (re-ranker). The model
writes its own queries: what the opponent's face-down card could be, what in its own deck answers a
threat, a rules question. Reading the text of a named card is a dictionary lookup (`card_text`), not
offered by default (`max_card_options`). Details and measurements: `docs/agent.md` §2, `docs/tools_contract.md`. The tests use
the first temporary backend (`src/agent/lookup.py`, BM25) and load no model; `tests/agent/test_tools.py`
checks the real tools when `data/cards.json` is downloaded.

What the agent reads in the answers:
- `check_card`: for each of the 3 results, `name`, `kind`, `engine` (`scripted`, `vanilla` or
  `normal`) and `rules_id`. For a scripted card, the effect shown to the model is the `RULES.md`
  section of that ID, in full.
- `check_rules`: the `id`, `title` and full `text` of each of the 2 results.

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

**First benchmark**: 24 positions of 12 kinds, built and labelled by hand (`docs/agent.md` §5
and §6).

| | Dev (24 positions) | Test (24 positions, run once) |
|---|---|---|
| Final configuration: 1.5B, few-shot, scoring | 59.7 % | 40.3 % |
| Play the first legal move (no model) | 40.3 % | 43.1 % |
| Pass whenever possible (no model) | 8.3 % | 16.7 % |

Accuracy is the share of decisions where the chosen move is one of the moves labelled good by hand,
averaged over the engine's move order and 2 shuffled orders.

**Agent v2, battle positions**: the first battle decision of games between the team's bots,
labelled by the engine. A third of them are positions where passing is right, a third where
attacking is right, and a third where the attacker or the target must be chosen
(`docs/agent.md` §9). Moves are in the engine's order.

| | Dev (60 positions) | Test (120 positions, run once) |
|---|---|---|
| v1: the final configuration above | 50.0 % | 49.2 % |
| v2: the result after each attack, verdict first | 58.3 % | 60.0 % |
| v2 without the attacks that can only lose (plays the games) | 96.7 % | 96.7 % |
| Play the first legal move (no model) | 46.7 % | 48.3 % |
| Scripted bot (no model) | 100 % | 99.2 % |

- The agent always plays a legal move: 0 invalid answers in every run.
- On the first test positions, v1 does not beat "play the first legal move". Its main error is to
  attack whenever an attack is legal, even into a stronger monster. It also misses trap targets
  and two-step plans (`docs/agent.md` §6.3 to §6.5).
- v2 corrects part of this error. On new test positions it is right on 13 positions more than v1
  and none less (exact McNemar p = 0.0002), all of them choices between attacks. It still attacks
  when no attack is good. Removing the attacks that can only lose fixes that, but it is a rule, not
  the model. What is left is the value of the target and the order of the attacks, where the
  scripted bot's one-step rule does better (`docs/agent.md` §9.5 and §9.8).

**Games**: 30 games per series, on the same seeds for every player (`docs/agent.md` §9.7). The
agent gave no invalid answer.

| First player | Against the scripted bot | Against the random bot |
|---|---|---|
| v1: the final configuration | 1/30 | 24/30 |
| v2 without the attacks that can only lose | 1/30 | 27/30 |
| v1 not told the rules | 1/30 | 23/30 |
| Scripted bot in the same seat (no model) | 11/30 | 30/30 |

- No difference between the versions is significant (exact McNemar, v2 against v1: p = 1 against
  the scripted bot, p = 0.375 against the random bot).
- In the games, v2 no longer attacks into stronger monsters (51 such attacks by v1 in its 30 games
  against the scripted bot, none by v2), yet it wins no more of them.

- The win rate is supporting evidence: what the games must show is the difference with and
  without the retrieval tools, played by v1 on the same seeds (`docs/agent.md` §9.8).

### Where things are

```
src/agent/
  agent.py        the player: fast paths, lookups, scoring, decision log
  llm.py          local model: pinned revision, prefix cache, scoring of the labels
  mistral.py      default model: Mistral Medium through the API, same interface
  render.py       view and moves as compact text, move labels
  outcomes.py     agent v2: the result of each attack, written in its move text
  prompts.py      system prompt and few-shot examples (built from the train positions)
  tools.py        the agent's tools: the team's check_card and check_rules, and card texts
  lookup.py       first temporary check_card / check_rules (BM25), used by the tests
  players.py      the agents (v1 and v2), the bots and a human, named by a short spec
  matches.py      series of games between two players, through src/eval/games.py
  duel.py         one duel in the terminal: you against an agent, or two players to watch
  bots.py         random bot
  run_games.py    full games against the random bot (first runs; matches.py replaces it)
  positions.py    builds a benchmark position card by card with the engine
  benchmark.py    decision benchmark: baselines, shuffled orders, bootstrap intervals
  battle_bench.py battle positions from bot games, labelled by the engine (benchmark of v2)
app/demo.py       the demo page's server: the positions, the duel and the model's queue
app/demo.html     the demo page, with app/demo.css (its look), app/scene.js (the table in 3D) and
                  app/demo.js (what happens on it, in both languages)
data/agent_bench/positions.json          51 hand-labelled positions (3 train, 24 dev, 24 test)
data/agent_bench/battle_positions.json   180 battle positions from 600 bot games (60 dev, 120 test)
docs/agent.md                            design, settings, measurements, protocol, results
docs/tools_contract.md                   agent <-> tools contract
tests/agent/                             tests with a fake model (tests/agent/fake_llm.py)
```

### Common problems

- **Slow decisions.** Everything runs on the CPU. Use the 0.5B for long runs, set `--threads` to
  the number of physical cores, and close heavy programs: the same run can take twice as long on a
  busy laptop.
- **Not enough memory.** The 1.5B needs about 6 GB of free RAM for its weights in float32; the
  0.5B about 2 GB. `LocalLLM(..., low_memory=True)`, which the demo page uses, brings the 1.5B down
  to 3.6 GB with the same answers (`docs/agent.md` §4).
  Or use the default model, which runs on Mistral's side.
- **Mistral API error 402.** The key has no credits: the free plan does not include the API.
- **No network.** Run once with network so that the models are downloaded, then set
  `HF_HUB_OFFLINE=1`.
- **Why float32?** On this CPU, bfloat16 was much slower (`docs/agent.md` §3).
- **Other probabilities on another computer.** Decoding is greedy, so a run repeats exactly on one
  machine; another CPU or another number of threads can change the last decimals of the
  probabilities, and very rarely the chosen move.

## Retrieval results

The two tools are evaluated on their test questions, with settings chosen on dev. Each table goes
from the baseline to the method used by the agent.

**`check_rules`**, 49 questions, 73 rule sections
([results and errors](reports/rules_error_analysis.md)):

| Method | MAP@10 [95 % CI] | nDCG@10 | MRR | Recall@1 | Recall@3 | Recall@5 | ms / question |
|---|---|---|---|---|---|---|---|
| BM25 (baseline) | 0.711 [0.610, 0.811] | 0.775 | 0.763 | 0.503 | 0.714 | 0.823 | 0.2 |
| Dense (all-MiniLM-L6-v2) | 0.722 [0.638, 0.808] | 0.794 | 0.778 | 0.463 | 0.854 | 0.881 | 4.9 |
| Hybrid (BM25 + dense, RRF) | 0.805 [0.717, 0.887] | 0.853 | 0.836 | 0.565 | 0.854 | 0.908 | 5.1 |
| **Hybrid + re-ranker** (10 candidates) | 0.835 [0.754, 0.911] | 0.877 | 0.872 | 0.636 | 0.833 | 0.898 | 111.8 |

**`check_card`**, 101 queries, index of the two decks
([results and errors](reports/card_error_analysis.md)):

| Method | MRR [95 % CI] | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|---|
| BM25 (baseline) | 0.584 [0.510, 0.664] | 0.360 | 0.633 | 0.780 |
| Dense (bge-small-en-v1.5) | 0.585 [0.507, 0.665] | 0.361 | 0.597 | 0.729 |
| Hybrid (BM25 + dense, RRF) | 0.618 [0.536, 0.698] | 0.360 | 0.639 | 0.827 |
| **Hybrid + re-ranker** (50 candidates) | 0.697 [0.620, 0.771] | 0.422 | 0.738 | 0.864 |

For both tools, the re-ranker is better than BM25 beyond the choice of the queries (paired bootstrap).
Against the hybrid, this is shown for the cards (MRR) but not for the rules.

```bash
python -m src.eval.retrieval --retriever rerank --split dev                       # rules
python -m src.eval.card_retrieval --retriever rerank --split dev --use-pool --decks-only   # cards
python -m src.eval.compare_retrievers                                             # paired differences
```

### RAG against closed book

The same 49 rules questions, answered by Mistral Medium with and without `check_rules`, graded by
Mistral Large 4 ([protocol, errors and limits](reports/rag_evaluation.md)):

| Mistral Medium answers | Correct [95 % CI] | Partial | Wrong | Supported by the sections read |
|---|---|---|---|---|
| Without RAG (closed book) | 22/49, 45% [31%, 59%] | 10 | 17 | reads nothing |
| **With RAG** (2 sections found by `check_rules`) | 42/49, 86% [76%, 94%] | 4 | 3 | 48/49 |
| With the labelled sections (upper bound) | 46/49, 94% [86%, 100%] | 3 | 0 | 48/49 |

A human graded 30 of these answers without the grades of the judge: same grade for 26 (Cohen's kappa
0.67), and for all 20 answers written with sections.

```bash
python -m src.eval.rag_faithfulness run --split dev      # needs a Mistral key, requests are billed
python -m src.eval.rag_faithfulness agreement            # judge against human, once the file is graded
```

## Test sets and annotation

Our headline results are retrieval metrics, so we built two labelled test sets ourselves. Both are
frozen in `data/testsets/` (git tag `testsets-v2`); how they are written and labelled is in
[`data/annotation/guidelines.md`](data/annotation/guidelines.md).

| | Card queries (`check_card`) | Rules questions (`check_rules`) |
|---|---|---|
| File | `data/testsets/cards.jsonl` | `data/testsets/rules.jsonl` |
| A query is | What the agent would search mid-duel: "trap that kills a monster as soon as it is summoned" | A rules question a player could ask: "Does Waboku protect me from Just Desserts?" |
| Searched in | The **opponent's whole deck** (`pool`: `kaiba` or `yugi`, the playable 40-card decks) | The sections of [`data/rules/RULES.md`](data/rules/RULES.md), one section = one chunk |
| Label | `relevant_ids`: every card of the pool that answers | `relevant_chunk_ids`: every section that answers, plus a `reference_answer` |
| Written by | Drafted with an LLM (`llm_drafted: true`), reviewed by the team | Gabrielle (`author` field) |
| Size | 150: 49 dev / 101 test; 79 on Kaiba's deck, 71 on Yugi's | 70: 21 dev / 49 test |
| Types | name 15, descriptive 37, attribute 52, functional 46 | 12 topics, from `card_effect` (17) to `graveyard` (2) |
| Relevant items per query | 2.3 cards on average | 1 to 3 sections |

**Design choices.**

- **Complete labels.** A deck has 31 (Yugi) or 37 (Kaiba) different cards, and RULES.md has
  73 sections, so every candidate is judged for every query. No relevant item is missing because
  a retriever did not find it, and the labels do not depend on our retrievers.
- **Labels that survive re-chunking.** Rules labels use the RULES.md section ids (`R-SUM-02`), not
  the ids of one chunking, so the same test set compares every chunking strategy.
- **Judged on the printed card.** A card is relevant if the card document that `check_card`
  returns (stats and card text) answers the query, even where the engine simplifies the effect.
- **BM25 bias control.** Queries must not reuse the wording of their answer. `check` flags
  descriptive card queries that share more than half their words with a relevant card's text, and
  rules questions that copy a 5-word phrase from a relevant section (2 rules questions are
  flagged as warnings and kept as written).
- **Dev and test.** Settings (k, fusion weights, re-ranker depth, chunk size, prompts) are chosen
  on the dev part only; the test part is run once per final setup. The rules split was set before
  any retriever was built; the card split is stratified by query type (`split --seed 42`).

**Commands** (`src/eval/annotation.py`; the card commands need the playable decks, see below):

```bash
python -m src.eval.annotation pool kaiba     # every card of a deck, with id, stats and text
python -m src.eval.annotation check          # validate the card queries and the rules set
python -m src.eval.annotation split --seed 42  # freeze the card queries into data/testsets/cards.jsonl
```

**Limits.** The card queries and their labels were drafted by an LLM: the team reviewed every
entry, attribute and stat-based queries were checked against the card stats by script, and `check`
rejects copied wording, but the same model wrote queries and labels. Alex labelled 30 card
queries again without seeing the labels: Cohen's kappa 0.90 (95 % CI [0.75, 1.00], 1,014 query-card
pairs), same set of cards for 27 queries out of 30. The 3 others are `attribute` (1) and
`functional` (2) queries. This second annotation is not fully independent: Alex took part in the
review of the test set. The rules questions were not labelled twice. Informal check: 16 of
Gabrielle's rules questions had a near-identical twin in an earlier LLM-drafted rules set, and the
relevant sections matched in 15 of 16. (`testsets-v1` held that LLM-drafted rules set of 100
questions; `testsets-v2` replaced it with Gabrielle's.)

## Game runner (evaluation)

`src/eval/games.py` plays N seeded games for one **condition** (an agent against an opponent) and
writes one JSON line per game to `results/games/<condition>.jsonl` (not in git):

```bash
python -m src.eval.games --agent scripted --opponent random --n 30 --seed 42
python -m src.eval.games --agent llm --tools on  --opponent scripted --n 30   # once the agent exists
python -m src.eval.games --agent llm --tools off --opponent scripted --n 30
```

- **Paired games.** Game *i* uses seed `42 + i` in every condition: same deck shuffles, same
  opponent, same deck and first player for the agent. Two conditions therefore differ only by the
  agent, and can be compared game by game (McNemar test).
- **Balanced.** Over every 4 games the agent plays Yugi then Kaiba, going first then second (the
  Kaiba deck is stronger: it wins about 65% of scripted-vs-scripted games).
- **Agent's point of view.** Each line gives `agent_won`, `agent_deck`, `agent_first`, the reason
  and number of turns, LP, decisions, invalid answers, default moves and thinking time for both
  sides. A player can also expose `config` (model, temperature, tools) and a `trace` per decision
  (tool calls, tokens), which are stored in the line.
- **Restartable.** If a run stops (crash, Ctrl+C, rate limit), the same command plays only the
  missing games. A game that raised an error is recorded with an `error` field and retried on the
  next run.

Sanity check: the scripted bot beats the random bot in 30 games out of 30.

## Win rates and the tools ablation

`src/eval/winrate.py` turns the runner's files into the numbers and the figure of the report:

```bash
python -m src.eval.winrate report        # reads results/games/*.jsonl
python -m src.eval.winrate report --pair scripted_vs_scripted random_vs_scripted   # any extra pair
python -m src.eval.winrate cost --in-tokens 4000 --out-tokens 300 --in-price 3 --out-price 15 --calls-per-decision 1.5
```

- **Win rate with a 95% Wilson interval** per condition, in `reports/winrate_table.csv`, with
  secondary numbers: win rate by deck and by who goes first, turns, LP left, decisions, invalid
  answers and default moves per game, seconds per decision, and, from the agent's `trace`, tool
  calls and tokens per decision. With 30 games the interval is wide (about +-17 points), so win
  rate supports the retrieval metrics rather than replacing them.
- **Tools on vs tools off: exact McNemar test** on the paired games, in `reports/ablation.csv`.
  Only the games whose result changed between the two conditions count: if tools made no
  difference, each of those games would go either way with probability 1/2. Fisher's exact test
  on the totals is given as a complement (it ignores the pairing). The pairs
  `llm_tools-on_vs_X` / `llm_tools-off_vs_X` are compared automatically.
- **Figure** `reports/figures/winrate.png`: one row per condition, dot = win rate, line = interval.
- **Cost estimate before launching** the LLM runs: games x decisions per game (measured on the
  scripted bot until the agent has played) x API calls per decision x tokens x price.
- Every game has a winner (by LP or deck-out), so there are no draws to handle.

**Result for Mistral Medium against the scripted bot** (30 paired games,
[details and analysis of the searches](reports/tools_ablation.md)): 8 games won without tools, 7 with
(McNemar p = 1.0), so no effect is seen. The tools answer most of the agent's queries (the 2 rule sections
contain the answer for 61 questions out of 73), but it mostly asks whether a move of its list of
legal moves is allowed.

```bash
python -m src.eval.agent_queries report     # what the agent searched in its games
```

Bot baselines (30 games each, seed 42): scripted vs random 100% [89%, 100%], scripted vs scripted
37% [22%, 54%], random vs scripted 0% [0%, 11%], random vs random 60% [42%, 75%].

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
pytest -q                              # everyday suite (about 30 s), includes 50 random games
pytest tests/engine/test_step.py -v    # one file, one line per test
pytest -m fuzz -q                      # full fuzz run: 950 more random games (about 4 min)
```

**3. Play a duel in the terminal:**

```bash
python -m src.engine.play                 # you play both sides (hot seat)
python -m src.engine.play --you 0         # you are Yugi, Kaiba plays random moves
python -m src.engine.play --you 1         # you are Kaiba
python -m src.engine.play --you 0 --bot scripted   # you are Yugi, against the scripted bot
python -m src.engine.play --you none --bot scripted  # watch two scripted bots, turn by turn
python -m src.engine.play --seed 7 --first 1
```

Every game is saved as a replay in `results/replays/` (not in git); watch one again with
`python -m src.engine.play --replay results/replays/<file>.json`.

At each prompt, type the number of a move, `l` to print the whole log, or `q` to quit. The board
is shown from the side of the player who must choose: the opponent's hand and face-down cards
stay hidden, exactly as the agent will see them. During a response window, a
`>>> RESPONSE WINDOW` line shows what the opponent just did.
