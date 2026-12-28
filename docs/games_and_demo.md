# Games, demo and the local agent

How to run games, duels and the demo page, and the results of the local agent (Qwen2.5, by Dylan). The
results of the project (retrieval, RAG, tools ablation) are in the [README](../README.md).

Commands without `--model` use Mistral Medium, through the API. The results of this page were made with
Qwen2.5: add `--model Qwen/Qwen2.5-1.5B-Instruct` to run them again. The demo page and the benchmarks of
v2 and v3 (`battle_bench`, `value_bench`, `turn_bench`, `game_analysis`) always use it.

## The local models

They are downloaded from Hugging Face the first time they are used, at a fixed commit (`REVISIONS` in
`src/agent/llm.py`), so everyone runs exactly the same weights.

| Model | On disk | RAM for the weights (float32) | Loading | Time per decision |
|---|---|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | 1.0 GB | about 2 GB | about 13 s | about 3 s |
| `Qwen/Qwen2.5-1.5B-Instruct` (final local configuration) | 2.9 GB | about 6 GB | about 28 s | 4 to 10 s on the benchmark, about 12 s in full games |

Times were measured on the laptop described below and change with its load (up to 2 times). Once the models
are downloaded, everything runs without network with `HF_HUB_OFFLINE=1` (PowerShell:
`$env:HF_HUB_OFFLINE = "1"`).

The laptop: Windows 11, Python 3.12, Intel i7-10810U (6 cores), 16 GB of RAM, no GPU.

## Commands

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

## Matches: the agent against the bots, another agent or you

The agent comes in several versions, named by a short spec. They differ in what they are told
(the key rules, the result of each move), in what they may do (look up cards and rules) and in the way
they are asked; the rest is the same (few-shot, constrained choice). The results below were played by the
local 1.5B: add `--model Qwen/Qwen2.5-1.5B-Instruct` to play them again.

| Player | Told the rules | Lookups | What comparing it shows |
|---|---|---|---|
| `llm` | yes | no | the final configuration of the benchmark |
| `llm:tools` | yes | yes | what the lookups add (against `llm`: the tools ablation of the plan) |
| `llm:no-rules` | no | no | what the rules in the prompt add (against `llm`) |
| `llm:tools,no-rules` | no | yes | whether looking the rules up makes up for not being told them |
| `llm:outcomes` | yes | no | agent v2: each attack shows its result (next part); against `llm`, what this adds |
| `llm:outcomes,verdict,mask` | yes | no | agent v2 as it plays the games: the result starts with its verdict, and attacks that can only lose are not offered |
| `llm:outcomes,verdict,mask,facts,examples,letters,judge,stay,useful` | yes | no | agent v3: every move says what it does, and outside the battles each one is judged alone |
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
2. *A game against the agent* is a whole duel against v3, v2 or v1. The page only shows what the
   player is allowed to see. The other side of the table is the exception: it is the agent's own text,
   so it also names the cards in its hand. Turn it over after the game, or to explain how the agent
   works. Outside the battles, v3 has no list of moves: the page shows its question for each move, with
   the probability of a "yes".

- The first start on a computer downloads the model (3.1 GB, about 20 minutes at 20 Mbit/s), and
  the page shows the progress. After that, the demo needs no network. It takes about 4 GB of free
  memory.
- The agent is ready after about a minute, then takes 10 to 15 s per decision, and up to 30 s for v3,
  which reads more. In the first part it thinks while people vote, and prepares the next position while
  they look at the answers.
- **Launch it once before the day.** The first launch takes a few minutes more: the model reads the
  instructions of each version, 8,400 tokens in all, and what it has read is kept in `results/prefixes/`
  (about 500 MB). The next launches load it, so v3 answers its first decision as fast as the others.
- A laptop that is charging, or on battery, can be two or three times slower: plug it in well before.
- Other keys: `Enter` for the main button, `Esc` to come back to the duel.
- The page only opens on this computer (`127.0.0.1`): for a call, share the screen.
- It is plain HTML, CSS and JavaScript, without any library or anything to load from the web. No
  card picture is used: the engraving of a card is drawn from its own Level, ATK and DEF.
- If the demo is stopped, the page says so and goes on by itself once the demo is started again.
- The weights stay in bfloat16 in memory (`low_memory`, see "Common problems").

## Agent v2: the battle calculator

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

## Agent v3: every move says what it does

A direct test (`docs/agent.md` §10.1) showed two faults of v2: it stops in front of a face-down monster, and it
loses as many games in its Main Phases as in its battles, since nothing there helps it to compare the moves.
Agent v3 is v2 with these options, chosen one by one on dev positions:

| Option | What it changes |
|---|---|
| `facts` | The calculator now covers the Main Phases and the traps: each move ends with what it does by the rules (`src/agent/facts.py`) |
| `examples` | Three more solved examples in the prompt, taken from real games |
| `letters` | In a Battle Phase, the moves are labelled A, B, C...: with two-digit numbers, the model answered the end of the list |
| `judge` | Everywhere else there is no list. The model is asked of each move alone whether it is the best one, and the most probable "yes" is played |
| `stay` | What can wait for Main Phase 2 is offered there only: the end of the turn, and turning a monster to defense |
| `useful` | A move that brings nothing is not offered, for example a trap that gives 500 ATK to a monster of the opponent |

A Main Phase of the benchmark, as v3 reads it, with one question per move. The last column is not in the prompt:
it is what the move is worth, measured by 100 simulated games.

| The question | Games won |
|---|---|
| Normal Summon Destroyer Golem (Level 4, ATK 1500 / DEF 1000) in attack position. Result: it is safe for now: no face-up monster of the opponent can destroy it; it can destroy the opponent's Winged Dragon, Guardian of the Fortress #1 this turn. Is it the best move now? | 62 % |
| Set Destroyer Golem (Level 4, ATK 1500 / DEF 1000) face-down in defense position. Result: it is in danger: the opponent's Winged Dragon, Guardian of the Fortress #1 (ATK 1400) can destroy it; it cannot attack this turn. Is it the best move now? | 13 % |
| Go to the Battle Phase. Result: you have no monster that can attack; a monster you play after that cannot attack this turn. Is it the best move now? | 40 % |

v3 is measured in games won, at three scales:
- *one move* (`value_bench.py`, 400 positions): the move is played, then the scripted bot finishes the game on both
  sides, 100 times, with the hidden cards drawn again each time;
- *a whole turn* (`turn_bench.py`, 120 turns): the agent makes all the decisions of the turn, then the same;
- *whole games* against the scripted bot (`game_analysis.py versions`).

```bash
V3=llm:outcomes,verdict,mask,facts,examples,letters,judge,stay,useful             # in PowerShell: $V3 = "llm:..."
python -m src.agent.duel --yugi human --kaiba $V3 --model Qwen/Qwen2.5-1.5B-Instruct    # play against it
python -m src.agent.value_bench show 4028-77                                     # the position above, with its values
python -m src.agent.value_bench run $V3 --split dev --low-memory                 # one move
python -m src.agent.value_bench chance $V3 --split dev                           # the same rules with a random choice
python -m src.agent.value_bench compare llm:outcomes,verdict,mask $V3 --split dev
python -m src.agent.turn_bench run $V3 --split dev --low-memory                  # whole turns
python -m src.agent.game_analysis versions llm:outcomes,verdict,mask $V3 --n 90 --low-memory    # games, about a day
```

v3 needs the local model: `judge` compares probabilities, which the API does not give.

## Results of the local agent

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

**Games**: 30 games per series, on the same seeds for every player (`docs/agent.md` §9.7 and §10.7).
The agent gave no invalid answer.

| First player | Against the scripted bot | Against the random bot |
|---|---|---|
| v1: the final configuration | 1/30 | 24/30 |
| v2 without the attacks that can only lose | 1/30 | 27/30 |
| v1 not told the rules | 1/30 | 23/30 |
| **v3** (90 games below) | **11/30** | **29/30** |
| Scripted bot in the same seat (no model) | 11/30 | 30/30 |

- Between v1 and v2, no difference is significant (exact McNemar: p = 1 against the scripted bot,
  p = 0.375 against the random bot).
- In the games, v2 no longer attacks into stronger monsters (51 such attacks by v1 in its 30 games
  against the scripted bot, none by v2), yet it wins no more of them.

- The win rate is supporting evidence: what the games must show is the difference with and
  without the retrieval tools, played by v1 on the same seeds (`docs/agent.md` §9.8).

### Agent v3

The games won out of 100 after its moves, on test positions used for nothing else, run once (`docs/agent.md`
§10.6):

| | One move (240 positions) | A whole turn (60 turns) |
|---|---|---|
| v2 | 56.0 | 45.2 |
| **v3** | **63.1** | **53.1** |
| Scripted bot (no model) | 63.2 | 53.3 |
| A random choice among the moves offered to v3 (no model) | 59.5 | |
| Do nothing: next phase, no trap (no model) | 57.8 | 39.1 |

- v3 is better than v2, by 7.1 games out of 100 per move (95 % interval: 5.3 to 9.2) and 7.9 per turn (4.3 to
  11.9). It decides as well as the scripted bot.
- The choices of the model now count. Those of v2 were worth no more than a random choice among its moves; those of
  v3 are worth 3.6 games more (2.7 to 4.6). It is the same model: what changes is what it reads and how it is asked.

The games confirm it. Every player below plays the same 90 games against the scripted bot (`docs/agent.md` §10.7):

| | Games won, of 90 | 95 % interval |
|---|---|---|
| v2 | 2 (2 %) | 1 % to 8 % |
| **v3** | **41 (46 %)** | 36 % to 56 % |
| The rules of v3 with a random choice (no model) | 5 (6 %) | 2 % to 12 % |
| Scripted bot (no model) | 44 (49 %) | 39 % to 59 % |

- v3 wins 39 games that v2 loses, and loses none that v2 wins (exact McNemar p = 4e-12). With the same rules and a
  random choice, only 5 games are won: the choices of the model make the difference (p = 1e-9).
- It is now at the level of the scripted bot, without copying it: in the Main Phases, it plays the bot's move in 44 %
  of its decisions. This bot looks one move ahead, so there is still a lot to gain.
- On the first 30 of these games, Mistral Medium with the prompt of v1 wins 8, v3 11: these games do not separate
  them (p = 0.38).

### Effect of the tools on the dev positions

```bash
python -m pytest tests/agent -q
python -m src.agent.benchmark --split dev --tools --model Qwen/Qwen2.5-1.5B-Instruct --tag _real
python -m src.agent.benchmark --split dev --report Qwen2.5-1.5B-Instruct_fs_score_dev
```

The report compares each run with the run without lookups, position by position. With the
temporary backend, lookups cost the 1.5B 25 points on dev (`docs/agent.md` §6.2): this is the
number a real backend has to improve. Each call should stay under 1 s on a laptop CPU.

## Use it from Python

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

## Game runner

`src/eval/games.py` plays N seeded games for one **condition** (an agent against an opponent) and
writes one JSON line per game to `results/games/<condition>.jsonl` (not in git):

```bash
python -m src.eval.games --agent scripted --opponent random --n 30 --seed 42
python -m src.agent.matches --agent llm:tools --opponent scripted --n 30     # the agent, same runner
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

## Win rates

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

Bot baselines (30 games each, seed 42): scripted vs random 100% [89%, 100%], scripted vs scripted
37% [22%, 54%], random vs scripted 0% [0%, 11%], random vs random 60% [42%, 75%].

## Common problems

- **Slow decisions.** Everything runs on the CPU. Use the 0.5B for long runs, set `--threads` to
  the number of physical cores, and close heavy programs: the same run can take twice as long on a
  busy laptop, and two or three times as long on battery or while the battery is charging.
- **Not enough memory.** The 1.5B needs about 6 GB of free RAM for its weights in float32; the
  0.5B about 2 GB. `LocalLLM(..., low_memory=True)`, which the demo page uses, brings the 1.5B down
  to 3.6 GB with the same answers (`docs/agent.md` §4).
  Or use the default model, which runs on Mistral's side.
- **No network.** Run once with network so that the models are downloaded, then set
  `HF_HUB_OFFLINE=1`.
- **Why float32?** On this CPU, bfloat16 was much slower (`docs/agent.md` §3).
- **Other probabilities on another computer.** Decoding is greedy, so a run repeats exactly on one
  machine; another CPU or another number of threads can change the last decimals of the
  probabilities, and very rarely the chosen move.
