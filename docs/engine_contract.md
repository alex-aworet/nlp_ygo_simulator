# Engine ↔ agent contract (F7)

This is everything the agent needs from the game engine. The agent never reads the engine's internal
state: it receives a **view** (what its player sees) and a list of **moves**, and it answers with
the **index** of one move.

Code: `src/engine/view.py` (view and moves), `src/engine/player.py` (protocol and game loop).
Tests: `tests/engine/test_view.py`.

## 1. The game loop

```python
from src.engine.cards import load_deck
from src.engine.engine import Engine
from src.engine.player import play_game

eng = Engine(load_deck("data/decks/yugi_playable.json"),
             load_deck("data/decks/kaiba_playable.json"), seed=42, first=0)
result = play_game(eng, [my_agent, opponent_bot])    # players[0] is Yugi (seat 0), players[1] Kaiba
# {"winner": 0, "reason": "lp", "turns": 31, "decisions": [212, 190], "invalid": [3, 0], "defaults": [0, 0]}
```

`play_game` asks `eng.decider()` (the player who must choose, which is the **opponent** during a
response window) for a move until the game ends. To drive the game yourself (demo app):

```python
p = eng.decider()
index = agent.choose(eng.view(p), eng.moves_for(p))
eng.step_index(index)            # raises IllegalMove on a bad index
```

## 2. The `Player` protocol

```python
class Player(Protocol):
    name: str
    def choose(self, view: dict, moves: list[dict]) -> int: ...
```

Return the `"index"` of one of `moves`. If the LLM output cannot be parsed, return `-1`.

**Invalid answers.** An answer that is not a valid index gets **2 more tries**. On each retry, the
view contains an extra field `"error"` with a sentence explaining the problem (put it in the
prompt). After 3 invalid answers, the engine plays a **default move**: pass in a response window,
otherwise go to the next phase, otherwise end the turn. `play_game` counts invalid answers
(`invalid`) and default moves (`defaults`) per player for the evaluation.

`choose` can be called with a single move (for example "End your turn" in Main Phase 2 with
nothing else to do): an answer is still required. A response window is only opened when the
player has at least one trap to activate, so a window always offers `respond` and `pass`.

## 3. The view: `eng.view(player, log_size=30)`

A JSON-serialisable dict. Example (in a response window, shortened):

```json
{
  "you_are": 0, "turn": 38, "phase": "battle", "phase_name": "Battle Phase", "your_turn": false,
  "window": {"event": "attack", "source": 76, "target": 22,
             "description": "The opponent declared an attack on your Winged Dragon, Guardian of the Fortress #1 (ATK 1400, attack position) with the opponent's The Wicked Worm Beast (ATK 1400, attack position). You may activate one Set trap or pass."},
  "you": {
    "lp": 1500, "deck_size": 17, "normal_summon_used": null,
    "hand": [{"uid": 27, "name": "Claw Reacher", "kind": "monster", "level": 3, "atk": 1000, "defense": 800}],
    "monsters": [{"uid": 26, "name": "Curse of Dragon", "kind": "monster", "level": 5, "atk": 2000, "defense": 1500, "position": "attack"},
                 {"uid": 29, "name": "Mystical Elf", "kind": "monster", "level": 4, "atk": 800, "defense": 2000, "position": "defense"},
                 null, null, null],
    "spells_traps": [{"uid": 19, "name": "Trap Hole", "kind": "trap", "position": "face-down"},
                     {"uid": 17, "name": "Waboku", "kind": "trap", "position": "face-down"}, null, null, null],
    "graveyard": ["Claw Reacher", "Dark Hole", "Celtic Guardian"]
  },
  "opponent": {
    "lp": 6300, "deck_size": 16, "hand_size": 0,
    "monsters": [{"uid": 62, "name": "Blue-Eyes White Dragon", "kind": "monster", "level": 8, "atk": 3000, "defense": 2500, "position": "attack"},
                 {"uid": 57, "face_down": true},
                 {"uid": 76, "name": "The Wicked Worm Beast", "kind": "monster", "level": 3, "atk": 1400, "defense": 700, "position": "attack"},
                 null, null],
    "spells_traps": [null, null, null, null, null],
    "graveyard": ["Reinforcements", "Mystical Space Typhoon", "Judge Man", "Monster Reborn"]
  },
  "log": [
    "--- Turn 38: the opponent's turn ---",
    "The opponent drew a card",
    "The opponent activated Monster Reborn targeting The Wicked Worm Beast from the opponent's graveyard",
    "The opponent Special Summoned The Wicked Worm Beast (ATK 1400)",
    "The opponent attacked your Winged Dragon, Guardian of the Fortress #1 (ATK 1400, attack position) with The Wicked Worm Beast (ATK 1400)"
  ],
  "winner": null
}
```

| Field | Meaning |
|---|---|
| `you_are` | Seat of this player: 0 (Yugi) or 1 (Kaiba) |
| `phase` / `phase_name` | `draw`, `main1`, `battle`, `main2`, `end` / readable name |
| `your_turn` | `false` during the opponent's turn, including when you answer a response window |
| `window` | `null`, or the response window **you** must answer: `event` is `summon` or `attack`, `source` / `target` are uids (`target` is `null` for a summon or a direct attack) |
| `you.normal_summon_used` | Whether you already used your Normal Summon this turn (`null` on the opponent's turn) |
| `monsters`, `spells_traps` | Always 5 zones, in zone order (zone 1 first); `null` is an empty zone |
| `position` | Monsters: `attack`, `defense`, `face-down defense`. Spells/Traps: `face-down` |
| `{"uid": 57, "face_down": true}` | An opponent's face-down card: its identity is hidden |
| `graveyard` | Card names, oldest first (graveyards are public) |
| `log` | The last `log_size` events, written from your side ("You…", "The opponent…") |
| `winner` | `null` while the game runs, then 0 or 1 |
| `error` | Only on a retry: why the previous answer was refused |

**What the view never contains:**
- the opponent's hand (only its size), the order of either deck, and the opponent's face-down cards;
- whether the opponent could have responded to your move (a passed window is invisible);
- **card effect texts.** The agent sees names and stats only. To know what a card does it must
  call `check_card` (card text) or `check_rules` (our simplified effects, `data/rules/RULES.md`
  section 14). Without this, the tools would be useless and the with/without-tools comparison would
  measure nothing.

This is tested: replacing every hidden card by another card leaves the view and the moves
unchanged, at every decision of 8 random games.

## 4. The moves: `eng.moves_for(player)`

A list of dicts, empty when it is not this player's decision. Example (the same window):

```json
[
  {"index": 0, "type": "respond", "description": "Activate your face-down trap Waboku in response",
   "card": 17, "card_name": "Waboku", "targets": [], "target_cards": [], "tributes": [], "atk": null, "target_value": null},
  {"index": 1, "type": "pass", "description": "Do not activate a trap",
   "card": null, "card_name": null, "targets": [], "target_cards": [], "tributes": [], "atk": null, "target_value": null}
]
```

| Field | Meaning |
|---|---|
| `index` | What `choose` returns |
| `type` | One of the types below |
| `description` | One English sentence, from the player's side; never names a hidden card |
| `card` / `card_name` | The card played (uid / name), `null` for phase moves and pass |
| `targets` / `tributes` | uids of the targets / of the tributed monsters |
| `target_cards` | One card per target, same order as `targets`, in the same format as the view's cards (name, kind, ATK/DEF, position). An opponent's face-down card stays `{"uid": …, "face_down": true}`; graveyard cards are public |
| `atk` | ATK of the card played if it is a monster, else `null` |
| `target_value` | Attacks only: the target's ATK (attack position) or DEF (defense position), `null` if the target is face-down, `0` for a direct attack |

| `type` | When | Example description |
|---|---|---|
| `normal_summon` | Main Phase | Normal Summon Celtic Guardian (Level 4, ATK 1400 / DEF 1200) in attack position |
| `tribute_summon` | Main Phase | Tribute Summon Dark Magician (Level 7, ATK 2500 / DEF 2100) by tributing your Feral Imp (…) and your Celtic Guardian (…) |
| `set_monster` | Main Phase | Set Celtic Guardian (Level 4, ATK 1400 / DEF 1200) face-down in defense position |
| `set_spell_trap` | Main Phase | Set Trap Hole face-down in your Spell & Trap Zone |
| `activate` | Main Phase | Activate Monster Reborn targeting Blue-Eyes White Dragon from the opponent's graveyard |
| `flip_summon` | Main Phase | Flip Summon your Man-Eater Bug (DEF 600, face-down) to face-up attack position |
| `change_position` | Main Phase | Change your Celtic Guardian (ATK 1400, attack position) to defense position |
| `attack` | Battle Phase | Attack the opponent's face-down monster in zone 2 with your Battle Ox (ATK 1700, attack position) |
| `direct_attack` | Battle Phase | Attack the opponent directly with your Battle Ox (ATK 1700, attack position) |
| `respond` | Response window | Activate your face-down trap Trap Hole in response |
| `pass` | Response window | Do not activate a trap |
| `next_phase` | Main 1, Battle | Go to the Battle Phase / Go to Main Phase 2 |
| `end_turn` | Main 1, Battle, Main 2 | End your turn |

The list order is deterministic (same state, same list). Copies of the same card in the hand give
one move, not three.

## 5. Stability

This format is frozen with the engine (tag `engine-v1`, Dec 18). Any change after that is
discussed first and listed here.

- Dec 18 (before the freeze): added `target_cards` to the move dicts, so a player can compare
  targets (for example Monster Reborn targets in the graveyard) without looking them up by name.
