# Observation Vector and Combat Simulation Guide

This document details how the observation vector is constructed in sts_lightspeed and how to simulate combats for RL training.

## Table of Contents

1. [Observation Vector Structure](#observation-vector-structure)
2. [Combat Simulation](#combat-simulation)
3. [Combat vs Non-Combat State](#combat-vs-non-combat-state)
4. [Implications for RL Training](#implications-for-rl-training)

---

## Observation Vector Structure

The `NNInterface.getObservation()` method returns a **412-dimensional integer vector** representing the game state.

### Source Files

- **Header**: `bindings/slaythespire.h:16-38`
- **Implementation**: `bindings/bindings-util.cpp:36-63`
- **Constants**: `bindings/slaythespire.h:17-20`

### Vector Layout

| Section | Indices | Size | Type | Max Value | Description |
|---------|---------|------|------|-----------|-------------|
| Current HP | 0 | 1 | Integer | 200 | Player's current HP (capped) |
| Max HP | 1 | 1 | Integer | 200 | Player's maximum HP (capped) |
| Gold | 2 | 1 | Integer | 1800 | Current gold (capped) |
| Floor Number | 3 | 1 | Integer | 60 | Current floor in the spire |
| Boss Type | 4-13 | 10 | One-hot | 1 | Which boss this run has |
| Deck Cards | 14-233 | 220 | Count | 7 | Card counts (upgraded/unupgraded) |
| Relics | 234-411 | 178 | Binary | 1 | Presence of each relic |

### Section Details

#### Player State (Indices 0-3)

```cpp
// bindings/bindings-util.cpp:44-47
ret[offset++] = std::min(gc.curHp, playerHpMax);   // [0] Current HP
ret[offset++] = std::min(gc.maxHp, playerHpMax);   // [1] Max HP
ret[offset++] = std::min(gc.gold, playerGoldMax);  // [2] Gold
ret[offset++] = gc.floorNum;                       // [3] Floor number
```

- Values are capped at `playerHpMax=200` and `playerGoldMax=1800`
- Floor number ranges from 0 to ~55 (varies by act)

#### Boss Type (Indices 4-13)

One-hot encoding of the run's boss. The boss is determined at run start and affects which boss relic you get.

```cpp
// bindings/bindings-util.cpp:49-51
int bossEncodeIdx = offset + bossEncodeMap.at(gc.boss);
ret[bossEncodeIdx] = 1;
offset += 10;
```

Boss mapping (`bindings/bindings-util.cpp:119-131`):

| Index | Boss |
|-------|------|
| 0 | Slime Boss |
| 1 | Hexaghost |
| 2 | The Guardian |
| 3 | The Champ |
| 4 | Automaton |
| 5 | Collector |
| 6 | Time Eater |
| 7 | Donu and Deca |
| 8 | Awakened One |
| 9 | The Heart |

#### Deck Composition (Indices 14-233)

Encodes the player's deck with 220 dimensions (110 unique cards × 2 for upgraded/unupgraded).

```cpp
// bindings/bindings-util.cpp:53-57
for (auto c : gc.deck.cards) {
    int encodeIdx = offset + getCardIdx(c);
    ret[encodeIdx] = std::min(ret[encodeIdx]+1, cardCountMax);
}
offset += 220;
```

Card index calculation (`bindings/bindings-util.cpp:22-34`):

```cpp
int NNInterface::getCardIdx(Card c) const {
    int idx = cardEncodeMap[static_cast<int>(c.id)] * 2;
    if (c.isUpgraded()) {
        idx += 1;
    }
    return idx;
}
```

- Each card type has two indices: even for unupgraded, odd for upgraded
- Count is capped at `cardCountMax=7`
- Cards included: All Ironclad (red) cards + 35 colorless cards

##### Why cardCountMax = 7?

The `cardCountMax = 7` is an **arbitrary design choice** defined in `bindings/slaythespire.h:20`. It caps how many copies of a single card can be represented. The reasoning:

- In typical Slay the Spire gameplay, you rarely have 7+ copies of the same card
- Keeps the observation normalized (values 0-7 instead of unbounded)
- Reduces the dynamic range for neural network training

**To increase it**: Modify `cardCountMax` in `bindings/slaythespire.h:20` and rebuild the Python module:

```cpp
// bindings/slaythespire.h:20
static constexpr int cardCountMax = 7;  // Change this value
```

##### Card Index Mapping - How to Find It

The card-to-index mapping is built by `createOneHotCardEncodingMap()` in `bindings/bindings-util.cpp:87-117`. The logic:

1. Iterate through all `CardId` values (defined in `include/constants/Cards.h:12-384`)
2. Collect all cards where `getCardColor(cardId) == CardColor::RED` (Ironclad cards)
3. Append 35 colorless cards from `srcColorlessCardPool` (defined in `include/constants/CardPools.h:67`), sorted alphabetically by enum name

**Key source files:**
- `include/constants/Cards.h:12-384` - `CardId` enum with all card IDs
- `include/constants/Cards.h:424` - `cardColors[]` array mapping CardId → CardColor
- `include/constants/CardPools.h:67` - `srcColorlessCardPool[]` with 35 colorless cards
- `bindings/bindings-util.cpp:87-117` - The actual mapping function

**Index calculation:**
- Cards 0-74: Ironclad (RED) cards in `CardId` enum order
- Cards 75-109: Colorless cards sorted alphabetically
- For card with base index `i`:
  - Unupgraded: `observation_index = 14 + (i * 2)`
  - Upgraded: `observation_index = 14 + (i * 2) + 1`

#### Relics (Indices 234-411)

Binary encoding of which relics the player has.

```cpp
// bindings/bindings-util.cpp:59-62
for (auto r : gc.relics.relics) {
    int encodeIdx = offset + static_cast<int>(r.id);
    ret[encodeIdx] = 1;
}
offset += 178;
```

- 178 possible relics (see `include/constants/Relics.h:12-202`)
- Value is 1 if present, 0 if absent

### Normalization

Use `getObservationMaximums()` for normalization (`bindings/bindings-util.cpp:65-85`):

```python
import slaythespire as sts

nn = sts.getNNInterface()
obs = nn.getObservation(gc)
maximums = nn.getObservationMaximums()

# Normalize to [0, 1]
normalized = [obs[i] / max(1, maximums[i]) for i in range(412)]
```

---

## Combat Simulation

Combat is handled by `BattleContext`, a separate structure from `GameContext`.

### Source Files

- **Header**: `include/combat/BattleContext.h:47-215`
- **Implementation**: `src/combat/BattleContext.cpp`
- **Actions**: `include/combat/Actions.h:30-178`

### BattleContext Structure

```cpp
// include/combat/BattleContext.h:47-95
struct BattleContext {
    // RNG streams (separate for accuracy)
    Random aiRng;           // Monster AI decisions
    Random cardRandomRng;   // Card-related randomness
    Random miscRng;         // Miscellaneous
    Random monsterHpRng;    // Monster HP rolls
    Random potionRng;       // Potion-related
    Random shuffleRng;      // Deck shuffling

    // Combat state
    Outcome outcome;        // UNDECIDED, PLAYER_VICTORY, PLAYER_LOSS
    InputState inputState;  // EXECUTING_ACTIONS, PLAYER_NORMAL, etc.
    int turn;               // Current turn number

    // Action queues
    ActionQueue<50> actionQueue;  // Effect execution queue
    CardQueue cardQueue;          // Card play queue

    // Participants
    Player player;          // Player combat state
    MonsterGroup monsters;  // All monsters in encounter
    CardManager cards;      // Hand, draw, discard, exhaust piles

    // Potions
    int potionCount;
    int potionCapacity;
    std::array<Potion, 5> potions;
};
```

### Initializing Combat

```cpp
// src/combat/BattleContext.cpp:17-77
BattleContext bc;
bc.init(gc);  // Initialize from GameContext

// Or with specific encounter:
bc.init(gc, MonsterEncounter::JAW_WORM);
```

The `init()` method:
1. Sets up RNG streams from `gc.seed + gc.floorNum`
2. Copies player HP, gold, potions from GameContext
3. Initializes monsters for the encounter
4. Copies deck into CardManager (shuffles into draw pile)
5. Applies battle-start relic effects
6. Draws initial hand

### The Action Queue System

All combat effects go through an action queue (`include/combat/ActionQueue.h`):

```cpp
// Adding actions
bc.addToTop(action);  // Execute before current queue
bc.addToBot(action);  // Execute after current queue

// Predefined actions (include/combat/Actions.h)
Actions::AttackEnemy(targetIdx, damage);
Actions::DamagePlayer(damage);
Actions::BuffPlayer<PlayerStatus::STRENGTH>(amount);
Actions::DebuffEnemy<MonsterStatus::VULNERABLE>(targetIdx, amount);
Actions::DrawCards(count);
Actions::GainEnergy(amount);
```

### Combat Loop

```cpp
// src/combat/BattleContext.cpp:721-825
void BattleContext::executeActions() {
    while (true) {
        // Check if waiting for player input
        if (inputState != InputState::EXECUTING_ACTIONS) {
            break;
        }

        // Process pending effects
        if (!actionQueue.isEmpty()) {
            auto action = actionQueue.popFront();
            action(*this);  // Execute lambda
            continue;
        }

        // Play queued card
        if (!cardQueue.isEmpty()) {
            auto item = cardQueue.popFront();
            playCardQueueItem(item);
            continue;
        }

        // Monster turns
        if (monsterTurnIdx < monsters.monsterCount) {
            monsters.doMonsterTurn(*this);
            continue;
        }

        // Player ended turn
        if (endTurnQueued) {
            onTurnEnding();
            continue;
        }

        // Wait for player input
        setState(InputState::PLAYER_NORMAL);
        break;
    }
}
```

### Card Playing

```cpp
// src/combat/BattleContext.cpp:827-916
void BattleContext::playCardQueueItem(CardQueueItem item) {
    // Validate target
    if (item.randomTarget) {
        item.target = monsters.getRandomMonsterIdx(cardRandomRng);
    }

    // Check if card can be used
    if (canUse) {
        useCard();  // Routes to useAttackCard, useSkillCard, etc.
    }
}

void BattleContext::useCard() {
    ++player.cardsPlayedThisTurn;

    switch (card.getType()) {
        case CardType::ATTACK:
            useAttackCard();
            onUseAttackCard();  // Triggers relics like Pen Nib
            break;
        case CardType::SKILL:
            useSkillCard();
            onUseSkillCard();
            break;
        case CardType::POWER:
            usePowerCard();
            onUsePowerCard();
            break;
    }

    // Handle energy cost
    if (card.costForTurn > 0 && !card.isFreeToPlay(*this)) {
        player.useEnergy(card.costForTurn);
    }
}
```

### Ending Combat

```cpp
// src/combat/BattleContext.cpp:459-520
void BattleContext::exitBattle(GameContext &g) const {
    g.curHp = player.curHp;
    updateRelicsOnExit(g);  // Face of Cleric, etc.
    updateCardsOnExit(g.deck);  // Ritual Dagger upgrades, etc.
}
```

---

## Combat vs Non-Combat State

### GameContext (Run-Level State)

```cpp
// include/game/GameContext.h:32-120
struct GameContext {
    // Run identity
    CharacterClass charClass;
    std::uint64_t seed;
    int ascension;

    // Map progression
    int floorNum;
    Map *map;
    int curMapNodeX, curMapNodeY;
    Room curRoom;
    ScreenState screenState;
    int act;

    // Player permanent state
    int curHp, maxHp;
    int gold;
    Deck deck;
    RelicContainer relics;
    std::array<Potion, 5> potions;
};
```

### BattleContext (Combat-Only State)

```cpp
// include/combat/BattleContext.h
struct BattleContext {
    // Combat-specific state NOT in GameContext
    Player player;        // Block, energy, powers, status effects
    MonsterGroup monsters;  // Monster HP, intent, status
    CardManager cards;      // Hand, draw pile, discard pile

    Outcome outcome;        // Win/loss state
    int turn;               // Turn counter
    InputState inputState;  // What player can do
};
```

### What Gets Copied

When `BattleContext::init(gc)` is called (`src/combat/BattleContext.cpp:21-77`):

| From GameContext | To BattleContext |
|------------------|------------------|
| `curHp`, `maxHp` | `player.curHp`, `player.maxHp` |
| `gold` | `player.gold` |
| `potions` | `potions` array |
| `deck` | `cards` (shuffled into draw pile) |
| `relics` | `player.relicBits` (for combat effects) |
| `seed + floorNum` | RNG initialization |

### What's Combat-Only

These exist only in BattleContext:

- `player.block` - Current block
- `player.energy` - Current energy
- `player.stance` - Wrath/Calm/Divinity (Watcher)
- `player.statusEffects` - All player buffs/debuffs
- `monsters.arr[]` - Individual monster state
  - Monster HP, block, intent, status effects
- `cards.hand`, `cards.drawPile`, `cards.discardPile`
- `turn` - Current turn number
- `actionQueue`, `cardQueue` - Pending actions

---

## Implications for RL Training

### Current Observation Limitations

**The 412-dimensional observation vector does NOT include combat state.**

Missing information for combat decisions:
- Monster HP, block, intent
- Player block, energy
- Status effects (Strength, Dexterity, Vulnerable, Weak, etc.)
- Cards in hand, draw pile, discard pile
- Current stance
- Turn number

### Options for Combat RL

#### Option 1: Use Built-in MCTS Agent

The `Agent` class uses Monte Carlo Tree Search internally:

```python
import slaythespire as sts

agent = sts.Agent()
agent.simulation_count_base = 1000  # Simulations per decision

# Agent handles combat internally via MCTS
```

No neural network needed - uses simulation-based search.

#### Option 2: Extend NNInterface for Combat

You would need to modify `NNInterface` in `bindings/bindings-util.cpp` to include:

```cpp
// Suggested combat observation additions:
// - Player: block, energy, stance, status effects
// - For each monster: HP, block, intent category, status effects
// - Hand: card encoding (similar to deck encoding)
// - Draw pile size, discard pile size
```

#### Option 3: Create Separate Combat Interface

Add a new observation method specifically for combat:

```cpp
struct CombatObservation {
    // Player state
    int playerHp, playerMaxHp, playerBlock, playerEnergy;
    std::array<int, N> playerStatus;  // Status effect values

    // Monster state (up to 5 monsters)
    std::array<MonsterObs, 5> monsters;

    // Card state
    std::array<int, K> handCards;
    int drawPileSize, discardPileSize;
};
```

### Python Bindings Available

Currently exposed (`bindings/slaythespire.cpp`):

```python
# Game state
gc = sts.GameContext(sts.CharacterClass.IRONCLAD, seed, ascension)
gc.cur_hp, gc.max_hp, gc.gold, gc.floor_num
gc.screen_state, gc.outcome

# Observation
nn = sts.getNNInterface()
obs = nn.getObservation(gc)  # 412-dim vector

# MCTS Agent
agent = sts.Agent()
agent.simulation_count_base = N
```

### Recommended Approach for Combat RL

1. **Short-term**: Use the MCTS `Agent` to understand baseline performance
2. **Medium-term**: Expose `BattleContext` to Python with:
   - Combat state getters (player/monster HP, block, status)
   - Hand contents
   - Available actions
3. **Long-term**: Create a gym-style environment wrapper with:
   - `reset()` - Initialize a new combat
   - `step(action)` - Take action, return observation/reward/done
   - Proper observation space including combat state

---

## Code References Summary

| Component | File | Lines |
|-----------|------|-------|
| NNInterface class | `bindings/slaythespire.h` | 16-38 |
| getObservation() | `bindings/bindings-util.cpp` | 36-63 |
| getObservationMaximums() | `bindings/bindings-util.cpp` | 65-85 |
| Card encoding map | `bindings/bindings-util.cpp` | 87-117 |
| Boss encoding map | `bindings/bindings-util.cpp` | 119-132 |
| BattleContext class | `include/combat/BattleContext.h` | 47-215 |
| BattleContext::init() | `src/combat/BattleContext.cpp` | 17-77 |
| executeActions() | `src/combat/BattleContext.cpp` | 721-825 |
| Actions definitions | `include/combat/Actions.h` | 30-178 |
| Player combat state | `include/combat/Player.h` | - |
| Monster state | `include/combat/Monster.h` | - |
| CardManager | `include/combat/CardManager.h` | - |
| GameContext | `include/game/GameContext.h` | 32-120 |
| Python bindings | `bindings/slaythespire.cpp` | 24-199 |
