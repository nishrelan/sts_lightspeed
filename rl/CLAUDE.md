# CLAUDE.md

This folder contains Python source code for training RL agents to play Slay the Spire.

## Project Structure

This is the RL training codebase that uses the `slaythespire` Python module from `../sts_lightspeed/`.

## Environment Setup

```bash
# Activate the conda environment
conda activate sts-rl

# The slaythespire module should be available
python -c "import slaythespire as sts; print('Ready!')"
```

## Key Dependencies

- `slaythespire`: C++ simulator with Python bindings (from ../sts_lightspeed)
- The conda environment `sts-rl` contains Python 3.12

## slaythespire Module Overview

The `slaythespire` module exposes:

### Core Classes (positional args only)
- `GameContext(CharacterClass, seed: int, ascension: int)`: Full game state
- `Agent()`: MCTS-based agent with configurable simulation count
- `getNNInterface()`: Returns NNInterface for observation extraction

### GameContext Properties
- `cur_hp`, `max_hp`, `gold`, `floor_num`, `act`
- `deck`: List of cards in deck
- `relics`: List of relics
- `screen_state`: Current game screen (MAP_SCREEN, BATTLE, etc.)
- `outcome`: Game outcome (UNDECIDED, PLAYER_VICTORY, PLAYER_LOSS)

### NNInterface
- `getObservation(gc)`: Returns observation vector (length 412) for a GameContext
- `getObservationMaximums()`: Returns max values for normalization

### Enums
- `CharacterClass`: IRONCLAD, SILENT, DEFECT, WATCHER
- `ScreenState`: MAP_SCREEN, BATTLE, REWARDS, REST_ROOM, SHOP_ROOM, etc.
- `GameOutcome`: UNDECIDED, PLAYER_VICTORY, PLAYER_LOSS
- `CardId`, `RelicId`: All cards and relics

## Example Usage

```python
import slaythespire as sts

# Create a new game (positional args: character_class, seed, ascension)
gc = sts.GameContext(sts.CharacterClass.IRONCLAD, 12345, 0)

# Get observation for neural network
nn = sts.getNNInterface()
obs = nn.getObservation(gc)  # 412-dimensional vector

# Use the built-in MCTS agent
agent = sts.Agent()
agent.simulation_count_base = 1000  # Configure simulations per turn
```

**Note:** The pybind11 bindings use positional arguments only (no keyword arguments).
