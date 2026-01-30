# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

STS Lightspeed is a high-performance, RNG-accurate C++17 implementation of Slay the Spire designed for tree search, simulation, and ML integration. It achieves ~1M random playouts in 5 seconds with 16 threads.

## Build Commands

```bash
# Configure (from project root)
mkdir build && cd build
cmake ..

# Build all targets
make

# Build specific targets
make main        # Interactive console simulator
make test        # Testing and benchmarking
make small-test  # Minimal test binary
make slaythespire # Python module
```

Requires CMake 3.19+ and a C++17 compiler. Uses `-O3` optimization.

## Running

```bash
# Interactive game simulation
./main

# Agent testing with MCTS
./test agent_mt <threads> <depth> <ascension> <seed> <playouts> <print_level>

# Simple agent testing
./test simple_agent_mt <threads> <seed> <playouts>

# MCTS from save file
./test mcts_save <save_file> <simulations>

# Convert save file to JSON
./test json <save_file> <json_out>
```

## Architecture

### Core State Objects

- **GameContext** (`include/game/GameContext.h`): Global game state - deck, relics, map, current screen, gold, HP, potions. Copyable for state exploration.
- **BattleContext** (`include/combat/BattleContext.h`): Combat state - player, monsters, card piles, action queue. Central orchestrator for all battle mechanics.

### Combat System (`include/combat/`, `src/combat/`)

- **Player/Monster**: Character state with HP, status effects, stance
- **CardManager**: Manages hand, draw pile, discard pile, exhaust pile
- **CardInstance**: Individual card with upgrade status and temporary effects
- **Actions.h**: All battle effects (damage, block, status application)
- **ActionQueue**: Executes battle actions in sequence

### Game Logic (`include/game/`, `src/game/`)

- **Deck**: Player deck management
- **Map**: Procedural map generation and floor progression
- **SaveFile**: Save file parsing/loading (combat-only currently)
- **Random.h**: Custom RNG for reproducibility

### Simulation & Search (`include/sim/`, `src/sim/`)

- **ConsoleSimulator**: Interactive full-game simulator
- **BattleScumSearcher2**: Monte Carlo Tree Search engine
- **ScumSearchAgent2**: AI agent using MCTS
- **GameAction**: High-level game action abstraction

### Constants (`include/constants/`)

All game data: cards, relics, monsters, events, potions, status effects.

## RNG System

The project maintains separate RNG streams for accuracy with the original game:
- `aiRng`, `cardRng`, `miscRng`, `monsterHpRng`, `potionRng`, `shuffleRng`

## Python Bindings

The `slaythespire` module (via pybind11) exposes:
- `GameContext`: Full game state access
- `NNInterface`: Neural network integration
- `Agent`: MCTS agent with configurable parameters

## Key Design Patterns

- **Value-based state**: GameContext and BattleContext are fully copyable for parallel state exploration
- **Fixed-size collections**: Uses `fixed_list` instead of vectors for performance
- **Thread-local debug state**: Global thread-local BattleContext for debugging concurrent simulations
- **Lambda action functions**: Actions stored as `std::function` for flexible effects

## Implementation Status

Complete: All enemies, all relics, Ironclad cards, colorless cards, all acts, save file loading (combat only).
