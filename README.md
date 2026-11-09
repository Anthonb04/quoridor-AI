# Quoridor AlphaZero AI (SE-Net & Distance Heatmaps)

An advanced Deep Reinforcement Learning engine for the 2-player board game **Quoridor**, powered by AlphaZero-style Monte Carlo Tree Search (MCTS), Squeeze-and-Excitation Residual Networks (SE-ResNet), and ultra-fast pathfinding distance heatmaps.

---

## Table of Contents
1. [Overview & Core Architecture](#overview--core-architecture)
2. [Training Methodology](#training-methodology)
   - [AlphaZero Self-Play Loop](#alphazero-self-play-loop)
   - [Synthetic Pretraining & Warm-Start](#synthetic-pretraining--warm-start)
   - [Two-Stage Champion Gating](#two-stage-champion-gating)
   - [8-Channel Spatial Representation](#8-channel-spatial-representation)
3. [Repository Structure & File Guide](#repository-structure--file-guide)
4. [How to Run Everything](#how-to-run-everything)
   - [1. Environment Setup](#1-environment-setup)
   - [2. Starting Continuous Training](#2-starting-continuous-training)
   - [3. Playing Interactively Against AI (Human vs AI)](#3-playing-interactively-against-ai-human-vs-ai)
   - [4. Model Evaluation & Gauntlet Arena](#4-model-evaluation--gauntlet-arena)
   - [5. Head-to-Head Tournament (Comparing Models)](#5-head-to-head-tournament-comparing-models)
   - [6. Generating Synthetic Data](#6-generating-synthetic-data)
   - [7. Benchmarking Performance](#7-benchmarking-performance)
5. [Model Checkpoints & Logging](#model-checkpoints--logging)

---

## Overview & Core Architecture

Quoridor presents a unique challenge for AI: wall placements create global topological barriers that radically alter pawn path lengths across the entire $9 \times 9$ board. 

This engine solves this challenge through:
- **`QuoridorNet` (SE-ResNet):** A deep convolutional residual network enhanced with **Squeeze-and-Excitation (SE)** channel-attention blocks ($r=8$) to dynamically recalibrate board features.
- **8-Channel State Tensors:** In addition to pawn positions and wall barriers, two dedicated channels inject multi-source BFS shortest-path distance heatmaps ($y=8$ active player, $y=0$ opponent) directly into the receptive fields.
- **High-Throughput Multiprocessing:** Lock-free, multi-process self-play and evaluation routines that parallelize games across CPU cores with non-blocking CUDA GPU transfers.
- **Two-Stage Model Gating:** To replace the current champion, a newly trained candidate must pass a fail-fast screening against a classical heuristic (`TryToBeSmartAgent`) and win a head-to-head duel against the previous champion ($\ge 55\%$ score on both).

---

## Training Methodology

### AlphaZero Self-Play Loop
Training operates in iterative generations:
1. **Parallel Self-Play Data Collection:** 
   Workers run games using Monte Carlo Tree Search (`AlphaZeroMCTS`) guided by the current champion network. Dirichlet noise ($\alpha = 0.3$) and temperature-based exploration are applied during opening moves (`exp_moves=2`).
2. **Replay Buffer Management:**
   States, policy distributions, and terminal outcomes ($+1$ for win, $-1$ for loss, $0$ for draw) are collected into a sliding replay buffer capped at 140,000 samples to prevent catastrophic forgetting. Data is augmented with horizontal reflections.
3. **Supervised Optimization:**
   A deep copy of the champion is trained on mini-batches ($B=256$) using the Adam optimizer with combined policy (Cross-Entropy / NLL) and value (MSE) loss.
4. **Evaluation & Gating:**
   The newly trained candidate model is evaluated against benchmark agents. If accepted, it becomes the new champion for subsequent generations.

### Synthetic Pretraining & Warm-Start
AlphaZero initialized from random weights can spend thousands of iterations placing useless walls or wandering randomly. To solve this cold-start problem:
- Expert rollouts are generated via heuristic baseline agents (`TryToBeSmartAgent`).
- The network is pretrained on these 8-channel states (`merged_training_data.pt`) before self-play begins, grounding the value head in path lengths and basic wall blocking.

### Two-Stage Champion Gating
To ensure monotonic improvement and prevent cyclical self-play delusions:
- **Stage 1 (Baseline Screening):** The candidate plays **10 games** against `TryToBeSmartAgent`. It must achieve a score of $\ge 55\%$ ($5.5 / 10$ points; wins = 1.0, draws = 0.5).
  - *Fail-Fast:* If the candidate fails this test, it is rejected immediately, saving ~3 minutes of GPU compute.
- **Stage 2 (Champion Duel):** The candidate plays **20 games** against the previous champion. It must score $\ge 55\%$ ($11.0 / 20$ points) to replace it.
- **Crowning:** Only candidates that win **both** stages become the new champion and are backed up to `models/`.

### 8-Channel Spatial Representation
Every board position is normalized to the active player's perspective ($9 \times 9$ spatial grid):
- **Channel 0:** Active player pawn position (one-hot).
- **Channel 1:** Opponent pawn position (one-hot).
- **Channel 2:** Horizontal wall placement grid ($8 \times 9$).
- **Channel 3:** Vertical wall placement grid ($9 \times 8$).
- **Channel 4:** Active player remaining walls (normalized: $\text{walls} / \text{total\_walls}$).
- **Channel 5:** Opponent remaining walls (normalized).
- **Channel 6:** Active player normalized distance-to-goal heatmap (multi-source BFS towards $y=8$).
- **Channel 7:** Opponent normalized distance-to-goal heatmap (multi-source BFS towards $y=0$).

---

## Repository Structure & File Guide

```
quoridor-AI/
├── models/                                      # Backup archive of accepted model generations
│   └── quoridor_senet_model_gen_*.pth
├── src/
│   ├── quoridor/                                # Quoridor core game engine
│   │   ├── boardTypes.py                        # Directions, WallOrientations, and Symbols
│   │   ├── game.py                              # Board state, legality checks, path-caching
│   │   └── ai/
│   │       ├── alphazero_mcts.py                # AlphaZero PUCT MCTS & AlphaZeroAgent
│   │       ├── baseline.py                      # Heuristic agents (TryToBeSmart, ShortestPath, etc.)
│   │       ├── Monto_Carlos_tree_search.py      # Standard rollout MCTS
│   │       └── mcts_multiprocess.py             # Parallel MCTS worker utilities
│   ├── model.py                                 # QuoridorNet (SE-ResNet) definition
│   ├── train.py                                 # Main self-play training loop & pretraining
│   ├── multiprocess_self_play.py                # Multi-core self-play & parallel evaluation arenas
│   ├── evaluate_model.py                        # Interactive CLI match arena & human play
│   ├── compare_models.py                        # Head-to-head tournament between 2 checkpoints
│   ├── generate_synthetic_data_with_try_to_be_smart.py # Heuristic synthetic data generator
│   ├── benchmark_optimizations.py               # Performance benchmarks and verification tests
│   ├── quoridor_senet_model.pth                 # Active SE-Net champion checkpoint
│   ├── quoridor_model.pth                       # Original 6-channel baseline champion checkpoint
│   ├── latest_replay_buffer_senet.pt            # Serialized replay buffer checkpoint
│   └── evaluation_log_senet.txt                 # Generation-by-generation evaluation log
└── README.md                                    # Project documentation
```

---

## How to Run Everything

### 1. Environment Setup
The project uses a Python virtual environment containing PyTorch with CUDA support.

```bash
# Clone the repository
git clone https://github.com/anthonb04/quoridor-AI.git
cd quoridor-AI

# Activate virtual environment
source .venv/bin/activate
```

> **Note:** All scripts should be executed from within the `src/` directory so that relative paths for checkpoints and replay buffers resolve correctly.

---

### 2. Starting Continuous Training

When launched, training renders a **live in-place terminal dashboard** displaying:
- Each worker's individual progress bar (`x/30 games`) and status (`Playing` or `Finished`).
- Live match outcomes (`P1 Wins`, `P2 Wins`, and `Draws` with percentages).
- Supervised training loss progression across epochs.
- Two-stage gating outcomes (Stage 1 vs `TryToBeSmartAgent`, Stage 2 vs Champion).
- Each generation's dashboard freezes in place upon completion with the next generation starting cleanly beneath it.

> **Tip:** In Python 3.13+, executing `../.venv/bin/python` from a subdirectory triggers a harmless `<frozen site>: RuntimeWarning: Unexpected value in sys.prefix` due to the `..` in the invocation path. To avoid this warning, run directly from the project root using `.venv/bin/python` or activate the environment first.

#### Option A: Run from Project Root (Recommended)
```bash
.venv/bin/python src/train.py
```

#### Option B: Activate Virtual Environment First
```bash
source .venv/bin/activate
python src/train.py
```

#### Option C: Background Daemon (For Long Runs)
Run the training loop in the background detached from your terminal:
```bash
nohup .venv/bin/python src/train.py > train.log 2>&1 &
```

* **Monitor live training logs:**
  ```bash
  tail -f train.log
  ```
* **Inspect gating acceptance/rejection history:**
  ```bash
  cat src/evaluation_log_senet.txt
  ```

---

### 3. Playing Interactively Against AI (Human vs AI)
Test your skills against the trained AlphaZero model right inside your terminal:

```bash
.venv/bin/python src/evaluate_model.py --model1 quoridor_senet_model.pth --human --searches 400
```

#### Terminal Controls:
- **Move pawn:** `up` (`u`), `down` (`d`), `left` (`l`), `right` (`r`), or diagonal jump commands (`jul`, `jur`, `jdl`, `jdr`).
- **Place wall:** `wh <col><row>` (horizontal) or `wv <col><row>` (vertical).  
  *Example:* `wh 5e` places a horizontal wall at column 5, row E.

---

### 4. Model Evaluation & Gauntlet Arena
[`evaluate_model.py`](file:///home/anthon/Documents/git/quoridor-AI/src/evaluate_model.py) provides a flexible match arena for testing models against baselines or other generations.

#### Interactive Menu UI
Launch the interactive CLI to choose agents, search depths, and opponent sets:
```bash
.venv/bin/python src/evaluate_model.py
```

#### CLI Quick Commands:
* **Evaluate against classical heuristic baselines:**
  ```bash
  .venv/bin/python src/evaluate_model.py --model1 quoridor_senet_model.pth --baselines --games 20 --searches 400
  ```
* **Evaluate against a specific agent (e.g. TryToBeSmart):**
  ```bash
  .venv/bin/python src/evaluate_model.py --model1 quoridor_senet_model.pth --opponent try_to_be_smart --games 20
  ```
* **Run raw policy head (no MCTS search) vs baselines:**
  ```bash
  .venv/bin/python src/evaluate_model.py --model1 quoridor_senet_model.pth --raw1 --baselines --games 20
  ```
* **List all discovered model checkpoints:**
  ```bash
  .venv/bin/python src/evaluate_model.py --list-models
  ```

---

### 5. Head-to-Head Tournament (Comparing Models)
[`compare_models.py`](file:///home/anthon/Documents/git/quoridor-AI/src/compare_models.py) pits two arbitrary models against each other across parallel worker processes, automatically detecting channel count (6 vs 8) and SE blocks:

```bash
.venv/bin/python src/compare_models.py \
    --model-a src/quoridor_model.pth \
    --model-b src/quoridor_senet_model.pth \
    --games 20 \
    --searches 400 \
    --workers 10
```

---

### 6. Generating Synthetic Data
To generate new pretraining data using the `TryToBeSmartAgent` with 8-channel distance heatmaps:

```bash
.venv/bin/python src/generate_synthetic_data_with_try_to_be_smart.py
```
This produces `synthetic_smart_data.pt` which can be merged into `merged_training_data.pt`.

---

### 7. Benchmarking Performance
Verify engine optimizations, path-caching legality checks, and MCTS speeds:

```bash
.venv/bin/python src/benchmark_optimizations.py
```

---

## Model Checkpoints & Logging

| File | Description |
|---|---|
| `src/quoridor_senet_model.pth` | Current active champion weights (8-channel SE-Net). |
| `src/quoridor_model.pth` | Previous baseline champion weights (6-channel standard ResNet). |
| `models/quoridor_senet_model_gen_*.pth` | Backups of each accepted generation. |
| `src/latest_replay_buffer_senet.pt` | Saved state of the self-play replay buffer for seamless resume. |
| `src/evaluation_log_senet.txt` | Permanent record of all evaluation scores and acceptance decisions. |

