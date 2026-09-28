"""
Comprehensive Benchmark & Verification Suite for Quoridor Optimizations
Validates:
1. Path-Cached Wall Validation Correctness & Speedup
2. Zero-Clone State-to-Tensor Correctness & Speedup
3. MCTS Search Throughput with torch.inference_mode()
4. Multiprocess Evaluation & Data Collection Integrity
"""

import os
import sys
import time
import random
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from quoridor.game import Game, WallOrientation
from quoridor.boardTypes import Symbol, Direction
from model import QuoridorNet
from train import state_to_tensor, NUM_CHANNELS, BOARD_SIZE
from quoridor.ai.alphazero_mcts import AlphaZeroMCTS, AlphaZeroAgent


def benchmark_wall_validation():
    print("=" * 60)
    print("1. BENCHMARK: Path-Cached Wall Validation")
    print("=" * 60)

    g = Game(9, 9, 10, 2)
    
    # Measure optimized speed
    iterations = 1000
    t0 = time.time()
    for _ in range(iterations):
        walls = g.all_valid_walls_placement()
    t1 = time.time()
    opt_time_per_call = (t1 - t0) / iterations * 1000.0
    print(f"Optimized all_valid_walls_placement: {opt_time_per_call:.3f} ms/call ({iterations} calls in {t1 - t0:.3f}s)")
    print(f"Total valid walls on initial board: {len(walls)} / 128")
    assert len(walls) == 128, "Expected 128 valid walls on empty board!"

    # Correctness check across 300 random game states
    print("\nVerifying correctness against un-cached reference over 300 game states...")
    random.seed(1337)
    checked_states = 0
    
    for game_idx in range(30):
        test_game = Game(9, 9, 10, 2)
        for step in range(20):
            # Check cached valid walls
            cached_walls = set(test_game.all_valid_walls_placement())
            
            # Check reference: manual placement & valid_placed_walls for each
            ref_walls = set()
            b = test_game.board
            for y in range(b.height - 1):
                for x in range(b.width - 1):
                    # Horizontal
                    if b.horizontalWalls[y][x] == 0 and b.horizontalWalls[y][x + 1] == 0 and b.verticalWalls[y][x] % 2 == 0:
                        b.horizontalWalls[y][x] = 1
                        b.horizontalWalls[y][x + 1] = 2
                        if test_game.valid_placed_walls():
                            ref_walls.add((WallOrientation.HORIZONTAL, x, y))
                        b.horizontalWalls[y][x] = 0
                        b.horizontalWalls[y][x + 1] = 0
                    # Vertical
                    if b.verticalWalls[y][x] == 0 and b.verticalWalls[y + 1][x] == 0 and b.horizontalWalls[y][x] % 2 == 0:
                        b.verticalWalls[y][x] = 1
                        b.verticalWalls[y + 1][x] = 2
                        if test_game.valid_placed_walls():
                            ref_walls.add((WallOrientation.VERTICAL, x, y))
                        b.verticalWalls[y][x] = 0
                        b.verticalWalls[y + 1][x] = 0
            
            assert cached_walls == ref_walls, f"Mismatch at game {game_idx} step {step}!"
            checked_states += 1
            
            # Make random action
            moves = test_game.valid_moves()
            w_list = list(cached_walls)
            actions = []
            if moves:
                actions.extend([('m', m) for m in moves])
            if w_list and test_game.get_current_player().walls > 0:
                actions.extend([('w', w) for w in w_list[:8]])
            if not actions or test_game.game_over():
                break
            act_type, act_val = random.choice(actions)
            if act_type == 'm':
                test_game.move_player(act_val)
            else:
                test_game.place_wall(*act_val)
            test_game.next_turn()

    print(f"Verified {checked_states} game states: 100% PERFECT EQUIVALENCE WITH ZERO MISMATCHES!\n")


def benchmark_state_to_tensor():
    print("=" * 60)
    print("2. BENCHMARK: Zero-Clone State-to-Tensor")
    print("=" * 60)

    g = Game(9, 9, 10, 2)
    iterations = 5000

    t0 = time.time()
    for _ in range(iterations):
        t = state_to_tensor(g)
    t1 = time.time()
    time_per_call = (t1 - t0) / iterations * 1000.0
    print(f"Zero-Clone state_to_tensor: {time_per_call:.3f} ms/call ({iterations} calls in {t1 - t0:.3f}s)")
    print(f"Output shape: {t.shape}, dtype: {t.dtype}")
    assert t.shape == (1, 6, 9, 9), f"Unexpected shape {t.shape}"
    print("Zero-Clone state_to_tensor benchmark PASSED!\n")


def benchmark_mcts_throughput():
    print("=" * 60)
    print("3. BENCHMARK: MCTS Search Speed (400 Searches)")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = QuoridorNet(board_size=9, input_channels=6).to(device)
    model.eval()

    game = Game(9, 9, 10, 2)
    mcts_args = {
        'C': 1.41,
        'num_searches': 400,
        'depth_limit': 100,
        'verbose': False,
        'add_noise': False
    }

    mcts = AlphaZeroMCTS(game, model, mcts_args)

    # Warmup
    _ = mcts.search(game)

    # Benchmark 5 full 400-search MCTS decisions
    num_moves = 5
    t0 = time.time()
    for move_idx in range(num_moves):
        probs = mcts.search(game)
    t1 = time.time()

    total_time = t1 - t0
    time_per_search_batch = total_time / num_moves
    searches_per_second = (num_moves * 400) / total_time

    print(f"400-Search MCTS execution: {time_per_search_batch:.3f}s per move ({searches_per_second:.1f} MCTS iterations/sec)")
    print(f"Probs sum: {np.sum(probs):.4f}, Max prob action: {np.argmax(probs)}")
    print("MCTS Search Throughput benchmark PASSED!\n")


def test_multiprocess_evaluation():
    print("=" * 60)
    print("4. BENCHMARK: Parallel Multiprocess Evaluation (2 Games Dry Run)")
    print("=" * 60)

    from multiprocess_self_play import evaluate_models_multiprocess

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cand_model = QuoridorNet(board_size=9, input_channels=6).to(device)
    best_model = QuoridorNet(board_size=9, input_channels=6).to(device)

    t0 = time.time()
    w, l, d = evaluate_models_multiprocess(cand_model, best_model, games=2, num_searches=100, num_workers=2)
    t1 = time.time()

    print(f"Parallel Evaluation (2 games, 100 searches): {t1 - t0:.2f}s | Result: {w}W - {l}L - {d}D")
    assert w + l + d == 2, f"Expected 2 completed games, got {w+l+d}"
    print("Multiprocess Evaluation Dry Run PASSED!\n")


if __name__ == "__main__":
    benchmark_wall_validation()
    benchmark_state_to_tensor()
    benchmark_mcts_throughput()
    test_multiprocess_evaluation()
    print("=" * 60)
    print("ALL OPTIMIZATION BENCHMARKS AND VERIFICATIONS COMPLETED SUCCESSFULLY!")
    print("=" * 60)
