"""
Quoridor AlphaZero Head-to-Head Model Tournament Arena
Enables pitting two arbitrary models against each other across parallel workers:
Supports different architectures (e.g., 6-channel Baseline vs 8-channel SE-Net).
"""

import os
import sys
import argparse
import time
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import QuoridorNet
from multiprocess_self_play import evaluate_models_multiprocess


def load_model_for_eval(filepath, device):
    """Loads a model from a checkpoint, auto-detecting input channels and SE block configuration."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file '{filepath}' does not exist.")

    sd = torch.load(filepath, map_location=device, weights_only=True)
    in_channels = sd['conv_input.weight'].shape[1]
    has_se = any('se.' in k for k in sd.keys())

    arch_name = f"{in_channels}-channel {'SE-Net' if has_se else 'Standard ResNet'}"
    print(f"Loading '{filepath}': {arch_name}")

    model = QuoridorNet(board_size=9, input_channels=in_channels, use_se=has_se).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model, arch_name


def compare_models(model_a_path, model_b_path, games=20, searches=400, workers=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print("QUORIDOR ALPHAZERO HEAD-TO-HEAD TOURNAMENT")
    print(f"Hardware Device: {device}")
    print(f"Match Format: {games} games | {searches} MCTS searches/move | {workers} workers")
    print("=" * 65)

    model_a, desc_a = load_model_for_eval(model_a_path, device)
    model_b, desc_b = load_model_for_eval(model_b_path, device)

    print(f"Model A: {model_a_path} ({desc_a})")
    print(f"Model B: {model_b_path} ({desc_b})")
    print("=" * 65)

    t0 = time.time()
    # evaluate_models_multiprocess pits candidate (Model B) against best (Model A)
    b_wins, a_wins, draws = evaluate_models_multiprocess(
        candidate_model=model_b,
        best_model=model_a,
        games=games,
        num_searches=searches,
        num_workers=workers
    )
    t1 = time.time()

    total_time = t1 - t0
    score_a = a_wins + 0.5 * draws
    score_b = b_wins + 0.5 * draws
    winrate_a = (score_a / games) * 100.0
    winrate_b = (score_b / games) * 100.0

    print("\n" + "=" * 65)
    print("FINAL TOURNAMENT RESULTS")
    print("=" * 65)
    print(f"Total Matches Played: {games} in {total_time:.1f}s ({total_time / games:.1f}s/game)")
    print(f"Model A ({os.path.basename(model_a_path)}): {a_wins} Wins ({winrate_a:.1f}% score)")
    print(f"Model B ({os.path.basename(model_b_path)}): {b_wins} Wins ({winrate_b:.1f}% score)")
    print(f"Draws: {draws} ({draws/games*100:.1f}%)")
    print("=" * 65)

    if score_b > score_a:
        margin = score_b - score_a
        print(f"WINNER: Model B ({os.path.basename(model_b_path)}) outperforms Model A by +{margin:.1f} points!")
    elif score_a > score_b:
        margin = score_a - score_b
        print(f"WINNER: Model A ({os.path.basename(model_a_path)}) outperforms Model B by +{margin:.1f} points!")
    else:
        print("RESULT: Perfect Tie! Both models scored exactly 50.0%.")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pits two Quoridor AlphaZero models against each other.")
    parser.add_argument("--model-a", type=str, default="src/quoridor_model.pth", help="Path to Model A (baseline champion)")
    parser.add_argument("--model-b", type=str, default="src/quoridor_senet_model.pth", help="Path to Model B (SE-Net)")
    parser.add_argument("--games", type=int, default=20, help="Number of games to play")
    parser.add_argument("--searches", type=int, default=400, help="MCTS searches per move")
    parser.add_argument("--workers", type=int, default=10, help="Parallel workers")

    args = parser.parse_args()
    compare_models(args.model_a, args.model_b, games=args.games, searches=args.searches, workers=args.workers)
