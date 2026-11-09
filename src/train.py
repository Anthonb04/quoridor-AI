import torch
import torch.nn as nn
import torch.nn.functional as F  
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
import math

from quoridor.game import Game
from quoridor.boardTypes import Direction, WallOrientation, Symbol
from quoridor.ai.mcts_multiprocess import MCTS_multiprocess as MCTS
from quoridor.ai.alphazero_mcts import AlphaZeroMCTS
from model import QuoridorNet
from quoridor.ai.baseline import play_match
from multiprocess_self_play import collect_self_play_data_multiprocess

import os
import sys
import shutil
import copy
import time

# Automatically ensure working directory is src/ so relative paths always resolve
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(_SCRIPT_DIR):
    os.chdir(_SCRIPT_DIR)
    if _SCRIPT_DIR not in sys.path:
        sys.path.insert(0, _SCRIPT_DIR)


# Global Constants
BOARD_SIZE = 9
NUM_CHANNELS = 8
ACTION_SIZE = 140
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_action_space_mapping(board_size=9):
    """
    Maps each of the 140 possible actions to a unique integer index (0-139).
    - 12 pawn movement (indices 0 to 11)
    - 64 horizontal walls (indices 12 to 75)
    - 64 vertical walls (indices 76 to 139    
    """
    action_to_idx = {}
    idx_to_action = {}

    # 1. Pawn movements (12 directions)
    for d in Direction:
        idx = d.value - 1
        action_to_idx[d] = idx
        idx_to_action[idx] = d

    # 2. Horizontal Wall placements
    for x in range(board_size - 1):
        for y in range(board_size - 1):
            idx = 12 + x * 8 + y
            action = (x, y, WallOrientation.HORIZONTAL)
            action_to_idx[action] = idx
            idx_to_action[idx] = action

    # 3. Vertical Wall placements
    for x in range(board_size - 1):
        for y in range(board_size - 1):
            idx = 76 + x * 8 + y
            action = (x, y, WallOrientation.VERTICAL)
            action_to_idx[action] = idx
            idx_to_action[idx] = action

    return action_to_idx, idx_to_action

ACTION_TO_IDX, IDX_TO_ACTION = get_action_space_mapping(BOARD_SIZE)


def compute_distance_map_81(h_walls, v_walls, target_y):
    """
    Computes a normalized [0, 1] shortest path distance heatmap from every cell
    on the 9x9 board to the target row (y=8 for active player, y=0 for opponent)
    using multi-source BFS in ~25 microseconds.
    """
    dist = [-1] * 81
    queue = [0] * 81
    head = 0
    tail = 0
    row_offset = target_y * 9
    for x in range(9):
        idx = row_offset + x
        dist[idx] = 0
        queue[tail] = idx
        tail += 1

    while head < tail:
        idx = queue[head]
        head += 1
        d = dist[idx] + 1
        cx = idx % 9
        cy = idx // 9

        if cy > 0 and h_walls[cy - 1][cx] == 0:
            nxt = idx - 9
            if dist[nxt] < 0:
                dist[nxt] = d
                queue[tail] = nxt
                tail += 1
        if cy < 8 and h_walls[cy][cx] == 0:
            nxt = idx + 9
            if dist[nxt] < 0:
                dist[nxt] = d
                queue[tail] = nxt
                tail += 1
        if cx > 0 and v_walls[cy][cx - 1] == 0:
            nxt = idx - 1
            if dist[nxt] < 0:
                dist[nxt] = d
                queue[tail] = nxt
                tail += 1
        if cx < 8 and v_walls[cy][cx] == 0:
            nxt = idx + 1
            if dist[nxt] < 0:
                dist[nxt] = d
                queue[tail] = nxt
                tail += 1

    arr = np.array([d if d >= 0 else 81 for d in dist], dtype=np.float32).reshape(9, 9)
    return arr / 81.0


def state_to_tensor(game_instance, num_channels=None):
    """
    Converts a game instance into a (C, 9, 9) tensor from the active player's perspective.
    Supports both C=6 (baseline) and C=8 (SE-Net with distance heatmaps).
    Returns: a torch.Tensor of shape (1, C, 9, 9) including batch dimension.
    """
    if num_channels is None:
        num_channels = NUM_CHANNELS

    board = game_instance.board
    w = board.width
    h = board.height
    active_player = game_instance.get_current_player()

    if board.players[0].playerID == active_player.playerID:
        opp_player = board.players[1]
    else:
        opp_player = board.players[0]

    state = np.zeros((num_channels, w, h), dtype=np.float32)
    max_walls = board.totalWalls

    if active_player.playerID == Symbol.PLAYER_1:
        # Player 1 perspective (no rotation)
        state[0, active_player.y, active_player.x] = 1.0
        state[1, opp_player.y, opp_player.x] = 1.0

        # H walls (h-1, w) -> (8, 9)
        h_arr = np.array(board.horizontalWalls, dtype=np.float32)
        state[2, :h-1, :w] = h_arr

        # V walls (h, w-1) -> (9, 8)
        v_arr = np.array(board.verticalWalls, dtype=np.float32)
        state[3, :h, :w-1] = v_arr

        state[4, :, :] = active_player.walls / max_walls
        state[5, :, :] = opp_player.walls / max_walls
    else:
        # Player 2 perspective (180 degree rotation)
        state[0, h - 1 - active_player.y, w - 1 - active_player.x] = 1.0
        state[1, h - 1 - opp_player.y, w - 1 - opp_player.x] = 1.0

        # Rotate H walls
        h_arr = np.array(board.horizontalWalls, dtype=np.float32)
        h_rot = np.ascontiguousarray(h_arr[::-1, ::-1])
        mask1 = (h_rot == 1.0)
        mask2 = (h_rot == 2.0)
        h_rot[mask1] = 2.0
        h_rot[mask2] = 1.0
        state[2, :h-1, :w] = h_rot

        # Rotate V walls
        v_arr = np.array(board.verticalWalls, dtype=np.float32)
        v_rot = np.ascontiguousarray(v_arr[::-1, ::-1])
        mask1 = (v_rot == 1.0)
        mask2 = (v_rot == 2.0)
        v_rot[mask1] = 2.0
        v_rot[mask2] = 1.0
        state[3, :h, :w-1] = v_rot

        state[4, :, :] = active_player.walls / max_walls
        state[5, :, :] = opp_player.walls / max_walls

    # Channel 6 & 7: Distance heatmaps (Active player goal y=8, Opponent goal y=0)
    if num_channels >= 8:
        eff_h = state[2, :h-1, :w]
        eff_v = state[3, :h, :w-1]
        state[6, :, :] = compute_distance_map_81(eff_h, eff_v, target_y=8)
        state[7, :, :] = compute_distance_map_81(eff_h, eff_v, target_y=0)

    return torch.from_numpy(state).unsqueeze(0)

class QuoridorDataset(Dataset):
    """PyTorch Dataset to handle training samples"""
    def __init__(self, data):
        # data is a list of tuples: (state_tensor, target_policy_probs, target value)
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        state, policy, value = self.data[idx]
        # Remove batch dimension from state tensor so DataLoader can batch them properly
        return state.squeeze(0), torch.tensor(policy, dtype=torch.float32), torch.tensor(value, dtype=torch.float32)

def collect_self_play_data(num_games=10, mcts_searches=200, is_alphazero=False, model=None, exp_moves=10):
    """
    Generates training data by playing games using MCTS.
    If is_alphazero is True, uses Neural Network-guided AlphaZero MCTS.
    """
    mcts_type = "AlphaZero MCTS" if is_alphazero else "Original MCTS"
    print(f"Generating training data by running {num_games} self-play games with {mcts_searches} {mcts_type} searches per game")
    data = []

    # MCTS configuration
    mcts_args = {
        'C': 1.41,
        'num_searches': mcts_searches,
        'depth_limit': 100,
        'verbose': False,
        'random_c': 0.99,
        'add_noise': True
    }

    # Initialize MCTS once outside the loop to avoid leaking multiprocessing pools!
    if is_alphazero:
        mcts = AlphaZeroMCTS(None, model, mcts_args)
    else:
        mcts = MCTS(None, mcts_args)

    for game_idx in range(num_games):
        game = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, max_turns=100)
        game_history = [] # To store (state_tensor, policy_probs, active_player_id)
        
        # Update the game instance for the reusable MCTS object
        mcts.game = game

        while not game.game_over():
            # Get state representation
            state_tensor = state_to_tensor(game)
            active_player = game.get_current_player()
            active_id = active_player.playerID

            # Run MCTS search from active player's perspective
            neutral_state = game.change_perspective()
            policy_probs = mcts.search(neutral_state)

            # Record state history
            game_history.append((state_tensor, policy_probs, active_id))

            # Select and execute action
            # For exploration during training, sample proportionally to visit counts for the first `exp_moves`
            if game.turn_count < exp_moves:
                # Add a tiny epsilon to avoid floating point errors
                probs_sum = np.sum(policy_probs)
                if probs_sum > 0:
                    normalized_probs = policy_probs / probs_sum
                    action_idx = np.random.choice(len(policy_probs), p=normalized_probs)
                else:
                    action_idx = np.random.choice(len(policy_probs))
            else:
                action_idx = np.argmax(policy_probs)
                
            action = game.int_to_player_action(action_idx)
            # Adapt action to the actual board perspective and play it
            action = game.change_perspectiv_for_action(action)
            
            # Double check if action fails path blocking (rotation asymmetry)
            test_game = game.clone()
            try:
                test_game.player_action(action)
            except RuntimeError:
                print("Shortest path")
                action = game.shortest_path_to_win_next_move(game.get_current_player())
                
            game.player_action(action)
            game.next_turn()

        # Determine winner and assign values
        winner = game.get_winner()
        print(f" Game {game_idx + 1} finished. Winner: {winner.playerID.value if winner else 'Draw'}")

        total_moves = len(game_history)
        
        # Calculate distance advantage if draw / timeout
        draw_margin = 0.0
        if winner is None:
            p1 = game.board.players[0]
            p2 = game.board.players[1]
            d1 = game.shortest_path_to_win(p1)
            d2 = game.shortest_path_to_win(p2)
            tot = d1 + d2
            if tot > 0:
                draw_margin = (d2 - d1) / tot  # positive if p1 closer

        for turn_index, (state_tensor, policy_probs, active_id) in enumerate(game_history):
            discount = 0.99 ** (total_moves - turn_index - 1)
            if winner is not None:
                if winner.playerID == active_id:
                    value = 1.0 * discount
                else:
                    value = -1.0 * discount
            else:
                p1 = game.board.players[0]
                player_margin = draw_margin if active_id == p1.playerID else -draw_margin
                # Scale by 0.8 so that reaching the goal (1.0) is strictly superior
                value = (0.8 * player_margin) * discount

            data.append((state_tensor, policy_probs, value))

    return data

def train(model, dataset_data, epochs=20, batch_size=32, lr=0.001):
    """
    Trains the network on the collected dataset.
    """
    dataset = QuoridorDataset(dataset_data)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    model.train()
    print("Starting training...")
    for epoch in range(epochs):
        epoch_policy_loss = 0.0
        epoch_value_loss = 0.0
        epoch_total_loss = 0.0

        for states, target_policies, target_values in loader:
            states = states.to(DEVICE)
            target_policies = target_policies.to(DEVICE)
            target_values = target_values.unsqueeze(1).to(DEVICE) # Shape (batch_size, 1)

            # Forward pass
            log_policies, values = model(states)

            # F.kl_div(log_policies, target_policies) is perfect for policy loss
            policy_loss = F.kl_div(log_policies, target_policies, reduction='batchmean')
            value_loss = F.mse_loss(values, target_values)
            total_loss = policy_loss + value_loss

            # Backward pass and optimization
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            epoch_policy_loss += policy_loss.item()
            epoch_value_loss += value_loss.item()
            epoch_total_loss += total_loss.item()

        print(f"Epoch {epoch+1:02d}/{epochs:02d} | "                           
            f"Policy Loss: {epoch_policy_loss/len(loader):.4f} | "           
            f"Value Loss: {epoch_value_loss/len(loader):.4f} | "             
            f"Total Loss: {epoch_total_loss/len(loader):.4f}")
        

def load_model(filepath="quoridor_senet_model.pth", default_channels=NUM_CHANNELS, default_se=True):
    """
    Universally loads a Quoridor model checkpoint. Automatically inspects weights
    to detect input channels (6 or 8) and SE blocks, creating the exact architecture.
    If the file does not exist, initializes a fresh model.
    """
    try:
        sd = torch.load(filepath, map_location=DEVICE, weights_only=True)
        in_channels = sd['conv_input.weight'].shape[1]
        has_se = any('se.' in k for k in sd.keys())
        print(f"Loaded checkpoint '{filepath}': input_channels={in_channels}, use_se={has_se}")
        model = QuoridorNet(board_size=BOARD_SIZE, input_channels=in_channels, use_se=has_se).to(DEVICE)
        model.load_state_dict(sd)
        model.eval()
        return model
    except FileNotFoundError:
        print(f"Checkpoint '{filepath}' not found. Initializing fresh model with input_channels={default_channels}, use_se={default_se}.")
        model = QuoridorNet(board_size=BOARD_SIZE, input_channels=default_channels, use_se=default_se).to(DEVICE)
        model.eval()
        return model

def save_training_data(data, filepath="latest_replay_buffer_senet.pt"):
    """Saves the collected training data (list of tuples) to disk."""
    torch.save(data, filepath)
    print(f"Saved {len(data)} training samples to {filepath}")

def load_training_data(filepath="latest_replay_buffer_senet.pt"):
    """Loads previously saved training data from disk."""
    try:
        data = torch.load(filepath, weights_only=False)
        print(f"Successfully loaded {len(data)} training samples from {filepath}")
        return data
    except FileNotFoundError:
        print(f"Error: Could not find {filepath}.")
        return []

def generate_and_save_mcts_data(num_games=10, searches=1000, filepath="mcts_data.pt"):
    """Runs original MCTS to collect data and saves it directly to disk."""
    data = collect_self_play_data(num_games=num_games, mcts_searches=searches, is_alphazero=False)
    save_training_data(data, filepath)
    return data

def train_from_scratch():
    # 1. Initialize Model
    model = QuoridorNet(board_size=BOARD_SIZE, input_channels=NUM_CHANNELS, use_se=True).to(DEVICE)
    
    # 2. Collect training data
    training_data = collect_self_play_data(num_games=100, mcts_searches=6000, exp_moves=30)
    
    # 3. Train the model
    train(model, training_data, epochs=30, batch_size=32, lr=0.001)
    
    # 4. Save the model weights
    torch.save(model.state_dict(), "quoridor_senet_model.pth")
    print("Model saved to quoridor_senet_model.pth!")
    return training_data

def evaluate_models(candidate_model, best_model, games=20, num_workers=10):
    """
    Pits the candidate model against the best model across parallel workers.
    Returns the number of games won by the candidate model, losses, and draws.
    """
    from multiprocess_self_play import evaluate_models_multiprocess
    return evaluate_models_multiprocess(candidate_model, best_model, games=games, num_searches=400, num_workers=num_workers)


def evaluate_baseline(candidate_model, baseline_agent_name="TryToBeSmart", games=10, num_workers=10):
    """
    Pits the candidate model against a classical baseline (TryToBeSmart) across parallel workers.
    Returns the number of games won by the candidate model, losses, and draws.
    """
    from multiprocess_self_play import evaluate_against_baseline_multiprocess
    return evaluate_against_baseline_multiprocess(candidate_model, baseline_agent_name=baseline_agent_name, games=games, num_searches=400, num_workers=num_workers)


def train_alphaZero_style(filepath="quoridor_senet_model.pth", training_data=None, data_it=100, evaluation_it=20, baseline_eval_it=10, baseline_agent_name="TryToBeSmart", exp_moves=10, epoch=20, batch_size=32, lr=0.001, max_data_size=50000, generation=0) -> list:
    """Trains the network AlphaZero-style via self-play, then updates the model.

    The model plays games against itself to generate training data. It then trains 
    on this new data, evaluates the new weights against both a classical baseline 
    (TryToBeSmart) and the previous champion model. It must achieve >= 55% score 
    against both to be crowned the new champion.

    Args:
        filepath: The path to the saved model file. Defaults to "quoridor_senet_model.pth".
        training_data: Existing training data list to append to. If None, a new 
            list is initialized.
        data_it: The number of self-play iterations to run for data generation.
        evaluation_it: The number of games played against the previous champion.
        baseline_eval_it: The number of games played against the classical baseline.
        baseline_agent_name: Name of baseline agent ("TryToBeSmart" or "TryToBeSmartWithRandomBlocking").
        exp_moves: The number of opening moves where exploration (randomness/noise) 
            is enforced.
        epoch: The number of training epochs to run on the newly generated data.
        batch_size: The mini-batch size for the neural network training.
        lr: The learning rate for the optimizer.
        max_data_size: Maximum number of states to keep in the replay buffer.
        generation: Current generation counter for logging.

    Returns:
        - training_data: The updated list of collected training data.
    """

    if training_data is None:
        training_data = []

    # 1. Initialize Model
    best_model = load_model(filepath)

    # 2. Collect training data (now using parallel processes with 400 searches)
    new_data = collect_self_play_data_multiprocess(num_games=data_it, mcts_searches=400, model=best_model, exp_moves=exp_moves, num_workers=11)
    training_data.extend(new_data)
    
    # Enforce maximum replay buffer size (keep only the newest data)
    if len(training_data) > max_data_size:
        print(f"Replay buffer exceeded {max_data_size}. Discarding {len(training_data) - max_data_size} oldest samples.")
        training_data = training_data[-max_data_size:]
    else:
        print(f"Current replay buffer size: {len(training_data)} samples.")
    
    # Save the updated replay buffer immediately so data is NEVER lost
    save_training_data(training_data, filepath="latest_replay_buffer_senet.pt")
    print("Replay buffer checkpoint saved to latest_replay_buffer_senet.pt.")

    # 3. Train the new model
    candidate_model = copy.deepcopy(best_model)
    train(candidate_model, training_data, epochs=epoch, batch_size=batch_size, lr=lr)

    # Save candidate model checkpoint to disk before evaluation
    torch.save(candidate_model.state_dict(), "candidate_model.pth")
    print("Candidate model checkpoint saved to candidate_model.pth.")

    # 4. Two-Stage Model Gating Evaluation:
    # Candidate must score at least 55% of points (draws = 0.5) against BOTH:
    # Stage 1: Classical baseline (sanity check)
    # Stage 2: Current champion / previous model (best_model)
    # Fail-fast: If candidate fails against the baseline, reject immediately and skip champion matches.
    log_file = "evaluation_log_senet.txt" if "senet" in filepath else "evaluation_log.txt"

    # --- STAGE 1: Baseline Evaluation (TryToBeSmartAgent) ---
    baseline_threshold = baseline_eval_it * 0.55
    print(f"\n--- Stage 1: Evaluating Candidate vs {baseline_agent_name} ({baseline_eval_it} games) ---")
    try:
        base_wins, base_losses, base_draws = evaluate_baseline(candidate_model, baseline_agent_name=baseline_agent_name, games=baseline_eval_it)
    except Exception as e:
        print(f"Baseline evaluation error: {e}. Keeping current champion.")
        import traceback
        traceback.print_exc()
        base_wins, base_losses, base_draws = 0, baseline_eval_it, 0

    base_points = base_wins + 0.5 * base_draws
    if base_points < baseline_threshold:
        print(f"New model rejected (failed baseline)! Score: {base_points:.1f}/{baseline_eval_it} (Threshold: {baseline_threshold:.1f}) | Wins: {base_wins}, Losses: {base_losses}, Draws: {base_draws}. Skipping champion evaluation.")
        status = f"Rejected (Failed Baseline: {base_points:.1f}/{baseline_eval_it} [{base_wins}W-{base_losses}L-{base_draws}D])"
        with open(log_file, "a") as f:
            f.write(f"Generation {generation}: {status}\n")
        return training_data

    print(f"Stage 1 Passed! Score: {base_points:.1f}/{baseline_eval_it} vs {baseline_agent_name}. Proceeding to Stage 2 (Champion match)...")

    # --- STAGE 2: Champion Evaluation (best_model) ---
    champ_threshold = evaluation_it * 0.55
    print(f"\n--- Stage 2: Evaluating Candidate vs Current Champion ({evaluation_it} games) ---")
    try:
        candidate_wins, losses, draws = evaluate_models(candidate_model, best_model, games=evaluation_it)
    except Exception as e:
        print(f"Champion evaluation error: {e}. Keeping current champion and preserving training data.")
        import traceback
        traceback.print_exc()
        candidate_wins, losses, draws = 0, evaluation_it, 0

    candidate_points = candidate_wins + 0.5 * draws
    if candidate_points >= champ_threshold:
        print(f"New model accepted! Won both baseline ({base_points:.1f}/{baseline_eval_it}) and champion ({candidate_points:.1f}/{evaluation_it})!")
        status = f"Accepted (Baseline: {base_points:.1f}/{baseline_eval_it} [{base_wins}W-{base_losses}L-{base_draws}D] | Champion: {candidate_points:.1f}/{evaluation_it} [{candidate_wins}W-{losses}L-{draws}D])"
        best_model = candidate_model
        # Save the new best model to disk
        torch.save(best_model.state_dict(), filepath)
        print(f"New best model saved to {filepath}")
    else:
        print(f"New model rejected (failed champion). Score: {candidate_points:.1f}/{evaluation_it} (Threshold: {champ_threshold:.1f}) | Wins: {candidate_wins}, Losses: {losses}, Draws: {draws}. Keeping old champion.")
        status = f"Rejected (Failed Champion: Baseline: {base_points:.1f}/{baseline_eval_it} [{base_wins}W-{base_losses}L-{base_draws}D] | Champion: {candidate_points:.1f}/{evaluation_it} [{candidate_wins}W-{losses}L-{draws}D])"

    with open(log_file, "a") as f:
        f.write(f"Generation {generation}: {status}\n")

    return training_data

def generate_more_mcts_training_data(iteration=5, matches=500):
    iteration_durations = []
    data = []
    for i in range(matches):
        iteration_time_start = time.time()

        print(f"\n========== ITERATION {i+1}/{iteration} ==========")
        # Calculate and print ETA if we have previous data
        if iteration_durations:
            avg_duration = sum(iteration_durations) / len(iteration_durations)
            iterations_remaining = iteration - i
            eta_seconds = avg_duration * iterations_remaining
            eta_hours = int(eta_seconds // 3600)
            eta_minutes = int((eta_seconds % 3600) // 60)
            print(f"Estimated Time Remaining: ~{eta_hours}h {eta_minutes}m")

        new_data = collect_self_play_data(num_games=iteration, mcts_searches=6000, model=None, exp_moves=30)
        data.extend(new_data)

        iteration_time_end = time.time()
        iteration_durations.append(iteration_time_end - iteration_time_start)

    return data


        


        



            
if __name__ == "__main__":
    # Example usage for continuous AlphaZero training loop:
    # 
    # filepath = "quoridor_model.pth"
    # data = []
    # for generation in range(10): # Run 10 generations of self-improvement
    #     print(f"\n========== GENERATION {generation+1} ==========")
    #     data = train_alphaZero_style(
    #         filepath=filepath, 
    #         training_data=data, 
    #         data_it=20,          # 20 self-play games per generation
    #         evaluation_it=10,    # 10 games to evaluate
    #         exp_moves=10
    #     )


    if os.path.exists("quoridor_senet_model.pth") and os.path.exists("latest_replay_buffer_senet.pt"):
        print("\n--- Resuming from previous SE-Net training session ---")
        data = load_training_data("latest_replay_buffer_senet.pt")
    elif os.path.exists("merged_training_data.pt"):
        raw_data = load_training_data("merged_training_data.pt")
        if raw_data and raw_data[0][0].shape[1] == NUM_CHANNELS:
            print("\n--- Starting fresh: Pre-training SE-Net on 8-channel synthetic data ---")
            data = raw_data
            model = QuoridorNet(board_size=BOARD_SIZE, input_channels=NUM_CHANNELS, use_se=True).to(DEVICE)
            train(model, data, epochs=5, batch_size=256, lr=0.001)
            torch.save(model.state_dict(), "quoridor_senet_model.pth")
            random.shuffle(data)
            print(f"Retained {len(data)} synthetic samples in replay buffer to anchor self-play training.")
        else:
            ch_count = raw_data[0][0].shape[1] if raw_data else 0
            print(f"\nNotice: merged_training_data.pt contains {ch_count}-channel data from baseline training.")
            print(f"To pretrain SE-Net with 8-channel synthetic data, run:")
            print(f"  python3 src/generate_synthetic_data_with_try_to_be_smart.py")
            model = QuoridorNet(board_size=BOARD_SIZE, input_channels=NUM_CHANNELS, use_se=True).to(DEVICE)
            torch.save(model.state_dict(), "quoridor_senet_model.pth")
            data = []
    else:
        print("\n--- Initializing fresh SE-Net (8-channel with Distance Heatmaps) ---")
        model = QuoridorNet(board_size=BOARD_SIZE, input_channels=NUM_CHANNELS, use_se=True).to(DEVICE)
        torch.save(model.state_dict(), "quoridor_senet_model.pth")
        data = []

    epoch = 3
    batch_size = 256
    os.makedirs("../models", exist_ok=True)
    
    start_generation = 0
    if os.path.exists("../models"):
        existing_models = os.listdir("../models")
        gen_numbers = []
        for file in existing_models:
            if file.startswith("quoridor_senet_model_gen_") and file.endswith(".pth"):
                try:
                    gen_num = int(file.replace("quoridor_senet_model_gen_", "").replace(".pth", ""))
                    gen_numbers.append(gen_num)
                except ValueError:
                    pass
        if gen_numbers:
            start_generation = max(gen_numbers)
            print(f"Detected previous SE-Net models. Resuming from Generation {start_generation + 1}!")

    total_generations = 100
    gen_durations = []
    
    for generation in range(start_generation, start_generation + total_generations):
        gen_start_time = time.time()
        print(f"\n========== SE-NET GENERATION {generation+1}/{start_generation + total_generations} ==========")
        
        # Calculate and print ETA if we have previous data
        if gen_durations:
            avg_duration = sum(gen_durations) / len(gen_durations)
            gens_remaining = (start_generation + total_generations) - generation
            eta_seconds = avg_duration * gens_remaining
            eta_hours = int(eta_seconds // 3600)
            eta_minutes = int((eta_seconds % 3600) // 60)
            print(f"Estimated Time Remaining: ~{eta_hours}h {eta_minutes}m")
        

        data = train_alphaZero_style(filepath="quoridor_senet_model.pth", training_data=data, data_it=330, evaluation_it=20, baseline_eval_it=10, baseline_agent_name="TryToBeSmart", exp_moves=2, epoch=epoch, batch_size=batch_size, lr=0.0002, max_data_size=140000, generation=generation+1)
        
        # Save a backup for this generation
        backup_path = f"../models/quoridor_senet_model_gen_{generation+1}.pth"
        shutil.copy("quoridor_senet_model.pth", backup_path)
        print(f"Generation {generation+1} model backed up to {backup_path}")
        
        # Save the current state of the replay buffer
        save_training_data(data, filepath="latest_replay_buffer_senet.pt")
        print(f"Replay buffer saved. You can safely stop and resume training now.")
        
        gen_end_time = time.time()
        gen_durations.append(gen_end_time - gen_start_time)
        
        # Keep only the last 5 generations for the moving average to adapt to batch size changes
        if len(gen_durations) > 5:
            gen_durations.pop(0)
