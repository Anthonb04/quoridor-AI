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
import shutil
import copy
import time


# Global Constants
BOARD_SIZE = 9
NUM_CHANNELS = 6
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


def state_to_tensor(game_instance):
    """
    Converts a game instance into a (6, 9, 9) tensor from the active player's perspective.
    Returns: a torch.Tensor of shape (1, 6, 9, 9) including batch dimension.
    """
    # 1. Rotate board to the current active player's perspective
    neutral_state = game_instance.change_perspective()
    board_size = neutral_state.board.width

    active_player = neutral_state.get_current_player()
    opponent = None
    for player in neutral_state.board.players:
        if player.playerID != active_player.playerID:
            opponent = player
            break

    state = np.zeros((NUM_CHANNELS, board_size, board_size), dtype=np.float32)

    # Channel 0: Active player position
    state[0, active_player.y, active_player.x] = 1.0

    # Channel 1: Opponent position
    if opponent is not None:
        state[1, opponent.y, opponent.x] = 1.0

    # Channel 2: Horizontal Walls (padded to 9x9)
    h_walls = np.array(neutral_state.board.horizontalWalls, dtype=np.float32)
    state[2, :board_size-1, :board_size] = h_walls

    # Channel 3: Vertical Walls (padded to 9x9)
    v_walls = np.array(neutral_state.board.verticalWalls, dtype=np.float32)
    state[3, :board_size, :board_size-1] = v_walls

    # Channel 4: Active player's remaining walls (normalized)
    max_walls = neutral_state.board.totalWalls
    state[4, :, :] = active_player.walls / max_walls

    # Channel 5: Opponent's remaining walls (normalized)
    if opponent is not None:
        state[5, :, :] = opponent.walls / max_walls

    return torch.tensor(state, dtype=torch.float32).unsqueeze(0)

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
        'add_noise': True,
        'dirichlet_alpha': 0.3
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
        

def load_model(filepath="quoridor_model.pth"):
    # 1. Initialize Model                                                      
    model = QuoridorNet(board_size=BOARD_SIZE, input_channels=NUM_CHANNELS).to(DEVICE)  
    try:
        model.load_state_dict(torch.load(filepath, map_location=DEVICE))
        model.eval()
        print(f"Successfully loaded model from {filepath}")
    except FileNotFoundError:
        print(f"Error: Could not find {filepath}. Have you trained the model yet?")
        exit(1)
    return model

def save_training_data(data, filepath="training_data.pt"):
    """Saves the collected training data (list of tuples) to disk."""
    torch.save(data, filepath)
    print(f"Saved {len(data)} training samples to {filepath}")

def load_training_data(filepath="training_data.pt"):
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
    model = QuoridorNet(board_size=BOARD_SIZE, input_channels=NUM_CHANNELS).to(DEVICE)                                                                       
                                                                                
    # 2. Collect training data                                                                                                                         
    training_data = collect_self_play_data(num_games=100, mcts_searches=6000, exp_moves=30)     
                                                                                
    # 3. Train the model                                                       
    train(model, training_data, epochs=30, batch_size=32, lr=0.001)                      
                                                                                
    # 4. Save the model weights                                                
    torch.save(model.state_dict(), "quoridor_model.pth")                       
    print("Model saved to quoridor_model.pth!")
    return training_data

def evaluate_models(candidate_model, best_model, games=20):
    """
    Pits the candidate model against the best model.
    Returns the number of games won by the candidate model.
    """
    from quoridor.ai.alphazero_mcts import AlphaZeroAgent
    
    print(f"\n--- Evaluating Candidate Model vs Best Model ({games} games) ---")
    
    # 200 searches provides an accurate and reliable evaluation matching self-play strength
    candidate_agent = AlphaZeroAgent(candidate_model, num_searches=200)
    candidate_agent.name = "Candidate Model"
    
    best_agent = AlphaZeroAgent(best_model, num_searches=200)
    best_agent.name = "Best Model"
    
    candidate_wins = 0
    candidate_losses = 0
    draws = 0
    
    for i in range(games):
        game = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, max_turns=200)
        
        # Alternate starting player
        if i % 2 == 0:
            res = play_match(candidate_agent, best_agent, game, verbose=False)
            if res == 1:
                candidate_wins += 1
            elif res == -1:
                candidate_losses += 1
            elif res == 0:
                draws += 1
        else:
            res = play_match(best_agent, candidate_agent, game, verbose=False)
            if res == -1:
                candidate_wins += 1
            elif res == 1:
                candidate_losses += 1
            elif res == 0:
                draws += 1
                
        print(f"Eval Game {i+1}/{games} finished. Candidate total wins: {candidate_wins}")
        
    return candidate_wins, candidate_losses, draws

def train_alphaZero_style(filepath="quoridor_model.pth", training_data=None, data_it=100, evaluation_it=20, exp_moves=10, epoch=20, batch_size=32, lr=0.001, max_data_size=50000, generation=0) -> list:
    """Trains the network AlphaZero-style via self-play, then updates the model.

    The model plays games against itself to generate training data. It then trains 
    on this new data, evaluates the new weights against the old ones, and the winner 
    becomes the base model for the next iteration.

    Args:
        filepath: The path to the saved model file. Defaults to "quoridor_model.pth".
        training_data: Existing training data list to append to. If None, a new 
            list is initialized.
        data_it: The number of self-play iterations to run for data generation.
        evaluation_it: The number of games played to evaluate if the new model 
            outperforms the old one.
        exp_moves: The number of opening moves where exploration (randomness/noise) 
            is enforced.
        epoch: The number of training epochs to run on the newly generated data.
        batch_size: The mini-batch size for the neural network training.
        lr: The learning rate for the optimizer.
        max_data_size: Maximum number of states to keep in the replay buffer.

    Returns:
        - training_data: The updated list of collected training data.
    """

    if training_data is None:
        training_data = []

    # 1. Initialize Model                                                      
    best_model = load_model(filepath)

    
    # 2. Collect training data (now using parallel processes!)
    # Reduced searches from 2000 to 200 to significantly speed up generation
    new_data = collect_self_play_data_multiprocess(num_games=data_it, mcts_searches=200, model=best_model, exp_moves=exp_moves, num_workers=11)
    training_data.extend(new_data)
    
    # Enforce maximum replay buffer size (keep only the newest data)
    if len(training_data) > max_data_size:
        print(f"Replay buffer exceeded {max_data_size}. Discarding {len(training_data) - max_data_size} oldest samples.")
        training_data = training_data[-max_data_size:]
    else:
        print(f"Current replay buffer size: {len(training_data)} samples.")
    
    # Save the updated replay buffer immediately so data is NEVER lost
    save_training_data(training_data, filepath="latest_replay_buffer.pt")
    print("Replay buffer checkpoint saved to latest_replay_buffer.pt.")

    # 3. Train the new model
    candidate_model = copy.deepcopy(best_model)
    train(candidate_model, training_data, epochs=epoch, batch_size=batch_size, lr=lr)

    # Save candidate model checkpoint to disk before evaluation
    torch.save(candidate_model.state_dict(), "candidate_model.pth")
    print("Candidate model checkpoint saved to candidate_model.pth.")

    # 4. Evaluate the two models
    try:
        candidate_wins, losses, draws = evaluate_models(candidate_model, best_model, games=evaluation_it)
    except Exception as e:
        print(f"Evaluation error: {e}. Keeping current champion and preserving training data.")
        import traceback
        traceback.print_exc()
        candidate_wins, losses, draws = 0, evaluation_it, 0
    
    # AlphaZero model gating: The candidate must win at least 55% of games to replace the champion.
    # This prevents catastrophic policy degradation and ensures monotonic improvement.
    win_threshold = int(math.ceil(evaluation_it * 0.55))
    status = "Rejected"
    if candidate_wins >= win_threshold:
        print(f"New model accepted! Wins: {candidate_wins}/{evaluation_it} (Threshold: {win_threshold})")
        status = "Accepted"
        best_model = candidate_model
        # Save the new best model to disk
        torch.save(best_model.state_dict(), filepath)
        print(f"New best model saved to {filepath}")
    else:
        print(f"New model rejected. Wins: {candidate_wins}/{evaluation_it} (Threshold: {win_threshold}). Keeping old champion.")

    with open("evaluation_log.txt", "a") as f:
        f.write(f"Generation {generation}: {status} (Wins: {candidate_wins}, Losses: {losses}, Draws: {draws})\n")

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


    if os.path.exists("quoridor_model.pth") and os.path.exists("latest_replay_buffer.pt"):
        print("\n--- Resuming from previous training session ---")
        data = load_training_data("latest_replay_buffer.pt")
    else:
        print("\n--- Starting fresh: Pre-training on synthetic data ---")
        data = load_training_data("merged_training_data.pt")
        model = QuoridorNet(board_size=BOARD_SIZE, input_channels=NUM_CHANNELS).to(DEVICE) 
        train(model, data, epochs=5, batch_size=256, lr=0.001)
        torch.save(model.state_dict(), "quoridor_model.pth")
        
        # Retain a reservoir of synthetic data in the replay buffer to prevent catastrophic forgetting
        random.shuffle(data)
        data = data
        print(f"Retained {len(data)} synthetic samples in replay buffer to anchor self-play training.")

    # generate_more_mcts_training_data is removed here because it uses Original MCTS (no model)
    # and takes weeks to finish. We jump straight to AlphaZero training!
    
    epoch = 3
    batch_size = 256
    os.makedirs("../models", exist_ok=True)
    
    start_generation = 0
    if os.path.exists("../models"):
        existing_models = os.listdir("../models")
        gen_numbers = []
        for file in existing_models:
            if file.startswith("quoridor_model_gen_") and file.endswith(".pth"):
                try:
                    gen_num = int(file.replace("quoridor_model_gen_", "").replace(".pth", ""))
                    gen_numbers.append(gen_num)
                except ValueError:
                    pass
        if gen_numbers:
            start_generation = max(gen_numbers)
            print(f"Detected previous models. Resuming from Generation {start_generation + 1}!")

    total_generations = 100
    gen_durations = []
    
    for generation in range(start_generation, start_generation + total_generations):
        gen_start_time = time.time()
        print(f"\n========== GENERATION {generation+1}/{start_generation + total_generations} ==========")
        
        # Calculate and print ETA if we have previous data
        if gen_durations:
            avg_duration = sum(gen_durations) / len(gen_durations)
            gens_remaining = (start_generation + total_generations) - generation
            eta_seconds = avg_duration * gens_remaining
            eta_hours = int(eta_seconds // 3600)
            eta_minutes = int((eta_seconds % 3600) // 60)
            print(f"Estimated Time Remaining: ~{eta_hours}h {eta_minutes}m")
        

        data = train_alphaZero_style(filepath="quoridor_model.pth", training_data=data, data_it=550, evaluation_it=20, exp_moves=10, epoch=epoch, batch_size=batch_size, lr=0.001, max_data_size=140000, generation=generation+1)
        
        # Save a backup for this generation
        backup_path = f"../models/quoridor_model_gen_{generation+1}.pth"
        shutil.copy("quoridor_model.pth", backup_path)
        print(f"Generation {generation+1} model backed up to {backup_path}")
        
        # Save the current state of the replay buffer
        save_training_data(data, filepath="latest_replay_buffer.pt")
        print(f"Replay buffer saved. You can safely stop and resume training now.")
        
        gen_end_time = time.time()
        gen_durations.append(gen_end_time - gen_start_time)
        
        # Keep only the last 5 generations for the moving average to adapt to batch size changes
        if len(gen_durations) > 5:
            gen_durations.pop(0)
