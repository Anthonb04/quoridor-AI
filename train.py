import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.multiprocessing import Pool, set_start_method
from collections import deque
import random
import numpy as np
import math
import os
from functools import partial
import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend for interactive plotting
import matplotlib.pyplot as plt

from game import Game # Assuming your game logic is here
from boardTypes import Direction, WallOrientation # Needed for actions
from model import QuoridorNet

from baseline_quoridor import benchmark_against_baselines
from ai_agent_wrapper import AIModelAgent

# --- Hyperparameters ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BOARD_SIZE = 9
NUM_CHANNELS = 7 # Number of channels in the state tensor (added goal channel)
NUM_EPOCHS = 30
GAMES_PER_EPOCH = 256 # Reduced for faster epochs (was 1024)
BATCH_SIZE = 2048 # Batch size for training
LEARNING_RATE = 0.01
MODEL_SAVE_PATH = "quoridor_model.pth"
NUM_WORKERS = os.cpu_count() or 1 # Use all available CPU cores for self-play
USE_GPU_SEQUENTIAL = torch.cuda.is_available() # Set to True to use GPU without multiprocessing (often faster)

FIRST_WALL = False
GUIDED_MOVE_INITIAL = 0.2  # Initial guided move probability (20%)
GUIDED_MOVE_DECAY_EPOCHS = 7  # Epochs until guided probability reaches ~0

# Temperature for sampling (adds noise/exploration to maximize training diversity)
TEMPERATURE_INITIAL = 1.3  # High temperature = more exploration
TEMPERATURE_FINAL = 0.3  # Low temperature = more exploitation
TEMPERATURE_DECAY_MOVES = 20  # Number of moves before temperature reaches minimum

def get_temperature(move_number):
    """Calculate temperature with linear decay during the game."""
    if move_number >= TEMPERATURE_DECAY_MOVES:
        return TEMPERATURE_FINAL
    # Linear decay from initial to final
    progress = move_number / TEMPERATURE_DECAY_MOVES
    return TEMPERATURE_INITIAL - (TEMPERATURE_INITIAL - TEMPERATURE_FINAL) * progress

def apply_temperature(policy_probs, temperature):
    """Apply temperature to policy probabilities to control exploration."""
    if temperature == 0:
        # Greedy: return one-hot for argmax
        result = np.zeros_like(policy_probs)
        result[np.argmax(policy_probs)] = 1.0
        return result

    # Apply temperature: raise to power (1/temp), then renormalize
    adjusted = np.power(policy_probs + 1e-10, 1.0 / temperature)
    return adjusted / np.sum(adjusted)

def get_guided_probability(epoch):
    """Calculate guided move probability with exponential decay."""
    if epoch > GUIDED_MOVE_DECAY_EPOCHS:
        return 0.0
    # Exponential decay: starts at GUIDED_MOVE_INITIAL, reaches ~0.01 at decay_epochs
    decay_rate = -np.log(0.01 / GUIDED_MOVE_INITIAL) / GUIDED_MOVE_DECAY_EPOCHS
    return decay_rate #* np.exp(-decay_rate * epoch)

# --- Action Space Mapping ---
def get_action_space_mapping(board_size):
    """
    Generates a mapping from action index to game action (Direction or WallPlacement tuple).
    And vice-versa.
    """
    action_to_idx = {}
    idx_to_action = []
    
    # 1. Pawn Moves (12 actions)
    pawn_moves = [
        Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT,
        Direction.JUMP_UP, Direction.JUMP_DOWN, Direction.JUMP_LEFT, Direction.JUMP_RIGHT,
        Direction.JUMP_UP_LEFT, Direction.JUMP_UP_RIGHT, Direction.JUMP_DOWN_LEFT, Direction.JUMP_DOWN_RIGHT
    ]
    for move in pawn_moves:
        action_to_idx[move] = len(idx_to_action)
        idx_to_action.append(move)

    # 2. Wall Placements: (x, y, WallOrientation)
    # x from 0 to board_size-2, y from 0 to board_size-2
    for y_wall in range(board_size - 1):
        for x_wall in range(board_size - 1):
            # Horizontal wall
            action_h = (x_wall, y_wall, WallOrientation.HORIZONTAL)
            action_to_idx[action_h] = len(idx_to_action)
            idx_to_action.append(action_h)
            # Vertical wall
            action_v = (x_wall, y_wall, WallOrientation.VERTICAL)
            action_to_idx[action_v] = len(idx_to_action)
            idx_to_action.append(action_v)
            
    return action_to_idx, idx_to_action

def state_to_tensor(state):
    """
    Converts a game.Game object's current state into a PyTorch tensor.

    Channels:
    0: Current player's position (one-hot)
    1: Opponent(s) positions (one-hot)
    2: Horizontal walls (1 if wall, 0 otherwise)
    3: Vertical walls (1 if wall, 0 otherwise)
    4: Current player's remaining walls (constant value across board)
    5: Opponent(s) remaining walls (constant value across board)
    6: Current player's goal position (entire goal row/column marked with 1.0)

    Returns a tensor of shape (1, num_channels, BOARD_SIZE, BOARD_SIZE).
    """
    board = state.board
    current_player = state.get_current_player()
    
    # Determine number of channels based on number of players
    # For simplicity, let's assume 2 players for now.
    # If more players, you might need more channels (e.g., one per player for pos and walls)    
    tensor = np.zeros((NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    # Channel 0: Current player's position
    tensor[0, current_player.y, current_player.x] = 1.0

    # Channel 1: Opponent(s) positions
    for player in board.players:
        if player != current_player:
            tensor[1, player.y, player.x] = 1.0

    # Channel 2: Horizontal walls
    # Note: horizontalWalls is (height-1) x width. We need to pad it to height x width.
    # Let's place them on the row *above* where they are defined.
    # Or, more simply, define the channel size to match the wall array size.
    # For now, let's assume the model expects BOARD_SIZE x BOARD_SIZE for all channels.
    # We'll place horizontal walls on the grid cell *below* their actual index.
    # This means horizontalWalls[y][x] affects the space between (y,x) and (y+1,x).
    # So, we can map horizontalWalls[y][x] to tensor[2, y+1, x]
    for y in range(board.height - 1):
        for x in range(board.width):
            if board.horizontalWalls[y][x] == 1:
                # A horizontal wall at (y,x) spans between (y,x) and (y+1,x)
                # We can represent it on the grid cell (y,x) or (y+1,x)
                # Let's represent it on the cell (y,x) for simplicity, or create a separate wall grid.
                # For now, let's just place it on the row y.
                tensor[2, y, x] = 1.0 # This might need adjustment based on how you want to visualize walls

    # Channel 3: Vertical walls
    # Similar logic for vertical walls. verticalWalls is height x (width-1).
    for y in range(board.height):
        for x in range(board.width - 1):
            if board.verticalWalls[y][x] == 1:
                tensor[3, y, x] = 1.0 # This might need adjustment

    # Channel 4: Current player's remaining walls
    tensor[4, :, :] = current_player.walls / board.totalWalls # Normalize if totalWalls is max

    # Channel 5: Opponent's remaining walls (assuming 2 players)
    opponent_walls = 0
    for player in board.players:
        if player != current_player:
            opponent_walls = player.walls
            break
    tensor[5, :, :] = opponent_walls / board.totalWalls # Normalize

    # Channel 6: Current player's goal position (entire row or column marked with 1.0)
    from boardTypes import Symbol
    if current_player.playerID == Symbol.PLAYER_1:
        # Goal: bottom row (y = height-1)
        tensor[6, board.height - 1, :] = 1.0
    elif current_player.playerID == Symbol.PLAYER_2:
        # Goal: top row (y = 0)
        tensor[6, 0, :] = 1.0
    elif current_player.playerID == Symbol.PLAYER_3:
        # Goal: right column (x = width-1)
        tensor[6, :, board.width - 1] = 1.0
    elif current_player.playerID == Symbol.PLAYER_4:
        # Goal: left column (x = 0)
        tensor[6, :, 0] = 1.0

    return torch.from_numpy(tensor).unsqueeze(0) # Add batch dimension

# Global variables for worker processes, initialized once per worker
_worker_model = None
_worker_action_to_idx = None
_worker_idx_to_action = None

def init_worker(model_weights, action_to_idx_map, idx_to_action_list):
    """
    Initializes the model and action mappings for each worker process.
    This function is called once per worker when the pool is created.
    """
    global _worker_model, _worker_action_to_idx, _worker_idx_to_action
    # Workers use CPU to avoid CUDA multiprocessing issues
    _worker_model = QuoridorNet(board_size=BOARD_SIZE, input_channels=NUM_CHANNELS).to('cpu')
    _worker_model.load_state_dict(model_weights)
    _worker_model.eval() # Set to eval mode for self-play
    _worker_action_to_idx = action_to_idx_map
    _worker_idx_to_action = idx_to_action_list

def self_play_game(game_id, turns, guided_prob): # game_id is a dummy argument for pool.map
    """
    Plays one game of Quoridor using the model to generate training data.
    Uses the globally initialized model and action mappings.
    """
    global FIRST_WALL
    # Access the pre-loaded model and action mappings
    model = _worker_model
    action_to_idx = _worker_action_to_idx
    idx_to_action = _worker_idx_to_action

    # Initialize a new game instance for self-play
    game_instance = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, turns)
    game_history = [] # Store (state, policy, value) tuples
    move_number = 0  # Track move number for temperature decay

    player_shortest_path = None
    if game_id % 50 == 0:
        player_shortest_path = random.choice(game_instance.board.players)

    while not game_instance.game_over():
        # Workers use CPU, so keep tensors on CPU
        current_state_tensor = state_to_tensor(game_instance)

        # Get the network's policy prediction
        with torch.no_grad():
            log_policy, _ = model(current_state_tensor)

        policy_probs = torch.exp(log_policy).squeeze().cpu().numpy()

        # Get valid moves from the game
        pawn_moves = game_instance.valid_moves()
        wall_placements = game_instance.all_valid_walls_placement()

        # Convert wall placements from (orientation, x, y) to (x, y, orientation) to match action mapping
        wall_placements_converted = [(x, y, orientation) for orientation, x, y in wall_placements]

        game_valid_actions = pawn_moves + wall_placements_converted

        # Filter policy to only valid actions
        valid_action_indices = [action_to_idx[action] for action in game_valid_actions if action in action_to_idx]

        # Create target policy distribution (only valid moves)
        target_policy_dist = np.zeros(len(idx_to_action), dtype=np.float32)

        if valid_action_indices:
            # Extract probabilities for valid actions and normalize
            valid_probs = policy_probs[valid_action_indices]
            valid_probs_sum = np.sum(valid_probs)

            if valid_probs_sum > 0:
                # Normalize the valid probabilities
                normalized_valid_probs = valid_probs / valid_probs_sum
                for idx, prob in zip(valid_action_indices, normalized_valid_probs):
                    target_policy_dist[idx] = prob
            else:
                # Fallback: uniform distribution over valid moves
                uniform_prob = 1.0 / len(valid_action_indices)
                for idx in valid_action_indices:
                    target_policy_dist[idx] = uniform_prob
        else:
            # No valid moves (shouldn't happen in a well-formed game)
            print("Warning: No valid moves found. Game may be in an invalid state.")
            game_instance.display_board()
            input("Press Enter to continue...")
            break

        # Apply temperature to add exploration noise
        temperature = get_temperature(move_number)
        target_policy_dist_with_temp = apply_temperature(target_policy_dist, temperature)

        # Choose an action to take in the game based on the policy probabilities
        # With some probability, use guided exploration (move toward goal)
        if np.random.random() < guided_prob or (game_id % 50 == 0 and player_shortest_path == game_instance.get_current_player()):
            # Find the move that brings us closer to the goal
            current_player = game_instance.get_current_player()
            current_distance = game_instance.shortest_path_to_win(current_player)

            best_move = None
            best_distance = current_distance

            # Only consider pawn moves for guided exploration (not walls)
            for action in pawn_moves:
                # Try the move and see if it improves distance
                test_game = game_instance.clone()
                if test_game.move_player(action):
                    new_distance = test_game.shortest_path_to_win(test_game.get_current_player())
                    if new_distance < best_distance:
                        best_distance = new_distance
                        best_move = action

            # Use the guided move if found, otherwise sample from policy with temperature
            if best_move is not None and best_move in action_to_idx:
                chosen_action = best_move
            else:
                chosen_action_idx = np.random.choice(len(target_policy_dist_with_temp), p=target_policy_dist_with_temp)
                chosen_action = idx_to_action[chosen_action_idx]
        else:
            # Sample from the temperature-adjusted distribution
            chosen_action_idx = np.random.choice(len(target_policy_dist_with_temp), p=target_policy_dist_with_temp)
            chosen_action = idx_to_action[chosen_action_idx]

        # Store the state, the target policy (without temperature for training), and the player whose turn it was
        # The value will be filled in after the game ends.
        game_history.append({
            'state': current_state_tensor.clone(),
            'policy': target_policy_dist,  # Store policy without temperature for training
            'player_id': game_instance.get_current_player().playerID.value,
            'value': 0  # Placeholder
        })

        # Execute the chosen action
        if isinstance(chosen_action, Direction):
            game_instance.move_player(chosen_action)
        elif isinstance(chosen_action, tuple) and len(chosen_action) == 3:
            x, y, orientation = chosen_action
            game_instance.place_wall(x, y, orientation)
            if not FIRST_WALL:
                FIRST_WALL = True
                print(f"  [Training] AI placed wall: ({x}, {y}, {orientation})")

        # Always advance the turn
        game_instance.next_turn()
        move_number += 1  # Increment move counter for temperature decay

    # After the game is over, update the value for each state in the history
    winner = game_instance.get_winner()
    winner_player_id = winner.playerID.value if winner else None

    player_coef = game_instance.get_winner_ai_coef()

    # Assign +1 for winner, -1 for loser from the perspective of the player whose turn it was at that state.
    for record in game_history:
        if winner_player_id and record['player_id'] == winner_player_id:
            record['value'] = 1.0 * player_coef[record['player_id']]
        else:
            record['value'] = -1.0 * player_coef[record['player_id']]

    return game_history # This will contain (board_state, policy_distribution, game_outcome)

def self_play_game_gpu(game_id, model, action_to_idx, idx_to_action, turns, device, guided_prob):
    """
    Plays one game of Quoridor using the model on GPU to generate training data.
    This runs sequentially on GPU (no multiprocessing).
    """
    global FIRST_WALL
    # Initialize a new game instance for self-play
    game_instance = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, turns)
    game_history = [] # Store (state, policy, value) tuples
    move_number = 0  # Track move number for temperature decay

    player_shortest_path = None
    if game_id % 50 == 0:
        player_shortest_path = random.choice(game_instance.board.players)

    while not game_instance.game_over():
        # Use GPU for inference
        current_state_tensor = state_to_tensor(game_instance).to(device)

        # Get the network's policy prediction
        with torch.no_grad():
            log_policy, _ = model(current_state_tensor)

        policy_probs = torch.exp(log_policy).squeeze().cpu().numpy()

        # Get valid moves from the game
        pawn_moves = game_instance.valid_moves()
        wall_placements = game_instance.all_valid_walls_placement()

        # Convert wall placements from (orientation, x, y) to (x, y, orientation) to match action mapping
        wall_placements_converted = [(x, y, orientation) for orientation, x, y in wall_placements]

        game_valid_actions = pawn_moves + wall_placements_converted

        # Filter policy to only valid actions
        valid_action_indices = [action_to_idx[action] for action in game_valid_actions if action in action_to_idx]

        # Create target policy distribution (only valid moves)
        target_policy_dist = np.zeros(len(idx_to_action), dtype=np.float32)

        if valid_action_indices:
            # Extract probabilities for valid actions and normalize
            valid_probs = policy_probs[valid_action_indices]
            valid_probs_sum = np.sum(valid_probs)

            if valid_probs_sum > 0:
                # Normalize the valid probabilities
                normalized_valid_probs = valid_probs / valid_probs_sum
                for idx, prob in zip(valid_action_indices, normalized_valid_probs):
                    target_policy_dist[idx] = prob
            else:
                # Fallback: uniform distribution over valid moves
                uniform_prob = 1.0 / len(valid_action_indices)
                for idx in valid_action_indices:
                    target_policy_dist[idx] = uniform_prob
        else:
            # No valid moves (shouldn't happen in a well-formed game)
            print("Warning: No valid moves found. Game may be in an invalid state.")
            game_instance.display_board()
            for player in game_instance.board.players:
                print(player)
            input("Press Enter to continue...")
            break

        # Apply temperature to add exploration noise
        temperature = get_temperature(move_number)
        target_policy_dist_with_temp = apply_temperature(target_policy_dist, temperature)

        # Choose an action to take in the game based on the policy probabilities
        # With some probability, use guided exploration (move toward goal)
        if np.random.random() < guided_prob or (game_id % 50 == 0 and player_shortest_path == game_instance.get_current_player()):
            # Find the move that brings us closer to the goal
            current_player = game_instance.get_current_player()
            current_distance = game_instance.shortest_path_to_win(current_player)

            best_move = None
            best_distance = current_distance

            # Only consider pawn moves for guided exploration (not walls)
            for action in pawn_moves:
                # Try the move and see if it improves distance
                test_game = game_instance.clone()
                if test_game.move_player(action):
                    new_distance = test_game.shortest_path_to_win(test_game.get_current_player())
                    if new_distance < best_distance:
                        best_distance = new_distance
                        best_move = action

            # Use the guided move if found, otherwise sample from policy with temperature
            if best_move is not None and best_move in action_to_idx:
                chosen_action = best_move
            else:
                chosen_action_idx = np.random.choice(len(target_policy_dist_with_temp), p=target_policy_dist_with_temp)
                chosen_action = idx_to_action[chosen_action_idx]
        else:
            # Sample from the temperature-adjusted distribution
            chosen_action_idx = np.random.choice(len(target_policy_dist_with_temp), p=target_policy_dist_with_temp)
            chosen_action = idx_to_action[chosen_action_idx]

        # Store the state, the target policy (without temperature for training), and the player whose turn it was
        # The value will be filled in after the game ends.
        game_history.append({
            'state': current_state_tensor.cpu().clone(),
            'policy': target_policy_dist,  # Store policy without temperature for training
            'player_id': game_instance.get_current_player().playerID.value,
            'value': 0  # Placeholder
        })

        # Execute the chosen action
        if isinstance(chosen_action, Direction):
            game_instance.move_player(chosen_action)
        elif isinstance(chosen_action, tuple) and len(chosen_action) == 3:
            x, y, orientation = chosen_action
            game_instance.place_wall(x, y, orientation)
            if not FIRST_WALL:
                FIRST_WALL = True
                print(f"  [Training] AI placed wall: ({x}, {y}, {orientation})")

        # Always advance the turn
        game_instance.next_turn()
        move_number += 1  # Increment move counter for temperature decay

    # After the game is over, update the value for each state in the history
    winner = game_instance.get_winner()
    winner_player_id = winner.playerID.value if winner else None

    player_coef = game_instance.get_winner_ai_coef()

    # Assign +1 for winner, -1 for loser from the perspective of the player whose turn it was at that state.
    for record in game_history:
        if winner_player_id and record['player_id'] == winner_player_id:
            record['value'] = 1.0 * player_coef[record['player_id']]
        else:
            record['value'] = -1.0 * player_coef[record['player_id']]

    return game_history

def train():
    # Necessary for CUDA + multiprocessing on some platforms
    try:
        set_start_method('spawn')
    except RuntimeError:
        pass
    print(f"Training on {DEVICE}")
    # Initialize the main model (on the main process)
    model = QuoridorNet(board_size=BOARD_SIZE, input_channels=NUM_CHANNELS).to(DEVICE)

    # Attempt to load an existing model, but handle potential architecture mismatches
    if os.path.exists(MODEL_SAVE_PATH):
        try:
            model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
            print(f"Loaded existing model from {MODEL_SAVE_PATH}")
        except RuntimeError as e:
            print(f"Warning: Could not load model from {MODEL_SAVE_PATH} due to architecture mismatch: {e}")
            print("Starting training from scratch. Please ensure your model architecture matches the saved checkpoint.")

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    action_to_idx, idx_to_action = get_action_space_mapping(BOARD_SIZE) # Get action mapping
    
    # --- Full Training Loop ---
    replay_buffer = deque(maxlen=500000) # Store past game experiences

    # Set up real-time plotting
    plt.ion()  # Turn on interactive mode
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8))
    fig.suptitle('Training Metrics')
    plt.show(block=False)  # Show the window immediately without blocking

    # Lists to store loss history
    epochs_list = []
    total_losses = []
    policy_losses = []
    value_losses = []

    if USE_GPU_SEQUENTIAL:
        print(f"Using GPU sequential mode (no multiprocessing)")
    else:
        print(f"Starting training with {NUM_WORKERS} worker(s) for self-play.")

    global epoch

    for epoch in range(NUM_EPOCHS):    
        turns = 10 + epoch if epoch < 10 else 70 + epoch
        guided_prob = get_guided_probability(epoch)
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Turns: {turns}, Guided probability: {guided_prob:.3f}")

        # 1. Self-Play: Generate training data
        model.eval() # Set model to evaluation mode for self-play

        if USE_GPU_SEQUENTIAL:
            # GPU sequential mode: run games one by one on GPU (often faster than CPU multiprocessing)
            results = []
            for game_id in range(GAMES_PER_EPOCH):
                game_data = self_play_game_gpu(game_id, model, action_to_idx, idx_to_action, turns, DEVICE, guided_prob)
                results.append(game_data)
                if (game_id + 1) % 50 == 0:
                    print(f"  Generated {game_id + 1}/{GAMES_PER_EPOCH} games")
        else:
            # CPU multiprocessing mode
            # We pass the model's state_dict instead of the model itself for multiprocessing
            # Detach and clone to avoid multiprocessing issues with shared tensors
            model_weights_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            with Pool(processes=NUM_WORKERS, initializer=init_worker, initargs=(model_weights_cpu, action_to_idx, idx_to_action)) as pool:
                # Generate games in parallel
                self_play_with_params = partial(self_play_game, turns=turns, guided_prob=guided_prob)
                results = pool.map(self_play_with_params, range(GAMES_PER_EPOCH))

        for game_data in results:
            if game_data:
                replay_buffer.extend(game_data)
        
        # 2. Train Network
        if len(replay_buffer) < BATCH_SIZE:
            print("Not enough data in replay buffer to train.")
            continue

        # Sample a batch from the replay buffer
        num_samples = min(len(replay_buffer), BATCH_SIZE)
        if num_samples < BATCH_SIZE:
            print(f"Warning: Replay buffer has only {num_samples} samples, using that for batch size.")
        batch = random.sample(list(replay_buffer), num_samples)
        
        # Separate states, policies, and values
        # This part needs to be adjusted based on the actual content of `game_data`
        # For now, assuming game_data contains (board_state, policy_dist, outcome)
        states = torch.stack([d['state'] for d in batch]).squeeze(1).to(DEVICE) # Remove extra batch dim from state_to_tensor

        # Convert list of numpy arrays to single numpy array first (much faster)
        target_policies_np = np.array([d['policy'] for d in batch], dtype=np.float32)
        target_policies = torch.from_numpy(target_policies_np).to(DEVICE)

        target_values_np = np.array([d['value'] for d in batch], dtype=np.float32)
        target_values = torch.from_numpy(target_values_np).unsqueeze(1).to(DEVICE)

        model.train() # Set model to training mode
        optimizer.zero_grad()
        predicted_log_policies, predicted_values = model(states)

        # Policy loss: Cross-entropy between target policy and predicted log policy
        policy_loss = -torch.sum(target_policies * predicted_log_policies, dim=1).mean()
        # Value loss: Mean Squared Error between target value and predicted value
        value_loss = F.mse_loss(predicted_values, target_values)
        
        total_loss = policy_loss + value_loss
        total_loss.backward()
        optimizer.step()

        # Store loss values
        total_loss_value = total_loss.item()
        policy_loss_value = policy_loss.item()
        value_loss_value = value_loss.item()

        print(f"  Loss: {total_loss_value:.4f} (Policy: {policy_loss_value:.4f}, Value: {value_loss_value:.4f})")

        # Update loss history
        epochs_list.append(epoch + 1)
        total_losses.append(total_loss_value)
        policy_losses.append(policy_loss_value)
        value_losses.append(value_loss_value)

        # Update plots
        ax1.clear()
        ax1.plot(epochs_list, total_losses, 'b-', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Total Loss')
        ax1.set_title('Total Loss')
        ax1.grid(True)

        ax2.clear()
        ax2.plot(epochs_list, policy_losses, 'r-', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Policy Loss')
        ax2.set_title('Policy Loss (Cross-Entropy)')
        ax2.grid(True)

        ax3.clear()
        ax3.plot(epochs_list, value_losses, 'g-', linewidth=2)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Value Loss')
        ax3.set_title('Value Loss (MSE)')
        ax3.grid(True)

        plt.tight_layout()
        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.01)  # Small pause to update the plot

        print(f"Epoch {epoch+1} training complete. Replay buffer size: {len(replay_buffer)}")
        # Save the model after each epoch
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"Model saved to {MODEL_SAVE_PATH}")

        if (epoch) % 10 == 0:  # Benchmark every 10 epochs
            print(f"\n{'='*70}")
            print(f"BENCHMARKING at Epoch {epoch + 1}")
            print(f"{'='*70}")
            
            ai_agent = AIModelAgent(
                model=model,
                action_to_idx=action_to_idx,
                idx_to_action=idx_to_action,
                device=DEVICE,
                temperature=0.1  # Greedy play for evaluation
            )
            
            results = benchmark_against_baselines(
                your_agent=ai_agent,
                num_games=20,
                board_size=BOARD_SIZE,
                verbose=False
            )

            with open('benchmark_results.txt', 'a') as f:
                f.write(f"\nEpoch {epoch + 1}:\n")
                for baseline_name, stats in results.items():
                    f.write(f"  {baseline_name}: {stats['win_rate']*100:.1f}% "
                        f"({stats['wins']}/{stats['wins']+stats['losses']+stats['draws']})\n")
            
            model.train()  # Resume training mode

    # Keep the plot window open at the end
    plt.ioff()
    plt.show()

if __name__ == "__main__":
    train()