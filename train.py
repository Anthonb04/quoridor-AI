import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.multiprocessing import Pool, set_start_method
from collections import deque
import random
import numpy as np
import os
import math
import copy

from game import Game # Assuming your game logic is here
from boardTypes import Direction, WallOrientation, Symbol # Needed for actions
from player import Player # Needed for player state
from model import QuoridorNet

# --- Hyperparameters ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BOARD_SIZE = 9
NUM_CHANNELS = 6 # Number of channels in the state tensor
NUM_EPOCHS = 100
GAMES_PER_EPOCH = 512 # Double to generate more data for the larger batch
BATCH_SIZE = 8192 # Double to increase GPU utilization
LEARNING_RATE = 0.001
MODEL_SAVE_PATH = "quoridor_model.pth"
MCTS_SIMULATIONS = 2 # Number of simulations per move
C_PUCT = 1.5 # Exploration constant for MCTS
NUM_WORKERS = os.cpu_count() or 1 # Use all available CPU cores for self-play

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
    
    # Add a channel for whose turn it is (optional, but common in AlphaZero)
    # tensor[6, :, :] = 1.0 # If current player is player 1
    # tensor[7, :, :] = 1.0 # If current player is player 2

    return torch.from_numpy(tensor).unsqueeze(0) # Add batch dimension

class Node:
    """
    A node in the Monte Carlo Tree Search.
    """
    def __init__(self, parent=None, prior_p=1.0):
        self.parent = parent
        self.children = {}  # A map from action to Node

        self.visit_count = 0
        self.total_action_value = 0.0  # Q-value in literature
        self.prior_p = prior_p

    def expand(self, policy_probs, idx_to_action_list):
        """Expand the node by creating new children."""
        for i, prob in enumerate(policy_probs):
            if prob > 0:
                action = idx_to_action_list[i]
                self.children[action] = Node(parent=self, prior_p=prob)

    def select_child(self):
        """
        Select the child with the highest Upper Confidence Bound for Trees (UCT) score.
        """
        best_score = -float('inf')
        best_action = None
        best_child = None

        for action, child in self.children.items():
            score = child.get_uct_score()
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child
        return best_action, best_child

    def get_uct_score(self):
        """Calculate the UCT score for this node."""
        # Q-value (exploitation term)
        q_value = self.total_action_value / self.visit_count if self.visit_count > 0 else 0

        # U-value (exploration term)
        # C_PUCT is a constant determining the level of exploration
        u_value = C_PUCT * self.prior_p * math.sqrt(self.parent.visit_count) / (1 + self.visit_count)

        return q_value + u_value

    def backpropagate(self, value):
        """Update the node's value and visit count, and propagate up to the root."""
        self.visit_count += 1
        self.total_action_value += value
        if self.parent:
            # The value is from the perspective of the current player.
            # The parent's value should be from the perspective of the parent's player, so we negate it.
            self.parent.backpropagate(-value)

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
    _worker_model = QuoridorNet(board_size=BOARD_SIZE, input_channels=NUM_CHANNELS).to(DEVICE)
    _worker_model.load_state_dict(model_weights)
    _worker_model.eval() # Set to eval mode for self-play
    _worker_action_to_idx = action_to_idx_map
    _worker_idx_to_action = idx_to_action_list

def mcts_search(game_state):
    """
    Performs MCTS for the current game state.
    Returns a policy distribution based on visit counts.
    """
    root = Node()
    model = _worker_model # Access the global model
    idx_to_action = _worker_idx_to_action # Access global mapping

    for _ in range(MCTS_SIMULATIONS):
        node = root
        sim_game = game_state.clone() # Use the fast, custom clone method
        
        # 1. Selection: Traverse the tree until a leaf node is found
        while node.children:
            action, node = node.select_child()
            if action:
                # We must apply the action to our simulation game to keep the state consistent
                if isinstance(action, Direction):
                    sim_game.move_player(action)
                elif isinstance(action, tuple):
                    sim_game.place_wall(*action)
                sim_game.next_turn()

        # 2. Expansion & Evaluation: If the game is not over, expand the leaf node
        if not sim_game.game_over():
            state_tensor = state_to_tensor(sim_game).to(DEVICE)
            with torch.no_grad():
                log_policy, value = model(state_tensor)
            
            policy_probs = torch.exp(log_policy).squeeze().cpu().numpy()
            value = value.item()

            # Expand the node with the network's policy
            node.expand(policy_probs, idx_to_action) # Pass idx_to_action
        else:
            # Game is over, the value is the actual outcome
            # Value is from the perspective of the player whose turn it is at the leaf node
            value = -1.0 # The current player at this ended state has lost

        # 3. Backpropagation: Update node statistics up the tree
        node.backpropagate(value)

    return root

def self_play_game(game_id): # game_id is a dummy argument for pool.map
    """
    Plays one game of Quoridor using the model and MCTS to generate training data.
    Uses the globally initialized model and action mappings.
    """
    # Access the pre-loaded model and action mappings
    model = _worker_model
    action_to_idx = _worker_action_to_idx
    idx_to_action = _worker_idx_to_action

    # Initialize a new game instance for self-play
    game_instance = Game(BOARD_SIZE, BOARD_SIZE, 20, 2) 
    game_history = [] # Store (state, policy, value) tuples

    while not game_instance.game_over(): # Use game_instance.game_over()
        current_state_tensor = state_to_tensor(game_instance).to(DEVICE)

        # --- MCTS Integration ---
        # Run MCTS to get a robust policy
        mcts_root = mcts_search(game_instance)

        # Create the target policy distribution from MCTS visit counts
        target_policy_dist = np.zeros(len(idx_to_action), dtype=np.float32)
        for action, child_node in mcts_root.children.items():
            if action in action_to_idx:
                target_policy_dist[action_to_idx[action]] = child_node.visit_count
        
        # Normalize the visit counts to get a probability distribution
        if np.sum(target_policy_dist) > 0:
            target_policy_dist /= np.sum(target_policy_dist)
        else:
            # Fallback in case of no visits (should be rare)
            print("Warning: MCTS search resulted in no visits. Using uniform distribution over valid moves.")
            game_valid_actions = game_instance.valid_moves()
            valid_action_indices = [action_to_idx[action] for action in game_valid_actions if action in action_to_idx]
            if valid_action_indices:
                uniform_prob = 1.0 / len(valid_action_indices)
                for i in valid_action_indices:
                    target_policy_dist[i] = uniform_prob

        # Choose an action to take in the game based on the policy probabilities
        # For self-play, it's common to sample from the distribution to encourage exploration
        chosen_action_idx = np.random.choice(len(target_policy_dist), p=target_policy_dist)
        chosen_action = idx_to_action[chosen_action_idx]

        # Store the state, the target policy, and the player whose turn it was
        # The value will be filled in after the game ends.
        game_history.append({
            'state': current_state_tensor.cpu().clone(),
            'policy': target_policy_dist,
            'player_id': game_instance.get_current_player().playerID.value,
            'value': 0  # Placeholder
        })

        # Execute the chosen action
        action_was_valid = False
        if isinstance(chosen_action, Direction):
            if game_instance.move_player(chosen_action):
                action_was_valid = True
        elif isinstance(chosen_action, tuple) and len(chosen_action) == 3:
            x, y, orientation = chosen_action
            if game_instance.place_wall(x, y, orientation):
                action_was_valid = True
        
        # Always advance the turn. If the model chose an invalid move, it loses its turn, which is a strong penalty.
        game_instance.next_turn()

    # After the game is over, update the value for each state in the history
    winner = game_instance.get_winner()
    winner_player_id = winner.playerID.value if winner else None

    # Assign +1 for winner, -1 for loser from the perspective of the player whose turn it was at that state.
    for record in game_history:
        if winner_player_id and record['player_id'] == winner_player_id:
            record['value'] = 1.0
        else:
            record['value'] = -1.0

    return game_history # This will contain (board_state, policy_distribution, game_outcome)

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

    print(f"Starting training with {NUM_WORKERS} worker(s) for self-play.")

    for epoch in range(NUM_EPOCHS):
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
        
        # 1. Self-Play: Generate training data
        model.eval() # Set model to evaluation mode for self-play
        # We pass the model's state_dict instead of the model itself for multiprocessing
        model_weights_cpu = {k: v.cpu() for k, v in model.state_dict().items()}
        
        with Pool(processes=NUM_WORKERS, initializer=init_worker, initargs=(model_weights_cpu, action_to_idx, idx_to_action)) as pool:
            # Generate games in parallel
            results = pool.map(self_play_game, range(GAMES_PER_EPOCH))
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
        target_policies = torch.tensor([d['policy'] for d in batch], dtype=torch.float32).to(DEVICE)
        target_values = torch.tensor([d['value'] for d in batch], dtype=torch.float32).unsqueeze(1).to(DEVICE)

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
        
        print(f"  Loss: {total_loss.item():.4f} (Policy: {policy_loss.item():.4f}, Value: {value_loss.item():.4f})")
        
        print(f"Epoch {epoch+1} training complete. Replay buffer size: {len(replay_buffer)}")
        # Save the model after each epoch
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train()