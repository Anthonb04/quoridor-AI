import torch
import numpy as np
import random
from quoridor.game import Game
from quoridor.boardTypes import WallOrientation
from train import state_to_tensor, ACTION_TO_IDX, BOARD_SIZE, ACTION_SIZE

def generate_navigation_data(num_games=1000, out_filepath="synthetic_nav_data.pt"):
    """
    Generates synthetic training data by placing random valid walls on the board,
    and then having both players perfectly navigate to the goal using the shortest path.
    """
    print(f"Generating {num_games} synthetic games for perfect navigation...")
    data = []
    
    for i in range(num_games):
        game = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, max_turns=200)
        
        # 1. Randomly place between 0 and 20 walls to create a maze
        num_walls = random.randint(0, 20)
        walls_placed = 0
        while walls_placed < num_walls:
            # Get all mathematically valid wall placements
            valid_walls = game.all_valid_walls_placement()
            
            if not valid_walls:
                break # Board is so convoluted that no more walls can be legally placed!
                
            # Pick a completely random valid wall
            chosen_wall = random.choice(valid_walls)
            orientation, x, y = chosen_wall
            
            # Safely place the wall using explicitly parsed arguments
            game.place_wall(x, y, orientation)
            game.next_turn()
            walls_placed += 1
            
        # Optional: Randomize remaining walls to teach it navigation regardless of wall count
        for p in game.board.players:
            p.walls = random.randint(0, 10 - (walls_placed // 2))

        #game.display_board()
        #break

        # 2. Play the rest of the game perfectly using shortest path
        game_history = []
        while not game.game_over():
            state_tensor = state_to_tensor(game)
            active_player = game.get_current_player()
            active_id = active_player.playerID
            
            # Find perfect move in neutral perspective for the Policy Target
            neutral_state = game.change_perspective()
            neutral_action = neutral_state.shortest_path_to_win_next_move(neutral_state.get_current_player())
            
            if neutral_action is None:
                break # Failsafe
                
            # Create a 1-hot target policy where the perfect move is 100% (1.0)
            action_idx = ACTION_TO_IDX[neutral_action]
            policy_probs = np.zeros(ACTION_SIZE, dtype=np.float32)
            policy_probs[action_idx] = 1.0
            
            game_history.append((state_tensor, policy_probs, active_id))
            
            # Execute move in real game
            real_action = game.shortest_path_to_win_next_move(active_player)
            game.player_action(real_action)
            game.next_turn()
            
        # 3. Assign discounted value rewards
        winner = game.get_winner()
        total_moves = len(game_history)
        
        for turn_index, (st, pol, a_id) in enumerate(game_history):
            if winner is None:
                val = 0.0
            else:
                discount = 0.99 ** (total_moves - turn_index - 1)
                if winner.playerID == a_id:
                    val = 1.0 * discount
                else:
                    val = -1.0 * discount
                    
            data.append((st, pol, val))
            
        if (i + 1) % 100 == 0:
            print(f"Generated {i + 1}/{num_games} games...")

    torch.save(data, out_filepath)
    print(f"Saved {len(data)} perfect navigation samples to {out_filepath}")
    return data

def merge_data(original_file="training_data.pt", synthetic_file="synthetic_nav_data.pt", out_file="merged_training_data.pt"):
    try:
        data1 = torch.load(original_file, weights_only=False)
        print(f"Loaded {len(data1)} original samples.")
    except Exception:
        data1 = []
        
    try:
        data2 = torch.load(synthetic_file, weights_only=False)
        print(f"Loaded {len(data2)} synthetic samples.")
    except Exception:
        data2 = []
        
    merged = data1 + data2
    random.shuffle(merged) # Shuffle to mix the synthetic and MCTS data perfectly
    torch.save(merged, out_file)
    print(f"Saved {len(merged)} merged samples to {out_file}. Rename this to training_data.pt to train on it!")

if __name__ == "__main__":
    #generate_navigation_data(num_games=40000)
    merge_data()
