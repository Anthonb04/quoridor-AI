import torch
import numpy as np
import random
from quoridor.game import Game
from quoridor.boardTypes import WallOrientation
from train import state_to_tensor, ACTION_TO_IDX, BOARD_SIZE, ACTION_SIZE

def get_try_to_be_smart_policy_and_action(neutral_state, chosen_wall_weight=3.0):
    """
    Computes TryToBeSmart action and distributed target policy:
    - Moves: uniform probability across all shortest-path moves.
    - Walls: distributed across all path-lengthening walls with a boost on the chosen wall.
    """
    cloned_game = neutral_state.clone()
    player = cloned_game.get_current_player()
    opponent_idx = (cloned_game.currentPlayerIndex + 1) % 2
    opponent = cloned_game.board.players[opponent_idx]

    player_dist = cloned_game.shortest_path_to_win(player)
    opponent_dist = cloned_game.shortest_path_to_win(opponent)

    policy_probs = np.zeros(ACTION_SIZE, dtype=np.float32)

    # 1. Condition: Random blocking move when leading by > 2 steps (from TryToBeSmartWithRandomBlocking)
    if opponent_dist - player_dist > 2 and player.walls > 0 and random.random() < 0.2:
        blocking_moves = cloned_game.all_valid_stop_opponent_longer_dist()
        if len(blocking_moves) > 0:
            chosen = list(random.choice(blocking_moves))[1]
            chosen_target = (chosen[1], chosen[2], chosen[0])
            
            unique_good_walls = list(set((m[1][1], m[1][2], m[1][0]) for m in blocking_moves))
            total_weight = chosen_wall_weight + max(0, len(unique_good_walls) - 1)
            
            for w in unique_good_walls:
                if w in ACTION_TO_IDX:
                    idx = ACTION_TO_IDX[w]
                    policy_probs[idx] = chosen_wall_weight / total_weight if w == chosen_target else 1.0 / total_weight
                    
            return policy_probs, ('wall', chosen_target[0], chosen_target[1], chosen_target[2])

    # 2. Condition A: Place optimal blocking wall
    if (player_dist - opponent_dist > 2 or player.walls > 3 and opponent_dist < 3) and player.walls > 0:
        optimal_walls = cloned_game.all_valid_optimal_wall_placements()
        array_of_moves = cloned_game.add_new_dist_to_wall_placement(optimal_walls)
        if len(array_of_moves) > 0:
            max_dist = max(m[0] for m in array_of_moves)
            best_moves = [m[1] for m in array_of_moves if m[0] == max_dist]
            
            if len(best_moves) > 0:
                chosen = random.choice(best_moves)  # (orientation, x, y)
                chosen_target = (chosen[1], chosen[2], chosen[0])  # (x, y, orientation)
                
                # All unique walls that lengthen opponent's path
                unique_good_walls = list(set((w[1], w[2], w[0]) for w in optimal_walls))
                total_weight = chosen_wall_weight + max(0, len(unique_good_walls) - 1)
                
                for w in unique_good_walls:
                    if w in ACTION_TO_IDX:
                        idx = ACTION_TO_IDX[w]
                        policy_probs[idx] = chosen_wall_weight / total_weight if w == chosen_target else 1.0 / total_weight
                        
                return policy_probs, ('wall', chosen_target[0], chosen_target[1], chosen_target[2])

    # 2. Condition B: Stop opponent longer distance wall
    if player_dist - opponent_dist > 2 and player.walls > 0:
        array_of_moves = cloned_game.all_valid_stop_opponent_longer_dist()
        if len(array_of_moves) > 0:
            chosen = list(min(array_of_moves, key=lambda x: x[0])[1])
            chosen_target = (chosen[1], chosen[2], chosen[0])
            
            unique_good_walls = list(set((m[1][1], m[1][2], m[1][0]) for m in array_of_moves))
            total_weight = chosen_wall_weight + max(0, len(unique_good_walls) - 1)
            
            for w in unique_good_walls:
                if w in ACTION_TO_IDX:
                    idx = ACTION_TO_IDX[w]
                    policy_probs[idx] = chosen_wall_weight / total_weight if w == chosen_target else 1.0 / total_weight
                    
            return policy_probs, ('wall', chosen_target[0], chosen_target[1], chosen_target[2])

    # 3. Pawn Move: Distribute equally over all shortest path moves
    optimal_moves = cloned_game.shortest_path_to_win_next_move_array(player)
    if not optimal_moves:
        optimal_moves = cloned_game.valid_moves()

    if not optimal_moves:
        return None, None

    chosen_move = random.choice(optimal_moves)
    prob_per_move = 1.0 / len(optimal_moves)
    for m in optimal_moves:
        if m in ACTION_TO_IDX:
            policy_probs[ACTION_TO_IDX[m]] = prob_per_move

    return policy_probs, ('move', chosen_move)


def generate_smart_data(num_games=1000, out_filepath="synthetic_smart_data.pt", chosen_wall_weight=3.0):
    """
    Generates synthetic training data using the TryToBeSmart heuristic model:
    - Distributed target policy for pawn moves (all shortest paths)
    - Distributed target policy for wall placements (all path-lengthening walls with a boost on chosen)
    - Full self-play game simulation to game end with discounted value targets
    """
    print(f"Generating {num_games} synthetic games with TryToBeSmart model...")
    data = []
    
    for i in range(num_games):
        game = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, max_turns=200)
        
        # 1. Randomly place between 0 and 4 walls to create initial board diversity
        num_walls = random.randint(0, 4)
        walls_placed = 0
        while walls_placed < num_walls:
            valid_walls = game.all_valid_walls_placement()
            if not valid_walls:
                break
            chosen_wall = random.choice(valid_walls)
            orientation, x, y = chosen_wall
            game.place_wall(x, y, orientation)
            game.next_turn()
            walls_placed += 1
            
        # Randomize remaining walls to expose model to varied wall-count scenarios
        for p in game.board.players:
            p.walls = random.randint(0, 10 - (walls_placed // 2))

        # 2. Play game using TryToBeSmartAgent
        game_history = []
        while not game.game_over():
            state_tensor = state_to_tensor(game)
            active_player = game.get_current_player()
            active_id = active_player.playerID
            
            # Select action and compute distributed policy from neutral perspective
            neutral_state = game.change_perspective()
            policy_probs, raw_action = get_try_to_be_smart_policy_and_action(neutral_state, chosen_wall_weight=chosen_wall_weight)
            
            if raw_action is None:
                break
                
            game_history.append((state_tensor, policy_probs, active_id))
            
            # Convert action to active player's perspective and execute on the board
            if raw_action[0] == 'move':
                action_idx = ACTION_TO_IDX[raw_action[1]]
            else:
                action_idx = ACTION_TO_IDX[(raw_action[1], raw_action[2], raw_action[3])]
                
            player_action = game.int_to_player_action(action_idx)
            real_action = game.change_perspectiv_for_action(player_action)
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
            
        if (i + 1) % 50 == 0 or (i + 1) == num_games:
            print(f"Generated {i + 1}/{num_games} games ({len(data)} total samples)...")

    torch.save(data, out_filepath)
    print(f"Saved {len(data)} TryToBeSmart samples to {out_filepath}")
    return data


# Backward compatibility alias
generate_navigation_data = generate_smart_data


def merge_data(original_file="training_data.pt", synthetic_file="synthetic_smart_data.pt", out_file="merged_training_data.pt"):
    try:
        data1 = torch.load(original_file, weights_only=False)
        print(f"Loaded {len(data1)} original samples from {original_file}.")
    except Exception:
        data1 = []
        print(f"Could not load {original_file}, starting empty.")
        
    try:
        data2 = torch.load(synthetic_file, weights_only=False)
        print(f"Loaded {len(data2)} synthetic samples from {synthetic_file}.")
    except Exception:
        data2 = []
        print(f"Could not load {synthetic_file}, starting empty.")
        
    merged = data1 + data2
    random.shuffle(merged)
    torch.save(merged, out_file)
    print(f"Saved {len(merged)} merged samples to {out_file}.")


if __name__ == "__main__":
    generate_smart_data(num_games=10000)
    merge_data()
