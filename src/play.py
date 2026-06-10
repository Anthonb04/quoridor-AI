import torch
import random
import numpy as np
from time import sleep

from quoridor.game import Game
from model import QuoridorNet
from train import state_to_tensor, get_action_space_mapping, BOARD_SIZE, NUM_CHANNELS
from quoridor.boardTypes import Direction, WallOrientation

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_SAVE_PATH = "quoridor_model.pth"

def get_ai_move(model, game_instance):
    """
    Gets the best move from the AI model.
    """
    # Get the action mapping to convert model output to game actions
    action_to_idx, idx_to_action = get_action_space_mapping(BOARD_SIZE)
    # 1. Get the current state and convert to tensor
    state_tensor = state_to_tensor(game_instance).to(DEVICE)

    # 2. Get model's policy
    model.eval() # Set model to evaluation mode
    with torch.no_grad():
        log_policy, _ = model(state_tensor)
    
    policy = torch.exp(log_policy).squeeze().cpu().numpy()

    # 3. Get valid moves from the game
    pawn_moves = game_instance.valid_moves()
    wall_placements = game_instance.all_valid_walls_placement()

    # Convert wall placements from (orientation, x, y) to (x, y, orientation) to match action mapping
    wall_placements_converted = [(x, y, orientation) for orientation, x, y in wall_placements]

    game_valid_actions = pawn_moves + wall_placements_converted
    
    # Filter policy to only valid actions
    valid_action_indices = []
    for action in game_valid_actions:
        if action in action_to_idx:
            valid_action_indices.append(action_to_idx[action])

    if not valid_action_indices:
        print("AI found no valid moves. This should not happen if game logic is correct.")
        return None

    # Create a temporary policy distribution over only valid actions
    valid_policy_probs = np.zeros_like(policy)
    valid_policy_probs[valid_action_indices] = policy[valid_action_indices]
    
    # Normalize the probabilities for valid actions
    sum_probs = np.sum(valid_policy_probs)
    if sum_probs == 0: # Fallback if all valid actions had 0 probability (e.g., due to ReLU in policy head)
        print("Warning: All valid actions had zero probability. Choosing shortest path to win instead.")
        move = game_instance.shortest_path_to_win_next_move(game_instance.get_current_player())
        # If invalid random
        if move not in game_valid_actions:
            print(f"Error: AI chose an invalid move {move}. Falling back to random valid move.")
            move = random.choice(game_valid_actions)
        return move
        
    else:
        valid_policy_probs /= sum_probs
        # 5. Find the best valid move from the policy (highest probability)
        chosen_action_idx = np.argmax(valid_policy_probs)

    best_move = idx_to_action[chosen_action_idx]
    
    # Ensure the chosen move is actually valid (should be, due to filtering)
    if best_move not in game_valid_actions:
        print(f"Error: AI chose an invalid move {best_move}. Falling back to random valid move.")
        best_move = random.choice(game_valid_actions)

    return best_move

def play_game():
    # Load the trained model
    model = QuoridorNet(board_size=BOARD_SIZE, input_channels=NUM_CHANNELS).to(DEVICE)
    try:
        model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
        print(f"Successfully loaded model from {MODEL_SAVE_PATH}")
    except (FileNotFoundError, RuntimeError) as e:
        if isinstance(e, FileNotFoundError):
            print(f"Error: Model file not found at {MODEL_SAVE_PATH}. Please train the model first.")
        else: # RuntimeError, likely a size mismatch
            print(f"Error: Could not load model from {MODEL_SAVE_PATH} due to architecture mismatch: {e}")
            print("Please ensure your model architecture matches the saved checkpoint, or delete the old model file and retrain.")
        return

    game = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, 50)
    human_player_id = 0 # If 0 no human player if 1 the human is the first player 2 second and so on

    while not game.game_over():
        game.display_board()
        current_player = game.get_current_player()
        print(f"Current player: {current_player.playerID.value}, Walls remaining: {current_player.walls}, Turn: {game.turn_count}")

        if human_player_id == 0:
            sleep(0.5)


        if current_player.playerID.value == str(human_player_id):
            # Human's turn
            # This part is simplified from your game.py main loop
            move_input = input("Enter your move (e.g., 'up', 'u'): ").strip().lower()
            direction_map = {
                'up': Direction.UP, 'u': Direction.UP,
                'down': Direction.DOWN, 'd': Direction.DOWN,
                'left': Direction.LEFT, 'l': Direction.LEFT,
                'right': Direction.RIGHT, 'r': Direction.RIGHT,
                'jump_up': Direction.JUMP_UP, 'ju': Direction.JUMP_UP,
                'jump_down': Direction.JUMP_DOWN, 'jd': Direction.JUMP_DOWN,
                'jump_left': Direction.JUMP_LEFT, 'jl': Direction.JUMP_LEFT,
                'jump_right': Direction.JUMP_RIGHT, 'jr': Direction.JUMP_RIGHT
            }
            
            # Basic pawn move
            if move_input in direction_map:
                if not game.move_player(direction_map[move_input]):
                    print("Invalid move. Try again.")
                    continue
            # Wall placement (simplified input for now)
            elif move_input.startswith('w'): # e.g., 'wh 1a' for horizontal wall at (0,0)
                try:
                    parts = move_input.split()
                    orientation_str = parts[0][1] # 'h' or 'v'
                    pos_str = parts[1].upper() # '1A'
                    
                    row_str = ''.join(filter(str.isdigit, pos_str))
                    col_char = ''.join(filter(str.isalpha, pos_str))
                    
                    row = int(row_str) - 1
                    col = ord(col_char) - ord('A')
                    
                    orientation = WallOrientation.HORIZONTAL if orientation_str == 'h' else WallOrientation.VERTICAL
                    
                    if not game.place_wall(col, row, orientation):
                        print("Invalid wall placement. Try again.")
                        continue
                except (IndexError, ValueError):
                    print("Invalid wall input format. Use 'wh 1a' or 'wv 1a'.")
                    continue
            else:
                print("Invalid input. Only basic pawn moves (up/down/left/right) or wall placements (wh 1a/wv 1a) are supported currently.")
                continue
        else:
            # AI's turn
            print("AI is thinking...")
            ai_move = get_ai_move(model, game)
            print(f"AI chose to move: {ai_move}")
            # Execute AI's move
            if isinstance(ai_move, Direction):
                game.move_player(ai_move)
            elif isinstance(ai_move, tuple) and len(ai_move) == 3:
                x, y, orientation = ai_move
                game.place_wall(x, y, orientation)

        game.next_turn()

    winner = game.get_winner()
    game.display_board()
    print("Game over!")
    if winner:
        print(f"Player {winner.playerID.value} has won!")
    else:
        print("The game is a draw!")

    print(game.get_winner_ai_coef())

if __name__ == "__main__":
    play_game()