import torch
import numpy as np
import time

from quoridor.game import Game
from quoridor.boardTypes import Direction, WallOrientation
from model import QuoridorNet
from train import state_to_tensor, DEVICE, BOARD_SIZE, NUM_CHANNELS

from quoridor.ai.baseline import BaselineAgent, benchmark_against_baselines, play_match
from quoridor.ai.alphazero_mcts import AlphaZeroMCTS
from quoridor.ai.mcts_multiprocess import MCTS_multiprocess
import sys

# We want human to be player 1, AI to be player 2
HUMAN_PLAYER = 1

def load_model(filepath="quoridor_model.pth"):
    model = QuoridorNet(board_size=BOARD_SIZE, input_channels=NUM_CHANNELS).to(DEVICE)
    try:
        model.load_state_dict(torch.load(filepath, map_location=DEVICE))
        model.eval()
        print(f"Successfully loaded model from {filepath}")
    except FileNotFoundError:
        print(f"Error: Could not find {filepath}. Have you trained the model yet?")
        exit(1)
    return model

class NeuralNetAgent(BaselineAgent):
    """
    An agent that plays Quoridor by picking the action with the highest
    probability predicted by the trained neural network policy head.
    """
    def __init__(self, model):
        super().__init__("NeuralNetwork (Raw)")
        self.model = model
        
    def select_action(self, game_instance):
        # 1. Get state tensor
        state_tensor = state_to_tensor(game_instance).to(DEVICE)
        
        # 2. Get predictions
        with torch.no_grad():
            log_policies, value = self.model(state_tensor)
            policy_probs = torch.exp(log_policies).cpu().numpy()[0]
            
        # 3. Mask out invalid moves
        neutral_state = game_instance.change_perspective()
        valid_moves = neutral_state.get_valid_moves()
        
        if not valid_moves:
            return None
            
        valid_action_indices = [neutral_state.player_action_to_int(m) for m in valid_moves]
        masked_probs = np.zeros_like(policy_probs)
        masked_probs[valid_action_indices] = policy_probs[valid_action_indices]
        
        sum_probs = np.sum(masked_probs)
        if sum_probs > 0:
            masked_probs /= sum_probs
            best_action_idx = np.argmax(masked_probs)
        else:
            best_action_idx = np.random.choice(valid_action_indices)
            
        # 4. Convert index to action
        action = neutral_state.int_to_player_action(best_action_idx)
        action = game_instance.change_perspectiv_for_action(action)
        
        # Double check if action fails path blocking (rotation asymmetry)
        test_game = game_instance.clone()
        try:
            test_game.player_action(action)
        except RuntimeError:
            action = game_instance.shortest_path_to_win_next_move(game_instance.get_current_player())
        
        if isinstance(action, Direction):
            return ('move', action)
        elif isinstance(action, tuple) and len(action) == 3:
            orientation, x, y = action
            return ('wall', x, y, orientation)
        return None

class AlphaZeroAgent(BaselineAgent):
    """
    An agent that uses Neural Network-guided MCTS (AlphaZero style).
    """
    def __init__(self, model, num_searches=50):
        super().__init__(f"AlphaZero MCTS ({num_searches})")
        self.model = model
        self.args = {
            'C': 1.41,
            'num_searches': num_searches,
            'depth_limit': 100,
            'verbose': False,
        }
        
    def select_action(self, game_instance):
        mcts = AlphaZeroMCTS(game_instance, self.model, self.args)
        neutral_state = game_instance.change_perspective()
        action_probs = mcts.search(neutral_state)
        action_index = np.argmax(action_probs)
        action = game_instance.int_to_player_action(action_index)
        action = game_instance.change_perspectiv_for_action(action)
        
        test_game = game_instance.clone()
        try:
            test_game.player_action(action)
        except RuntimeError:
            action = game_instance.shortest_path_to_win_next_move(game_instance.get_current_player())
            
        if isinstance(action, Direction):
            return ('move', action)
        elif isinstance(action, tuple) and len(action) == 3:
            orientation, x, y = action
            return ('wall', x, y, orientation)
        return None

class OriginalMCTSAgent(BaselineAgent):
    """
    An agent that uses the original random-rollout MCTS.
    """
    def __init__(self, searches):
        super().__init__(f"Original MCTS ({searches})")
        self.searches = searches
        self.args = {
            'C': 1.41,
            'num_searches': searches,
            'depth_limit': 100,
            'verbose': False,
            'random_c': 0.99
        }
        self.mcts = None
        
    def select_action(self, game_instance):
        if self.mcts is None:
            self.mcts = MCTS_multiprocess(game_instance, self.args)
        else:
            self.mcts.game = game_instance
            
        neutral_state = game_instance.change_perspective()
        action_probs = self.mcts.search(neutral_state)
        action_index = np.argmax(action_probs)
        action = game_instance.int_to_player_action(action_index)
        action = game_instance.change_perspectiv_for_action(action)
        
        test_game = game_instance.clone()
        try:
            test_game.player_action(action)
        except RuntimeError:
            action = game_instance.shortest_path_to_win_next_move(game_instance.get_current_player())

        if isinstance(action, Direction):
            return ('move', action)
        else:
            return ('wall', action[1], action[2], action[0])

def main():
    model = load_model("/home/anthon/Documents/git/quoridor-AI/models/quoridor_model_gen_6.pth")
    
    print("\n--- Quoridor AI Evaluation ---")
    print("1. Play interactively against the trained Neural Network")
    print("2. Benchmark the Neural Network against all baselines")
    print("3. Benchmark AlphaZero MCTS vs Original MCTS")
    choice = input("Enter choice (1, 2, or 3): ").strip()
    
    if choice == "2":
        agent = NeuralNetAgent(model)
        benchmark_against_baselines(agent, num_games=10, board_size=BOARD_SIZE)
        return
    elif choice == "3":
        try:
            az_searches = int(input("Number of searches for AlphaZero MCTS (default 50): ").strip() or "50")
            mcts_searches = int(input("Number of searches for Original MCTS (default 1000): ").strip() or "1000")
        except ValueError:
            print("Invalid input. Using defaults (50 vs 1000).")
            az_searches, mcts_searches = 50, 1000
            
        show_board_input = input("Show board during matches? (y/n, default n): ").strip().lower()
        show_board = show_board_input == 'y'
            
        agent_az = AlphaZeroAgent(model, num_searches=az_searches)
        agent_mcts = OriginalMCTSAgent(mcts_searches)
        
        print(f"\nPlaying 10 matches: {agent_az.name} vs {agent_mcts.name}")
        wins, losses, draws = 0, 0, 0
        for i in range(10):
            print(f"Match {i+1}/10... ", end="", flush=True)
            game = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, 200)
            
            # Alternate starting player
            if i % 2 == 0:
                res = play_match(agent_az, agent_mcts, game, verbose=False, display_Board=show_board)
                if res == 1: 
                    wins += 1; print(f"{agent_az.name} won")
                elif res == -1: 
                    losses += 1; print(f"{agent_mcts.name} won")
                else: 
                    draws += 1; print("Draw")
            else:
                res = play_match(agent_mcts, agent_az, game, verbose=False, display_Board=show_board)
                if res == -1: 
                    wins += 1; print(f"{agent_az.name} won")
                elif res == 1: 
                    losses += 1; print(f"{agent_mcts.name} won")
                else: 
                    draws += 1; print("Draw")
                
        print("\n=== Final Results ===")
        print(f"{agent_az.name} Wins: {wins}")
        print(f"{agent_mcts.name} Wins: {losses}")
        print(f"Draws: {draws}")
        return

    quoridor = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, 200)

    print("\nYou are Player 1. The AI (Neural Network) is Player 2.")
    print("Commands:")
    print("  Move: up/u, down/d, left/l, right/r, ju, jd, jl, jr, jul, jur, jdl, jdr")
    print("  Wall: wh 1a (horizontal at 1A), wv 1a (vertical at 1A)")
    print("------------------------------\n")

    while not quoridor.game_over():
        quoridor.display_board()
        current_player = quoridor.get_current_player()
        print(f"Current player: {current_player.playerID.value}, Walls remaining: {current_player.walls}, Turn: {quoridor.turn_count}")
        print("Player 1 has", quoridor.shortest_path_to_win(quoridor.board.players[0]), "moves to win")
        print("Player 2 has", quoridor.shortest_path_to_win(quoridor.board.players[1]), "moves to win")

        if current_player.playerID.value == str(HUMAN_PLAYER):
            # --- HUMAN TURN ---
            move_input = input("Enter your move (e.g., 'up', 'wh 1a'): ").strip().lower()
            direction_map = {
                'up': Direction.UP, 'u': Direction.UP,
                'down': Direction.DOWN, 'd': Direction.DOWN,
                'left': Direction.LEFT, 'l': Direction.LEFT,
                'right': Direction.RIGHT, 'r': Direction.RIGHT,
                'jump_up': Direction.JUMP_UP, 'ju': Direction.JUMP_UP,
                'jump_down': Direction.JUMP_DOWN, 'jd': Direction.JUMP_DOWN,
                'jump_left': Direction.JUMP_LEFT, 'jl': Direction.JUMP_LEFT,
                'jump_right': Direction.JUMP_RIGHT, 'jr': Direction.JUMP_RIGHT,
                'jump_up_left': Direction.JUMP_UP_LEFT, 'jul': Direction.JUMP_UP_LEFT,
                'jump_up_right': Direction.JUMP_UP_RIGHT, 'jur': Direction.JUMP_UP_RIGHT,
                'jump_down_left': Direction.JUMP_DOWN_LEFT, 'jdl': Direction.JUMP_DOWN_LEFT,
                'jump_down_right': Direction.JUMP_DOWN_RIGHT, 'jdr': Direction.JUMP_DOWN_RIGHT
            }
            
            if move_input in direction_map:
                if not quoridor.move_player(direction_map[move_input]):
                    print("Invalid move. Try again.")
                    continue
            elif move_input.startswith('w'):
                try:
                    parts = move_input.split()
                    orientation_str = parts[0][1] # 'h' or 'v'
                    pos_str = parts[1].upper() # '1A'
                    
                    row_str = ''.join(filter(str.isdigit, pos_str))
                    col_char = ''.join(filter(str.isalpha, pos_str))
                    
                    row = int(row_str) - 1
                    col = ord(col_char) - ord('A')
                    
                    orientation = WallOrientation.HORIZONTAL if orientation_str == 'h' else WallOrientation.VERTICAL
                    
                    if not quoridor.place_wall(col, row, orientation):
                        print("Invalid wall placement. Try again.")
                        continue
                except (IndexError, ValueError):
                    print("Invalid wall input format. Use 'wh 1a' or 'wv 1a'.")
                    continue
            else:
                print("Invalid input.")
                continue

        else:
            # --- AI (NEURAL NETWORK) TURN ---
            start_time = time.time()
            agent = NeuralNetAgent(model)
            action_tuple = agent.select_action(quoridor)
            
            if action_tuple:
                action_type = action_tuple[0]
                if action_type == 'move':
                    action = action_tuple[1]
                else: # wall
                    action = (action_tuple[3], action_tuple[1], action_tuple[2])
                    
                quoridor.player_action(action)
                print(f"AI chose: {action}")
            else:
                print("AI had no valid moves.")

            end_time = time.time()
            print(f"AI took {end_time - start_time :.4f} seconds")

        quoridor.next_turn()

    winner = quoridor.get_winner()
    quoridor.display_board()
    print("Game over!")
    if winner:
        print(f"Player {winner.playerID.value} has won!")
    else:
        print("The game is a draw!")

if __name__ == "__main__":
    main()
