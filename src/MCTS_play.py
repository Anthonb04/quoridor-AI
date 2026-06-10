from quoridor.game import Game
#from quoridor.ai.Monto_Carlos_tree_search import MCTS
from quoridor.ai.mcts_multiprocess import MCTS_multiprocess as MCTS
from quoridor.boardTypes import Direction, WallOrientation
import numpy as np
import time

HUMAN_PLAYER = 2

BOARD_SIZE = 9

if __name__ == "__main__":
    quoridor = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, 200)

    args = {
        'C': 1.41,
        'num_searches': 1000,
        'depth_limit': 100,
        'verbose': False,
        #'num_processes': 4,   # workers to use (defaults to cpu_count() if omitted)
        'random_c': 0.99
    }

    mcts = MCTS(quoridor, args)

    while not quoridor.game_over():
        quoridor.display_board()
        current_player = quoridor.get_current_player()
        print(f"Current player: {current_player.playerID.value}, Walls remaining: {current_player.walls}, Turn: {quoridor.turn_count}")
        print("Player1 has", quoridor.shortest_path_to_win(quoridor.board.players[0]), "moves to win")
        print("Player2 has", quoridor.shortest_path_to_win(quoridor.board.players[1]), "moves to win")

        if current_player.playerID.value == str(HUMAN_PLAYER):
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
                'jump_right': Direction.JUMP_RIGHT, 'jr': Direction.JUMP_RIGHT,
                'jump_up_left': Direction.JUMP_UP_LEFT, 'jlu': Direction.JUMP_UP_LEFT,
                'jump_up_right': Direction.JUMP_UP_RIGHT, 'jru': Direction.JUMP_UP_RIGHT,
                'jump_down_left': Direction.JUMP_DOWN_LEFT, 'jld': Direction.JUMP_DOWN_LEFT,
                'jump_down_right': Direction.JUMP_DOWN_RIGHT, 'jrd': Direction.JUMP_DOWN_RIGHT
            }
            
            # Basic pawn move
            if move_input in direction_map:
                if not quoridor.move_player(direction_map[move_input]):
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
                    
                    if not quoridor.place_wall(col, row, orientation):
                        print("Invalid wall placement. Try again.")
                        continue
                except (IndexError, ValueError):
                    print("Invalid wall input format. Use 'wh 1a' or 'wv 1a'.")
                    continue
            else:
                print("Invalid input. Only basic pawn moves (up/down/left/right) or wall placements (wh 1a/wv 1a) are supported currently.")
                continue

        else:
            # timer 
            start_time = time.time()
            # AI's turn

            neutral_state = quoridor.change_perspective()
            action_probs = mcts.search(neutral_state)
            action_index = np.argmax(action_probs)
            action = quoridor.int_to_player_action(action_index)

            action = quoridor.change_perspectiv_for_action(action)

            quoridor.player_action(action)

            end_time = time.time()
            print(f"It took {end_time - start_time :.2f} seconds")

        quoridor.next_turn()

    winner = quoridor.get_winner()
    quoridor.display_board()
    print("Game over!")
    if winner:
        print(f"Player {winner.playerID.value} has won!")
    else:
        print("The game is a draw!")


    