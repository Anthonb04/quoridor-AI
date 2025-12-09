from game import Game
from Monto_Carlos_tree_search import MCTS
from boardTypes import Direction, WallOrientation
import numpy as np

HUMAN_PLAYER = 1

BOARD_SIZE = 9

quoridor = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, 50)

args = {
    'C': 1.41,
    'num_searches': 1000
}

mcts = MCTS(quoridor, args)

while not quoridor.game_over():
    quoridor.display_board()
    current_player = quoridor.get_current_player()
    print(f"Current player: {current_player.playerID.value}, Walls remaining: {current_player.walls}, Turn: {quoridor.turn_count}")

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
            'jump_right': Direction.JUMP_RIGHT, 'jr': Direction.JUMP_RIGHT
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
        neutral_state = quoridor.change_perspective()
        rotate = quoridor.change_perspective()
        mcts_prob = mcts.search(neutral_state)
        action = rotate.int_to_player_action(np.argmax(mcts_prob))
        print(action)
        print(np.argmax(mcts_prob))
        #action = quoridor.change_perspectiv_for_action(action)
        #print(action)

        quoridor.player_action(action)

    
    quoridor.next_turn()



winner = quoridor.get_winner()
quoridor.display_board()
print("Game over!")
if winner:
    print(f"Player {winner.playerID.value} has won!")
else:
    print("The game is a draw!")


    