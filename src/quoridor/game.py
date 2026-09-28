from collections import deque
import heapq
from .board import Board
from .boardTypes import Symbol, Direction, WallOrientation
from .player import Player
import random
from .astar import AStar, AStarNode


BOARD_SIZE = 9

class Game:
    """
        Game class that contains the board and players.
    """
    def __init__(self, width : int, height : int, walls : int, nrPlayers : int, max_turns : int = 10):
        self.board = Board(width, height, walls, nrPlayers)
        self.currentPlayerIndex = 0
        self.turn_count = 0
        self.max_turns = max_turns
        self.action_size = 12 + (width - 1) * (height - 1) * 2

    def clone(self):
        """Creates a fast, deep copy of the game state."""
        cloned_game = Game(self.board.width, self.board.height, self.board.totalWalls, self.board.nrPlayers, self.max_turns)
        cloned_game.currentPlayerIndex = self.currentPlayerIndex
        cloned_game.turn_count = self.turn_count
        cloned_game.board = self.board.clone()
        return cloned_game

    def get_current_player(self):
        return self.board.players[self.currentPlayerIndex]

    def next_turn(self):
        self.currentPlayerIndex = (self.currentPlayerIndex + 1) % self.board.nrPlayers
        self.turn_count += 1

    def player_action(self, action):
        if isinstance(action, Direction):
            if not self.move_player(action):
                print("Invalid Action", action)
                self.display_board()
                raise RuntimeError("Invalid Action")
                #self.print_valid_moves()
        elif isinstance(action, tuple) and len(action) == 3:
            orientation, x, y = action
            if not self.place_wall(x, y, orientation):
                print("Invalid Action", action)
                print(f"  In all_valid_walls_placement(): {action in self.all_valid_walls_placement()}")
                # --- Which exact condition caused the failure? ---
                if orientation == WallOrientation.HORIZONTAL:
                    c1 = self.board.horizontalWalls[y][x]
                    c2 = self.board.horizontalWalls[y][x + 1]
                    cross = self.board.verticalWalls[y][x]
                    print(f"  horizontalWalls[{y}][{x}]   = {c1}  (must be 0)")
                    print(f"  horizontalWalls[{y}][{x+1}] = {c2}  (must be 0)")
                    print(f"  verticalWalls[{y}][{x}] (cross-wall) = {cross}  (must not be 1)")
                else:  # VERTICAL
                    c1 = self.board.verticalWalls[y][x]
                    c2 = self.board.verticalWalls[y + 1][x]
                    cross = self.board.horizontalWalls[y][x]
                    print(f"  verticalWalls[{y}][{x}]   = {c1}  (must be 0)")
                    print(f"  verticalWalls[{y+1}][{x}] = {c2}  (must be 0)")
                    print(f"  horizontalWalls[{y}][{x}] (cross-wall) = {cross}  (must not be 1)")
                # --- Path check ---
                if orientation == WallOrientation.VERTICAL:
                    self.board.verticalWalls[y][x] = 1
                    self.board.verticalWalls[y + 1][x] = 2
                else:
                    self.board.horizontalWalls[y][x] = 1
                    self.board.horizontalWalls[y][x + 1] = 2
                path_ok = self.valid_placed_walls()
                if orientation == WallOrientation.VERTICAL:
                    self.board.verticalWalls[y][x] = 0
                    self.board.verticalWalls[y + 1][x] = 0
                else:
                    self.board.horizontalWalls[y][x] = 0
                    self.board.horizontalWalls[y][x + 1] = 0
                print(f"  valid_placed_walls() (path check) = {path_ok}")
                self.display_board()
                raise RuntimeError("Invalid Action")
                #self.print_all_valid_walls_placement()

        else:
            print("Shouldn't happen")
            print(action)
            raise TypeError
        
    def player_action_to_int(self, action):
        """
        Converts action to int

        :param action: Action that the player does
        """
        if isinstance(action, Direction):
            return action.value - 1
        elif isinstance(action, tuple) and len(action) == 3:
            orientation, x, y = action
            return 12 + (orientation.value - 1) * 64 + x * 8 + y
        else:
            print("Invalid action", action)
            raise TypeError
    
    def change_perspectiv_for_action(self, action):
        if self.get_current_player().playerID != Symbol.PLAYER_1: 
            if isinstance(action, Direction):
                return Direction(action.value - 1 if action.value % 2 == 0 else action.value + 1)
            elif isinstance(action, tuple) and len(action) == 3:
                orientation, x, y = action
                if orientation == WallOrientation.VERTICAL:
                    x = self.board.width - x - 2
                    y = self.board.height - y - 2
                else:  # HORIZONTAL
                    x = self.board.width - x - 2
                    y = self.board.height - y - 2
                return (orientation, x, y)
            else:
                print("Invalid action", action)
                raise TypeError
            
        return action

    def int_to_player_action(self, i):
        if i <= 11:
            return Direction(i+1)
        elif i > 11 and i <= 75:
            return (WallOrientation(1), (i-12) // 8, (i-12) % 8)
        elif i > 75 and i <= 139:
            return (WallOrientation(2), (i-76) // 8, (i-76) % 8)
        else:
            print("Too high int")
            raise TypeError

    def move_player(self, direction):
        """
        Move the current player in the specified direction.
        Direction can be UP, DOWN, LEFT, RIGHT. Check if the move is valid before moving.
        For example, check if the move does not hit a wall or go out of bounds.
        If another player is in the way, you can jump over them and if it is a wall behind them, 
        the player can not jump over the wall. The player will have to choose another jump direction.
        This will have to check if their is no wall in the way and if the player can jump over the other player.
        """
        try:
            player = self.get_current_player()
            if direction == Direction.UP:
                # Check if there is a wall above and no player in the way
                if player.y > 0 and self.board.horizontalWalls[player.y - 1][player.x] == 0 and \
                not any(p.x == player.x and p.y == player.y - 1 for p in self.board.players):
                    player.y -= 1
                    return True
            elif direction == Direction.DOWN:
                # Check if there is a wall below and no player in the way
                if player.y < self.board.height - 1 and self.board.horizontalWalls[player.y][player.x] == 0 and \
                not any(p.x == player.x and p.y == player.y + 1 for p in self.board.players):
                    player.y += 1
                    return True
            elif direction == Direction.LEFT:
                # Check if there is a wall to the left and no player in the way
                if player.x > 0 and self.board.verticalWalls[player.y][player.x - 1] == 0 and \
                not any(p.x == player.x - 1 and p.y == player.y for p in self.board.players):
                    player.x -= 1
                    return True
            elif direction == Direction.RIGHT:
                # Check if there is a wall to the right and no player in the way
                if player.x < self.board.width - 1 and self.board.verticalWalls[player.y][player.x] == 0 and \
                not any(p.x == player.x + 1 and p.y == player.y for p in self.board.players):
                    player.x += 1
                    return True
            elif direction == Direction.JUMP_UP:
                # Check if there is a player above and no wall in the way is only valid if the player can jump over the other player,
                # but it cant jump over a wall or another player.
                if player.y > 1 and self.board.horizontalWalls[player.y - 1][player.x] == 0 and \
                any(p.x == player.x and p.y == player.y - 1 for p in self.board.players) and \
                not any(self.board.horizontalWalls[player.y - 2][player.x] >= 1 or \
                        (p.x == player.x and p.y == player.y - 2) for p in self.board.players):
                    player.y -= 2
                    return True
            elif direction == Direction.JUMP_DOWN:
                # Check if there is a player below and no wall in the way
                if player.y < self.board.height - 2 and self.board.horizontalWalls[player.y][player.x] == 0 and \
                any(p.x == player.x and p.y == player.y + 1 for p in self.board.players) and \
                not any(self.board.horizontalWalls[player.y + 1][player.x] >= 1 or \
                        (p.x == player.x and p.y == player.y + 2) for p in self.board.players):
                    player.y += 2
                    return True
            elif direction == Direction.JUMP_LEFT:
                # Check if there is a player to the left and no wall in the way
                if player.x > 1 and self.board.verticalWalls[player.y][player.x - 1] == 0 and \
                any(p.x == player.x - 1 and p.y == player.y for p in self.board.players) and \
                not any(self.board.verticalWalls[player.y][player.x - 2] >= 1 or \
                        (p.x == player.x - 2 and p.y == player.y) for p in self.board.players):
                    player.x -= 2
                    return True
            elif direction == Direction.JUMP_RIGHT:
                # Check if there is a player to the right and no wall in the way
                if player.x < self.board.width - 2 and self.board.verticalWalls[player.y][player.x] == 0 and \
                any(p.x == player.x + 1 and p.y == player.y for p in self.board.players) and \
                not any(self.board.verticalWalls[player.y][player.x + 1] >= 1 or \
                        (p.x == player.x + 2 and p.y == player.y) for p in self.board.players):
                    player.x += 2
                    return True
            elif direction == Direction.JUMP_UP_LEFT:
                # Check if there is a player above and to the left and no wall in the way. It has to be a wall behind the player 
                # we jump over.
                # Case 1: Jump over player above, then move left
                # Requires a wall behind the player at (x, y-1)
                if player.x == 0 or player.y == 0:
                    return False


                jump_over_up = (player.y >= 1 and
                                any(p.x == player.x and p.y == player.y - 1 for p in self.board.players) and
                                (player.y == 1 or self.board.horizontalWalls[player.y - 2][player.x] >= 1) and # Wall behind jumped player
                                self.board.horizontalWalls[player.y - 1][player.x] == 0 and # No wall between current and jumped player
                                self.board.verticalWalls[player.y - 1][player.x - 1] == 0 and # No wall to the left of destination
                                not any(p.x == player.x - 1 and p.y == player.y - 1 for p in self.board.players))

                # Case 2: Jump over player to the left, then move up
                # Requires a wall behind the player at (x-1, y)
                jump_over_left = (player.x >= 1 and
                                any(p.x == player.x - 1 and p.y == player.y for p in self.board.players) and
                                (player.x == 1 or self.board.verticalWalls[player.y][player.x - 2] >= 1) and # Wall behind jumped player
                                self.board.verticalWalls[player.y][player.x - 1] == 0 and # No wall between current and jumped player
                                self.board.horizontalWalls[player.y - 1][player.x - 1] == 0 and # No wall above destination
                                not any(p.x == player.x - 1 and p.y == player.y - 1 for p in self.board.players))

                if player.y > 0 and player.x > 0 and (jump_over_up or jump_over_left):
                    player.y -= 1
                    player.x -= 1
                    return True
            elif direction == Direction.JUMP_UP_RIGHT:
                # Check if there is a player above and to the right and no wall in the way. It has to be a wall behind the player 
                # we jump over.
                if player.x == self.board.width - 1 or player.y == 0:
                    return False

                jump_over_up = (player.y >= 1 and
                                any(p.x == player.x and p.y == player.y - 1 for p in self.board.players) and
                                (player.y == 1 or self.board.horizontalWalls[player.y - 2][player.x] >= 1) and
                                self.board.horizontalWalls[player.y - 1][player.x] == 0 and
                                self.board.verticalWalls[player.y - 1][player.x] == 0 and
                                not any(p.x == player.x + 1 and p.y == player.y - 1 for p in self.board.players))

                jump_over_right = (player.x <= self.board.width - 2 and
                                any(p.x == player.x + 1 and p.y == player.y for p in self.board.players) and
                                (player.x == self.board.width - 2 or self.board.verticalWalls[player.y][player.x + 1 if player.x < 7 else 6] >= 1) and
                                self.board.verticalWalls[player.y][player.x] == 0 and
                                self.board.horizontalWalls[player.y - 1][player.x + 1] == 0 and
                                not any(p.x == player.x + 1 and p.y == player.y - 1 for p in self.board.players))

                if player.y > 0 and player.x < self.board.width - 1 and (jump_over_up or jump_over_right):
                    player.y -= 1
                    player.x += 1
                    return True
            elif direction == Direction.JUMP_DOWN_LEFT:
                # Check if there is a player below and to the left and no wall in the way. It has to be a wall behind the player 
                # we jump over.
                if player.x == 0 or player.y == self.board.height - 1:
                    return False

                jump_over_down = (player.y <= self.board.height - 2 and
                                any(p.x == player.x and p.y == player.y + 1 for p in self.board.players) and
                                (player.y == self.board.height - 2 or self.board.horizontalWalls[player.y + 1][player.x] >= 1 )and
                                self.board.horizontalWalls[player.y][player.x] == 0 and
                                self.board.verticalWalls[player.y + 1][player.x - 1] == 0 and
                                not any(p.x == player.x - 1 and p.y == player.y + 1 for p in self.board.players))

                jump_over_left = (player.x >= 1 and
                                any(p.x == player.x - 1 and p.y == player.y for p in self.board.players) and
                                (player.x == 1 or self.board.verticalWalls[player.y][player.x - 2] >= 1) and
                                self.board.verticalWalls[player.y][player.x - 1] == 0 and
                                self.board.horizontalWalls[player.y][player.x - 1] == 0 and
                                not any(p.x == player.x - 1 and p.y == player.y + 1 for p in self.board.players))

                if player.y < self.board.height - 1 and player.x > 0 and (jump_over_down or jump_over_left):
                    player.y += 1
                    player.x -= 1
                    return True
            elif direction == Direction.JUMP_DOWN_RIGHT:
                # Check if there is a player below and to the right and no wall in the way. It has to be a wall behind the player 
                # we jump over.
                if player.x == self.board.width - 1 or player.y == self.board.height - 1:
                    return False

                jump_over_down = (player.y <= self.board.height - 2 and
                                any(p.x == player.x and p.y == player.y + 1 for p in self.board.players) and
                                (player.y == self.board.height - 2 or self.board.horizontalWalls[player.y + 1][player.x] >= 1) and
                                self.board.horizontalWalls[player.y][player.x] == 0 and
                                self.board.verticalWalls[player.y + 1][player.x] == 0 and
                                not any(p.x == player.x + 1 and p.y == player.y + 1 for p in self.board.players))

                jump_over_right = (player.x < self.board.width - 1 and
                                any(p.x == player.x + 1 and p.y == player.y for p in self.board.players) and
                                (player.x == self.board.width - 2 or self.board.verticalWalls[player.y][player.x + 1] >= 1) and
                                self.board.verticalWalls[player.y][player.x] == 0 and
                                self.board.horizontalWalls[player.y][player.x + 1] == 0 and
                                not any(p.x == player.x + 1 and p.y == player.y + 1 for p in self.board.players))

                if player.y < self.board.height - 1 and player.x < self.board.width - 1 and (jump_over_down or jump_over_right):
                    player.y += 1
                    player.x += 1
                    return True
                
            return False
        except Exception as e:
            print(e)
            print(self.get_current_player())
            self.display_board()
            raise e

        
    def get_valid_moves(self):
        """
        Returns all valid wallplacements and valid player moves on the board
        """
        return self.valid_moves() + self.all_valid_walls_placement()
                    
    def for_fully_expanded_MCTS(self):
        # 1. ALWAYS include the best path moves
        # Explicitly type as list to avoid Pylance complaining about appending tuples to list[Direction]
        moves: list = list(self.shortest_path_to_win_next_move_array(self.get_current_player()))
        
        # 2. ALWAYS include all other basic pawn moves (crucial for dodging traps)
        for pawn_move in self.valid_moves():
            if pawn_move not in moves:
                moves.append(pawn_move)
                
        # 3. Only include walls if they are highly disruptive (prune useless walls)
        if self.get_current_player().walls > 0:
            blocking_walls = self.could_block_opponent_optimal_wall_placement()
            if blocking_walls:
                for wall in blocking_walls:
                    if wall not in moves:
                        moves.append(wall)
            
            # Optionally add top walls that delay the opponent
            delay_walls = self.all_valid_stop_opponent_longer_dist()
            # Sort to actually get the "top" walls (highest distance delay first)
            delay_walls.sort(key=lambda x: x[0], reverse=True)
            
            for dist, wall in delay_walls[:3]: # Only take the top 3 best walls!
                if wall not in moves:
                    moves.append(wall)
                    
        return moves
        
    def get_moves_for_MCTS(self, random_C : float):
        """
        This function is for MCTS to make the number of moves smaller and less random. To make the game shorter.
        It will give more optimal moves. However with random_C we can force the agent to ...
        
        :param self: Description
        :param random_C: Is a constant used to decide to return all moves
        :type random_C: float
        """

        random_value = random.random()
        
        # 1. High probability: Just take the shortest path.
        if random_value < random_C:
            array_of_moves = self.shortest_path_to_win_next_move_array(self.get_current_player())
            if len(array_of_moves) > 0:
                return array_of_moves
            else:
                print(self.get_current_player())
                print(self.shortest_path_to_win(self.get_current_player()))
                self.print_valid_moves()
                self.display_board()
                raise RuntimeError("Logic error in function(get_moves_for_MCTS): Shouldn't be possible! We are at the goal")

        # 2. Low probability: Do something random to add variance.
        if self.get_current_player().walls > 0 and random.random() < 0.2:
            # 20% chance to just place a completely random valid wall
            valid_walls = self.all_valid_walls_placement()
            if valid_walls:
                return [random.choice(valid_walls)]
                
        # 3. Fallback: take a random valid pawn move
        return self.valid_moves()
    


    def valid_moves(self):
        """
        Return a list of valid moves for the current player.
        """
        valid_moves = []
        for direction in Direction:
            # Clone the game to test the move without affecting the actual state
            test_game = self.clone()
            if test_game.move_player(direction):
                valid_moves.append(direction)
        return valid_moves
    
    def print_valid_moves(self):
        """
        Print a list of valid moves for the current player and their direction.
        """
        valid_moves = self.valid_moves()
        if valid_moves:
            print(f"Valid moves for player {self.get_current_player().playerID.value}:")
            for direction in valid_moves:
                print(f"- {direction.name}")
        else:
            print("No valid moves for the current player.")



    def __str__(self):
        return f"Game with {self.board.nrPlayers} players on a {self.board.width}x{self.board.height} board."
    

    """Board
        Empty where you can place walls: |-+
        players: 1 2 3 4
        Walls: #

       |   |   |   | 1 |   |   |   |      
    ---+---+---+---+---+---+---+---+---
       |   |   |   |   |   |   |   |   
    ---+---+---+---+---+---+---+---+---
       |   |   |   |   |   |   |   |   
    ---+---+---+---+---+---+---+---+---
       |   |   |   |   |   |   |   |
    ---+---+---+---+---+---+---+---+---
     3 |   |   |   |   |   |   |   | 4
    ---+---+---+---+---+---+---+---+---
       |   |   |   |   |   |   |   |
    ---+---+---+---+---+---+---+---+---
       |   |   |   |   |   |   |   |
    ---+---+---+---+---+---+---+---+---
       |   |   |   |   |   |   |   |
    ---+---+---+---+---+---+---+---+---
       |   |   |   | 2 |   |   |   |

    """
    def get_player_state(self):
        player_state = [[' ' for _ in range(self.board.width)] for _ in range(self.board.height)]
        for player in self.board.players:
            player_state[player.y][player.x] = player.playerID.value
        return player_state
        
    
    def display_board(self):
        player_state = self.get_player_state()
        # Print column letters
        col_labels = '   ' + ' '.join(f' {chr(ord("A") + x)} ' for x in range(self.board.width))
        print(col_labels)
        print()
        for y in range(self.board.height):
            # Print row number at the start
            row_label = f'{y+1:2d} '
            row = row_label
            for x in range(self.board.width):
                symbol = player_state[y][x]
                if symbol in ['1', '2', '3', '4']:
                    row += f' {symbol} '
                elif symbol == Symbol.WALL.value:
                    row += f' {Symbol.WALL.value} '
                else:
                    row += f' {Symbol.EMPTY.value} '
                if x < self.board.width - 1:
                    wall = Symbol.WALL.value if self.board.verticalWalls[y][x] >= 1 else '|'
                    row += wall
            print(row)
            if y < self.board.height - 1:
                horizontal_row = '   '
                for x in range(self.board.width):
                    horizontal_row += Symbol.WALL.value*3 if self.board.horizontalWalls[y][x] >= 1 else '---'
                    if x < self.board.width - 1:
                        if self.board.verticalWalls[y][x] == 1:
                            horizontal_row += '#'
                        elif self.board.horizontalWalls[y][x] == 1:
                            horizontal_row += '#'
                        else:
                            horizontal_row += '+'
                print(horizontal_row)

    def place_wall(self, x, y, orientation : WallOrientation) -> bool:
        """
        Place a wall on the board at the specified position and orientation.
        Orientation can be 'horizontal' or 'vertical'. A wall takes up two spaces in the direction of its orientation.
        Example:
        If you place a horizontal wall at (x, y), it will occupy (x, y) and (x+1, y). So you need to ensure that the wall does 
        not go out of bounds. If cant place a wall, it will False.
        """
        if self.get_current_player().walls <= 0:
            return False
        if orientation == WallOrientation.HORIZONTAL:
            if x < 0 or x >= self.board.width - 1 or y < 0 or y >= self.board.height - 1:
                #print("Wall position out of bounds.")
                return False
            if (self.board.horizontalWalls[y][x] >= 1 or self.board.horizontalWalls[y][x + 1] >= 1) or self.board.verticalWalls[y][x] == 1:
                if __name__ == "__main__":
                    print("Wall already exists at this position.")
                #print("Wall already exists at this position.")
                return False
            self.board.horizontalWalls[y][x] = 1
            self.board.horizontalWalls[y][x + 1] = 2
            if not self.valid_placed_walls():
                self.board.horizontalWalls[y][x] = 0
                self.board.horizontalWalls[y][x + 1] = 0
                return False
        elif orientation == WallOrientation.VERTICAL:
            if x < 0 or x >= self.board.width-1 or y < 0 or y >= self.board.height - 1:
                #print("Wall position out of bounds.")
                return False
            if (self.board.verticalWalls[y][x] >= 1 or self.board.verticalWalls[y + 1][x] >= 1) or self.board.horizontalWalls[y][x] == 1:
                #print("Wall already exists at this position.")
                return False
            self.board.verticalWalls[y][x] = 1
            self.board.verticalWalls[y + 1][x] = 2
            if not self.valid_placed_walls():
                self.board.verticalWalls[y][x] = 0
                self.board.verticalWalls[y + 1][x] = 0
                return False
        else:
            print("Invalid wall orientation.")
            return False
        
        self.get_current_player().walls -= 1
        return True
    
    def all_valid_stop_opponent_longer_dist(self) -> list[tuple[int, tuple[WallOrientation, int, int]]]:
        player = self.get_current_player()
        opponent_idx = (self.currentPlayerIndex + 1) % self.board.nrPlayers
        opponent = self.board.players[opponent_idx]

        if player.walls == 0 or opponent.walls == 0:
            return []

        # --- 1. Calculate opponent's best move against the current player ---
        # To do this, we need to simulate the game from the opponent's perspective.
        game_for_opponent = self.clone()
        game_for_opponent.currentPlayerIndex = opponent_idx
        
        # The player for the opponent to block is the current player of the original game.
        # In the cloned game, the "opponent" is the original player.
        opponents_best_placements = game_for_opponent.add_new_dist_to_wall_placement(game_for_opponent.all_valid_optimal_wall_placements())
        
        if not opponents_best_placements:
            # The opponent has no way to extend our path, so there's nothing to block.
            return []
        
        max_dist_opponent_can_inflict = max(p[0] for p in opponents_best_placements)

        # --- 2. Iterate through our valid wall placements to find ones that "nerf" the opponent's move ---
        list_of_good_wall_placements = []
        
        # This approach is more efficient as it only checks valid placements.
        for orientation, x, y in self.could_block_opponent_optimal_wall_placement():
            
            # Temporarily place our wall to see its effect
            if orientation == WallOrientation.HORIZONTAL:
                self.board.horizontalWalls[y][x] = 1
                self.board.horizontalWalls[y][x + 1] = 2
            else: # VERTICAL
                self.board.verticalWalls[y][x] = 1
                self.board.verticalWalls[y + 1][x] = 2

            # --- 3. Recalculate opponent's best move against us with our new wall in place ---
            game_for_opponent_after_my_move = self.clone()
            game_for_opponent_after_my_move.currentPlayerIndex = opponent_idx
            
            new_opponents_best_placements = game_for_opponent_after_my_move.add_new_dist_to_wall_placement(game_for_opponent_after_my_move.all_valid_optimal_wall_placements())

            if not new_opponents_best_placements:
                # Our wall prevents the opponent from making any path-extending moves.
                # This is a great outcome, so the move is good.
                my_path_len_after_move = self.shortest_path_to_win(player)
                list_of_good_wall_placements.append((my_path_len_after_move, (orientation, x, y)))
            else:
                new_max_dist_opponent_can_inflict = max(p[0] for p in new_opponents_best_placements)
                if new_max_dist_opponent_can_inflict < max_dist_opponent_can_inflict:
                    # Our wall placement successfully reduced the effectiveness of the opponent's best blocking move.
                    list_of_good_wall_placements.append((new_max_dist_opponent_can_inflict, (orientation, x, y)))

            # --- 4. Undo our temporary wall placement ---
            if orientation == WallOrientation.HORIZONTAL:
                self.board.horizontalWalls[y][x] = 0
                self.board.horizontalWalls[y][x + 1] = 0
            else: # VERTICAL
                self.board.verticalWalls[y][x] = 0
                self.board.verticalWalls[y + 1][x] = 0

        return list_of_good_wall_placements
    
    def add_new_dist_to_wall_placement(self, wall_placements: list[tuple[WallOrientation, int, int]]) -> list[tuple[int, tuple[WallOrientation, int, int]]]:
        wall_placements_with_dist = []
        for placement in wall_placements:
            wall_placements_with_dist.append((self.shortest_path_to_win(self.get_current_player()), placement))
        return wall_placements_with_dist
        
    
    def could_block_opponent_optimal_wall_placement(self) -> list[tuple[WallOrientation, int, int]]:
        player = self.get_current_player()
        start = AStarNode(player.x, player.y)

        target_y_or_x, is_horizontal_target = self.goal_for_player(player)
        path = AStar().search(start, target_y_or_x, is_horizontal_target, self.board)

        all_valid_walls = self.all_valid_walls_placement()
        if not all_valid_walls:
            return []

        could_block_list = []
        for i in range(len(path)):
            node = path[i]
            for posX in range(node.x-2, node.x+1):
                for posY in range(node.y-2, node.y+1):
                    if (WallOrientation.HORIZONTAL, posX, posY) in all_valid_walls and (WallOrientation.HORIZONTAL, posX, posY) not in could_block_list:
                        could_block_list.append((WallOrientation.HORIZONTAL, posX, posY))
                    if (WallOrientation.VERTICAL, posX, posY) in all_valid_walls and (WallOrientation.VERTICAL, posX, posY) not in could_block_list:
                        could_block_list.append((WallOrientation.VERTICAL, posX, posY))

        return could_block_list
        
    
    def all_valid_optimal_wall_placements(self, opponent: Player | None = None) -> list[tuple[WallOrientation, int, int]]:
        """
        Return a list of all valid wall placements for the current player that makes the shortest path to the goal longer for the opponent.
        
        :param self: Description
        :return: Returns a list of tuples with the distance to the goal and the wall placement.
        :rtype: list[tuple[int, tuple[WallOrientation, int, int]]]
        """
        if opponent is None:
            opponent = self.board.players[(self.currentPlayerIndex + 1) % self.board.nrPlayers]

        start = AStarNode(opponent.x, opponent.y)

        target_y_or_x, is_horizontal_target = self.goal_for_player(opponent)
        path = AStar().search(start, target_y_or_x, is_horizontal_target, self.board)

        all_valid_walls = self.all_valid_walls_placement()
        if not all_valid_walls:
            return []
        
        list_of_valid_walls_longer_path = []
        for i in range(1, len(path)):
            node_before = path[i-1]
            node = path[i]
            direction = (node.x - node_before.x, node.y - node_before.y)
            if direction == (1, 0):
                orientation = WallOrientation.VERTICAL
                if (orientation, node_before.x, node_before.y-1) in all_valid_walls:
                    list_of_valid_walls_longer_path.append((orientation, node_before.x, node_before.y-1))
                if (orientation, node_before.x, node_before.y) in all_valid_walls:
                    list_of_valid_walls_longer_path.append((orientation, node_before.x, node_before.y))
            elif direction == (0, 1):
                orientation = WallOrientation.HORIZONTAL
                if (orientation, node_before.x-1, node_before.y) in all_valid_walls:
                    list_of_valid_walls_longer_path.append((orientation, node_before.x-1, node_before.y))
                if (orientation, node_before.x, node_before.y) in all_valid_walls:
                    list_of_valid_walls_longer_path.append((orientation, node_before.x, node_before.y))

            elif direction == (-1, 0):
                orientation = WallOrientation.VERTICAL
                if (orientation, node_before.x-1, node_before.y-1) in all_valid_walls:
                    list_of_valid_walls_longer_path.append((WallOrientation.VERTICAL, node_before.x-1, node_before.y-1))
                if (orientation, node_before.x-1, node_before.y) in all_valid_walls:
                    list_of_valid_walls_longer_path.append((WallOrientation.VERTICAL, node_before.x-1, node_before.y))
            elif direction == (0, -1):
                orientation = WallOrientation.HORIZONTAL
                if (orientation, node_before.x-1, node_before.y-1) in all_valid_walls:
                    list_of_valid_walls_longer_path.append((orientation, node_before.x-1, node_before.y-1))
                if (orientation, node_before.x, node_before.y-1) in all_valid_walls:
                    list_of_valid_walls_longer_path.append((orientation, node_before.x, node_before.y-1))



            """# Vertical wall
            if node_before.y == node.y:
                if (WallOrientation.VERTICAL, node_before.x, node_before.y-1) in all_valid_walls:
                    list_of_valid_walls_longer_path.append((WallOrientation.VERTICAL, node_before.x, node_before.y-1))
                if (WallOrientation.VERTICAL, node_before.x, node_before.y) in all_valid_walls:
                    list_of_valid_walls_longer_path.append((WallOrientation.VERTICAL, node_before.x, node_before.y))
            # Horizontal wall
            elif node_before.x == node.x:
                if (WallOrientation.HORIZONTAL, node_before.x-1, node_before.y) in all_valid_walls:
                    list_of_valid_walls_longer_path.append((WallOrientation.HORIZONTAL, node_before.x-1, node_before.y))
                if (WallOrientation.HORIZONTAL, node_before.x, node_before.y) in all_valid_walls:
                    list_of_valid_walls_longer_path.append((WallOrientation.HORIZONTAL, node_before.x, node_before.y))"""

        return list_of_valid_walls_longer_path
    
    def get_shortest_path_nodes(self, player: Player) -> list[tuple[int, int]] | None:
        """
        Returns the sequence of coordinates (x, y) along the shortest path from
        the player to their winning target using A*. Returns None if no path exists.
        """
        target_y_or_x, is_horizontal = self.goal_for_player(player)
        start_x, start_y = player.x, player.y
        h_start = abs(target_y_or_x - start_y) if is_horizontal else abs(target_y_or_x - start_x)
        pq = [(h_start, 0, start_x, start_y)]
        visited = {(start_x, start_y): 0}
        parent = {}
        board = self.board
        height, width = board.height, board.width
        h_walls, v_walls = board.horizontalWalls, board.verticalWalls

        while pq:
            _, g, cx, cy = heapq.heappop(pq)
            if g > visited[(cx, cy)]:
                continue
            if (cy == target_y_or_x) if is_horizontal else (cx == target_y_or_x):
                path = []
                curr = (cx, cy)
                while curr in parent:
                    path.append(curr)
                    curr = parent[curr]
                path.append((start_x, start_y))
                path.reverse()
                return path

            ng = g + 1
            if cy > 0 and h_walls[cy - 1][cx] == 0:
                nxt = (cx, cy - 1)
                if nxt not in visited or ng < visited[nxt]:
                    visited[nxt] = ng
                    parent[nxt] = (cx, cy)
                    h = abs(target_y_or_x - (cy - 1)) if is_horizontal else abs(target_y_or_x - cx)
                    heapq.heappush(pq, (ng + h, ng, cx, cy - 1))
            if cy < height - 1 and h_walls[cy][cx] == 0:
                nxt = (cx, cy + 1)
                if nxt not in visited or ng < visited[nxt]:
                    visited[nxt] = ng
                    parent[nxt] = (cx, cy)
                    h = abs(target_y_or_x - (cy + 1)) if is_horizontal else abs(target_y_or_x - cx)
                    heapq.heappush(pq, (ng + h, ng, cx, cy + 1))
            if cx > 0 and v_walls[cy][cx - 1] == 0:
                nxt = (cx - 1, cy)
                if nxt not in visited or ng < visited[nxt]:
                    visited[nxt] = ng
                    parent[nxt] = (cx, cy)
                    h = abs(target_y_or_x - cy) if is_horizontal else abs(target_y_or_x - (cx - 1))
                    heapq.heappush(pq, (ng + h, ng, cx - 1, cy))
            if cx < width - 1 and v_walls[cy][cx] == 0:
                nxt = (cx + 1, cy)
                if nxt not in visited or ng < visited[nxt]:
                    visited[nxt] = ng
                    parent[nxt] = (cx, cy)
                    h = abs(target_y_or_x - cy) if is_horizontal else abs(target_y_or_x - (cx + 1))
                    heapq.heappush(pq, (ng + h, ng, cx + 1, cy))
        return None

    def all_valid_walls_placement(self):
        """
        Return a list of all valid wall placements for the current player.
        Uses path-caching: precomputes active shortest path edges for all players.
        Any candidate wall that does not intersect these active paths is guaranteed
        to leave a winning path open (O(1) instant approval). Full graph validation
        is only performed on the small fraction of walls that cross an active path.
        """
        if self.get_current_player().walls <= 0:
            return []

        path_edges = set()
        for player in self.board.players:
            path = self.get_shortest_path_nodes(player)
            if path is None:
                return []
            for i in range(len(path) - 1):
                p1 = path[i]
                p2 = path[i + 1]
                edge = ((min(p1[0], p2[0]), min(p1[1], p2[1])), (max(p1[0], p2[0]), max(p1[1], p2[1])))
                path_edges.add(edge)

        list_of_valid_walls = []
        board = self.board
        height_minus_1 = board.height - 1
        width_minus_1 = board.width - 1
        h_walls = board.horizontalWalls
        v_walls = board.verticalWalls

        # Iterate over all possible top-left corners for wall placements
        for y in range(height_minus_1):
            for x in range(width_minus_1):
                # --- Try placing a HORIZONTAL wall ---
                if h_walls[y][x] == 0 and h_walls[y][x + 1] == 0 and v_walls[y][x] % 2 == 0:
                    e1 = ((x, y), (x, y + 1))
                    e2 = ((x + 1, y), (x + 1, y + 1))
                    if e1 not in path_edges and e2 not in path_edges:
                        list_of_valid_walls.append((WallOrientation.HORIZONTAL, x, y))
                    else:
                        h_walls[y][x] = 1
                        h_walls[y][x + 1] = 2
                        if self.valid_placed_walls():
                            list_of_valid_walls.append((WallOrientation.HORIZONTAL, x, y))
                        h_walls[y][x] = 0
                        h_walls[y][x + 1] = 0

                # --- Try placing a VERTICAL wall ---
                if v_walls[y][x] == 0 and v_walls[y + 1][x] == 0 and h_walls[y][x] % 2 == 0:
                    e1 = ((x, y), (x + 1, y))
                    e2 = ((x, y + 1), (x + 1, y + 1))
                    if e1 not in path_edges and e2 not in path_edges:
                        list_of_valid_walls.append((WallOrientation.VERTICAL, x, y))
                    else:
                        v_walls[y][x] = 1
                        v_walls[y + 1][x] = 2
                        if self.valid_placed_walls():
                            list_of_valid_walls.append((WallOrientation.VERTICAL, x, y))
                        v_walls[y][x] = 0
                        v_walls[y + 1][x] = 0

        return list_of_valid_walls

    def print_all_valid_walls_placement(self):
        for i in self.all_valid_walls_placement():
            print(i)

    def valid_placed_walls(self):
        """
        A wall can not be placed so any player can not reach their winning position.
        Early exits immediately if any player cannot reach the goal.
        """
        for player in self.board.players:
            if self.shortest_path_to_win(player) == -1:
                return False
        return True
            
    def goal_for_player(self, player : Player) -> tuple[int, bool]:
        if player.playerID == Symbol.PLAYER_1:
            return (self.board.height - 1, True)
        elif player.playerID == Symbol.PLAYER_2:
            return (0, True)
        elif player.playerID == Symbol.PLAYER_3:
            return (0, False)
        elif player.playerID == Symbol.PLAYER_4:
            return (self.board.width - 1, False)
        else:
            print("Invalid player ID")
            raise RuntimeError("Invalid player ID")
            
    def shortest_path_to_win(self, player):
        """
        Returns the shortest number of moves to win for the given player. 
        If the player can not win, return -1.
        """
        if player.playerID == Symbol.PLAYER_1:
            return self.shorthest_path_finder(player.x, player.y, self.board.height - 1, True)
        elif player.playerID == Symbol.PLAYER_2:
            return self.shorthest_path_finder(player.x, player.y, 0, True)
        elif player.playerID == Symbol.PLAYER_3:
            return self.shorthest_path_finder(player.x, player.y, 0, False)
        elif player.playerID == Symbol.PLAYER_4:
            return self.shorthest_path_finder(player.x, player.y, self.board.width - 1, False)
        else:
            print("Invalid player ID")
            raise RuntimeError("Invalid player ID")

        
    def shorthest_path_finder(self, start_x, start_y, target_y_or_x, is_horizontal_target):
        """
        Helper function for shortest_path_to_win using A*.
        Finds the shortest path from (start_x, start_y) to any cell in the target row/column.
        Returns the length of the shortest path, or -1 if no path exists.
        """
        board = self.board
        height, width = board.height, board.width
        h_walls, v_walls = board.horizontalWalls, board.verticalWalls

        h_start = abs(target_y_or_x - start_y) if is_horizontal_target else abs(target_y_or_x - start_x)
        pq = [(h_start, 0, start_x, start_y)]
        visited = {(start_x, start_y): 0}

        while pq:
            _, g_cost, curr_x, curr_y = heapq.heappop(pq)

            if g_cost > visited[(curr_x, curr_y)]:
                continue

            if (curr_y == target_y_or_x) if is_horizontal_target else (curr_x == target_y_or_x):
                return g_cost

            new_g = g_cost + 1
            # Up
            if curr_y > 0 and h_walls[curr_y - 1][curr_x] == 0:
                nxt = (curr_x, curr_y - 1)
                if nxt not in visited or new_g < visited[nxt]:
                    visited[nxt] = new_g
                    h = abs(target_y_or_x - (curr_y - 1)) if is_horizontal_target else abs(target_y_or_x - curr_x)
                    heapq.heappush(pq, (new_g + h, new_g, curr_x, curr_y - 1))
            # Down
            if curr_y < height - 1 and h_walls[curr_y][curr_x] == 0:
                nxt = (curr_x, curr_y + 1)
                if nxt not in visited or new_g < visited[nxt]:
                    visited[nxt] = new_g
                    h = abs(target_y_or_x - (curr_y + 1)) if is_horizontal_target else abs(target_y_or_x - curr_x)
                    heapq.heappush(pq, (new_g + h, new_g, curr_x, curr_y + 1))
            # Left
            if curr_x > 0 and v_walls[curr_y][curr_x - 1] == 0:
                nxt = (curr_x - 1, curr_y)
                if nxt not in visited or new_g < visited[nxt]:
                    visited[nxt] = new_g
                    h = abs(target_y_or_x - curr_y) if is_horizontal_target else abs(target_y_or_x - (curr_x - 1))
                    heapq.heappush(pq, (new_g + h, new_g, curr_x - 1, curr_y))
            # Right
            if curr_x < width - 1 and v_walls[curr_y][curr_x] == 0:
                nxt = (curr_x + 1, curr_y)
                if nxt not in visited or new_g < visited[nxt]:
                    visited[nxt] = new_g
                    h = abs(target_y_or_x - curr_y) if is_horizontal_target else abs(target_y_or_x - (curr_x + 1))
                    heapq.heappush(pq, (new_g + h, new_g, curr_x + 1, curr_y))

        return -1
    
    def shortest_path_to_win_next_move_array(self, player) -> list[Direction]:
        """
        This function return an array of moves that follows the shortest path to the goal.
        """
        shortest_path = self.shortest_path_to_win(player)
        if shortest_path == -1:
            return []
        
        orginal_x = player.x
        orginal_y = player.y
        
        shortest_moves = []
        shortest_path_lenght = shortest_path

        while len(shortest_moves) == 0:
            for direction in self.valid_moves():
                if self.move_player(direction):
                    new_lenght = self.shortest_path_to_win(player)
                    if new_lenght == -1:
                        raise RuntimeError("Logic error in function(shortest_path_to_win_next_move_array): Shouldn't be possible!")
                    player.x = orginal_x
                    player.y = orginal_y
                    if new_lenght < shortest_path_lenght:
                        shortest_moves.append(direction)

            shortest_path_lenght += 1
                    
        
        player.x = orginal_x
        player.y = orginal_y
        return shortest_moves
    
    def shortest_path_to_win_next_move(self, player) -> Direction | None:
        """
        This function return the next move following the shortest path to win.
        """
        shortest_path = self.shortest_path_to_win(player)
        if shortest_path == -1:
            return None
        
        orginal_x = player.x
        orginal_y = player.y
        
        shortest_move = None
        shortest_path_lenght = shortest_path

        for direction in self.valid_moves():
            player.x = orginal_x
            player.y = orginal_y
            if self.move_player(direction):
                new_lenght = self.shortest_path_to_win(player)
                if new_lenght < shortest_path_lenght:
                    player.x = orginal_x
                    player.y = orginal_y
                    shortest_move = direction
                    shortest_path_lenght = new_lenght
                    
        
        player.x = orginal_x
        player.y = orginal_y
        return shortest_move
        
        
    def player_has_won(self):
        """
        If the player has reach the other side they have won!
        """ 
        player = self.get_current_player()

        if player.playerID == Symbol.PLAYER_1 and player.y == self.board.height - 1:
            return True
        elif player.playerID == Symbol.PLAYER_2 and player.y == 0:
            return True
        elif player.playerID == Symbol.PLAYER_3 and player.x == self.board.width - 1:
            return True
        elif player.playerID == Symbol.PLAYER_4 and player.x == 0:
            return True
        return False
    
    def get_winner_ai_coef(self) -> dict[Symbol, float]:
        """
        Returns a list of tuples that containes the player and their multiplier for the value for the AI to train on.
        """
        list_of_players = {}

        for player in self.board.players:
            if player.playerID == Symbol.PLAYER_1 and player.y == self.board.height - 1:
                wall_score = max(0.3, 1 - player.walls / self.board.totalWalls)
                turn_score = max(0, min(0.4, 1 - self.turn_count / 50))

                list_of_players[player.playerID.value] = min(0, max(0.6, wall_score - turn_score))
            elif player.playerID == Symbol.PLAYER_2 and player.y == 0:
                wall_score = max(0.3, 1 - player.walls / self.board.totalWalls)
                turn_score = max(0, min(0.4, 1 - self.turn_count / 50))

                list_of_players[player.playerID.value] = min(0, max(0.6, wall_score - turn_score))
            elif player.playerID == Symbol.PLAYER_3 and player.x == self.board.width - 1:
                wall_score = max(0.3, 1 - player.walls / self.board.totalWalls)
                turn_score = max(0, min(0.4, 1 - self.turn_count / 50))

                list_of_players[player.playerID.value] = min(0, max(0.6, wall_score - turn_score))
            elif player.playerID == Symbol.PLAYER_4 and player.x == 0:
                wall_score = max(0.3, 1 - player.walls / self.board.totalWalls)
                turn_score = max(0, min(0.4, 1 - self.turn_count / 50))

                list_of_players[player.playerID.value] = min(0, max(0.6, wall_score - turn_score))
            else:
                if self.get_winner() == player:
                    wall_score = min(0.4, 1 - player.walls / self.board.totalWalls)
                    dist_score = max(0.4, self.shortest_path_to_win(player) / 15)

                    list_of_players[player.playerID.value] = min(0.6, max(0.1, dist_score - wall_score)) 
                else:
                    wall_score = max(0.4, player.walls / self.board.totalWalls) # Good
                    dist_score = max(0.4, self.shortest_path_to_win(player) / 15) # Bad
                    turn_score = min(0.4, self.turn_count / 75) # Good

                    list_of_players[player.playerID.value] = min(1, max(0.1, 1 - wall_score + dist_score - turn_score))
        
        return list_of_players
    


    def get_winner(self, verbose = False):
        """
        Determines the winner of the game.
        Returns the winning player object or None if there is no winner yet.
        If the game ended due to the turn limit, the player closest to their goal wins.
        """
        # Check if a player has reached their goal
        for player in self.board.players:
            if (player.playerID == Symbol.PLAYER_1 and (player.y == self.board.height - 1 or 
            (any(p.x == player.x and p.y == player.y+1 for p in self.board.players) and self.board.horizontalWalls[player.y][player.x] == 0 and player.y == self.board.height - 2))):
                return player
            elif (player.playerID == Symbol.PLAYER_2 and (player.y == 0 or 
                  (any(p.x == player.x and p.y == player.y-1 for p in self.board.players) and self.board.horizontalWalls[player.y-1][player.x] == 0 and player.y == 1))):
                return player
            elif (player.playerID == Symbol.PLAYER_3 and (player.x == self.board.width - 1 or 
                  (any(p.x == player.x+1 and p.y == player.y for p in self.board.players) and self.board.verticalWalls[player.y][player.x] == 0 and player.x == self.board.width - 2))):
                return player
            elif (player.playerID == Symbol.PLAYER_4 and (player.x == 0 or 
                  (any(p.x == player.x-1 and p.y == player.y for p in self.board.players) and self.board.verticalWalls[player.y][player.x-1] == 0 and player.x == 1))):
                return player

        # If no one has won and the turn limit is reached, determine winner by distance
        if self.turn_count >= self.max_turns:
            if verbose:
                print("Game ended due to turn limit.")
            if len(self.board.players) == 2:
                p1, p2 = self.board.players[0], self.board.players[1]
                d1 = self.shortest_path_to_win(p1)
                d2 = self.shortest_path_to_win(p2)
                if d1 < d2:
                    return p1
                elif d2 < d1:
                    return p2
                else:
                    return None  # Pure tie
            else:
                shortest_distances = [(self.shortest_path_to_win(p), p) for p in self.board.players]
                min_dist, winner = min(shortest_distances, key=lambda item: item[0])
                return winner

        return None # Game is not over
    
    def nr_walls_left(self):
        return sum([player.walls for player in self.board.players])
    
    
    def get_winner_MCTS(self, verbose = False):
        """
        get_winner_MCTS is a optimize solution to stop simulation if we can determine who will win if no player has any walls left
        """
        nr_walls = self.nr_walls_left()
        if nr_walls == 0:
            curr_p = self.get_current_player()
            opp_p = [p for p in self.board.players if p.playerID != curr_p.playerID][0]
            d_curr = self.shortest_path_to_win(curr_p)
            d_opp = self.shortest_path_to_win(opp_p)
            if d_curr <= d_opp:
                return curr_p
            else:
                return opp_p

        elif nr_walls == self.get_current_player().walls:
            curr_p = self.get_current_player()
            opp_p = [p for p in self.board.players if p.playerID != curr_p.playerID][0]
            d_curr = self.shortest_path_to_win(curr_p)
            d_opp = self.shortest_path_to_win(opp_p)
            if d_curr <= d_opp:
                return curr_p

        return self.get_winner(verbose)
        
    def game_over(self):
        return self.get_winner() is not None or self.turn_count >= self.max_turns
    
    def get_value_and_terminated(self):
        # 1. Physical goal reach
        for player in self.board.players:
            if (player.playerID == Symbol.PLAYER_1 and (player.y == self.board.height - 1 or 
                (any(p.x == player.x and p.y == player.y+1 for p in self.board.players) and self.board.horizontalWalls[player.y][player.x] == 0 and player.y == self.board.height - 2))):
                return (1.0 if player.playerID == self.get_current_player().playerID else 0.0), True
            elif (player.playerID == Symbol.PLAYER_2 and (player.y == 0 or 
                  (any(p.x == player.x and p.y == player.y-1 for p in self.board.players) and self.board.horizontalWalls[player.y-1][player.x] == 0 and player.y == 1))):
                return (1.0 if player.playerID == self.get_current_player().playerID else 0.0), True

        # 2. No walls left race
        if self.nr_walls_left() == 0:
            curr_p = self.get_current_player()
            opp_p = [p for p in self.board.players if p.playerID != curr_p.playerID][0]
            d_curr = self.shortest_path_to_win(curr_p)
            d_opp = self.shortest_path_to_win(opp_p)
            if d_curr <= d_opp:
                return 1.0, True
            else:
                return 0.0, True

        # 3. Turn limit / timeout (graded distance advantage)
        if self.turn_count >= self.max_turns:
            curr_p = self.get_current_player()
            opp_p = [p for p in self.board.players if p.playerID != curr_p.playerID][0]
            d_curr = self.shortest_path_to_win(curr_p)
            d_opp = self.shortest_path_to_win(opp_p)
            tot = d_curr + d_opp
            if tot > 0:
                margin = (d_opp - d_curr) / tot
                value = 0.5 + 0.4 * margin
            else:
                value = 0.5
            return value, True

        return 0.0, False
    
    def reset_game(self):
        """
        Reset the game to its initial state.
        """
        self.board = Board(self.board.width, self.board.height, self.board.totalWalls, self.board.nrPlayers)
        self.currentPlayerIndex = 0

    def change_perspective(self):
        """
        Returns the board rotated so the other player sees it self as player 1
        """
        new_game = self.clone()
        if self.get_current_player().playerID != Symbol.PLAYER_1:
            new_game.board.rotate()
            new_game.turn_count = self.turn_count
            # CRITICAL FIX: After rotating the board, the game logic still thinks 
            # the active player is PLAYER_2 (whose target is y=0). Since we rotated them 
            # to y=0, the game falsely thinks they have already won! We must swap their 
            # IDs so the game engine treats the active player as PLAYER_1 (target y=8).
            new_game.board.players[0].playerID = Symbol.PLAYER_2
            new_game.board.players[1].playerID = Symbol.PLAYER_1
            
        return new_game
    
    def get_opponent_value(self, value):
        return value * (1 if self.get_current_player().playerID == Symbol.PLAYER_1 else -1)
    
    def is_opponent(self):
        return self.get_current_player().playerID != Symbol.PLAYER_1
    

def test_change_perspective_and_change_perspective_action():
    # Test for Player 1 (no rotation)
    game = Game(9, 9, 20, 2)
    game_cloned = game.change_perspective()   # no rotation for player 1
    action = game.get_valid_moves()[67]        # pick a wall action
    print((WallOrientation.HORIZONTAL, 8, 0) in game.get_valid_moves())
    return
    game.player_action(action)
    game_cloned.player_action(game_cloned.change_perspectiv_for_action(action))
    p1_result = (game.board.horizontalWalls == game_cloned.board.horizontalWalls and
                    game.board.verticalWalls == game_cloned.board.verticalWalls)
    print(f"Player 1 perspective test: {p1_result}")        

    # Test for Player 2 (WITH rotation)
    game2 = Game(9, 9, 20, 2)
    game2.next_turn()                          # advance to player 2's turn
    game2_cloned = game2.change_perspective()  # rotated forplayer 2
    action2 = game2.get_valid_moves()[67]
    game2.player_action(action2)
    game2_cloned.player_action(game2_cloned.change_perspectiv_for_action(action2))
    p2_result = (game2.board.horizontalWalls == game2_cloned.board.horizontalWalls and
                    game2.board.verticalWalls == game2_cloned.board.verticalWalls)
    print(f"Player 2 perspective test: {p2_result}")


    # Rotate for Player 1
    game = game.change_perspective()
    game_cloned = game_cloned.change_perspective()
    p1_result = (game.board.horizontalWalls == game_cloned.board.horizontalWalls and
                    game.board.verticalWalls == game_cloned.board.verticalWalls)
    print(f"Player 1 perspective test: {p1_result}")        

    # Rotate for Player 2
    game2 = game2.change_perspective()
    game2_cloned.next_turn()
    game2_cloned = game2_cloned.change_perspective()
    p2_result = (game2.board.horizontalWalls == game2_cloned.board.horizontalWalls and
                    game2.board.verticalWalls == game2_cloned.board.verticalWalls)
    print(f"Player 2 perspective test: {p2_result}")
    print(action)

if __name__ == "__main__":
    test_change_perspective_and_change_perspective_action()

    pass
    game = Game(9, 9, 20, 2)

    while True:

        game.display_board()
        print(f"Current player: {game.get_current_player().playerID.value}")
        moveOrPlace = input("Do you want to move or place a wall? (m/p): ").strip().lower()
        if moveOrPlace == 'm':
            game.print_valid_moves()
            direction = input("Enter direction (up/down/left/right/jump up/jump down/jump left/jump right/jump up left/jump up right/jump down left/jump down right): ").strip().lower()
            if direction == 'up' or direction == 'u':
                direction = Direction.UP
            elif direction == 'down' or direction == 'd':
                direction = Direction.DOWN
            elif direction == 'left' or direction == 'l':
                direction = Direction.LEFT
            elif direction == 'right' or direction == 'r':
                direction = Direction.RIGHT
            elif direction == 'jump up' or direction == 'ju':
                direction = Direction.JUMP_UP
            elif direction == 'jump down' or direction == 'jd':
                direction = Direction.JUMP_DOWN
            elif direction == 'jump left' or direction == 'jl':
                direction = Direction.JUMP_LEFT
            elif direction == 'jump right' or direction == 'jr':
                direction = Direction.JUMP_RIGHT
            elif direction == 'jump up left' or direction == 'jul':
                direction = Direction.JUMP_UP_LEFT
            elif direction == 'jump up right' or direction == 'jur':
                direction = Direction.JUMP_UP_RIGHT
            elif direction == 'jump down left' or direction == 'jdl':
                direction = Direction.JUMP_DOWN_LEFT
            elif direction == 'jump down right' or direction == 'jdr':
                direction = Direction.JUMP_DOWN_RIGHT
            else:
                print("Invalid direction. Please try again.")
                continue

            if game.move_player(direction):
                print(f"Moved player {game.get_current_player().playerID.value} in direction {direction.name}.")
                if game.player_has_won():
                    print(f"Player {game.get_current_player().playerID.value} has won!")
                    break
            else:
                print("Failed to move player. Please try again.")
                continue
        elif moveOrPlace == 'p':
            # I want to be able to write 1a or 1A. It need to be able to handle all board sizes. 
            # So it could be 10X which will be 3 characters long.
            posXY = input("Enter position to place wall (e.g., 1A for row 1, column A): ").strip().upper()
            # split between number and letter. Find the first digit and the letter
            row = ''
            col = ''
            for char in posXY:
                if char.isdigit():
                    row += char
                else:
                    col = char
                    break
            if not row or not col:
                print("Invalid position format. Please use the format '1A' or '2B'.")
                continue
            row = int(row) - 1  # Convert to 0-based index
            col = ord(col) - ord('A')  # Convert letter to 0-based index
            orientation = input("Enter wall orientation (horizontal/vertical): ").strip().lower()
            if orientation == 'horizontal' or orientation == 'h':
                if game.place_wall(col, row, WallOrientation.HORIZONTAL):
                    print(f"Placed horizontal wall at ({row + 1}, {col + 1}).")
                else:
                    print("Failed to place wall.")
                    continue
            elif orientation == 'vertical' or orientation == 'v':
                if game.place_wall(col, row, WallOrientation.VERTICAL):
                    print(f"Placed vertical wall at ({row + 1}, {col + 1}).")
                else:
                    print("Failed to place wall.")
                    continue
            else:
                print("Invalid wall orientation. Please enter 'horizontal' or 'vertical'.")
                continue

        elif moveOrPlace == 'q':
            break
        
        elif moveOrPlace == 'r':
            game.reset_game()
            print("Game reset.")
            continue        
        else:
            print("Invalid option. Please enter 'm' to move or 'p' to place a wall.")
            continue

        game.next_turn()

