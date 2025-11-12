from collections import deque
from board import Board
from boardTypes import Symbol, Direction, WallOrientation
from player import Player

class Game:
    """
        Game class that contains the board and players.
    """
    def __init__(self, width, height, walls, nrPlayers, max_turns=100):
        self.board = Board(width, height, walls, nrPlayers)
        self.currentPlayerIndex = 0
        self.turn_count = 0
        self.max_turns = max_turns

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

    def move_player(self, direction):
        """
        Move the current player in the specified direction.
        Direction can be UP, DOWN, LEFT, RIGHT. Check if the move is valid before moving.
        For example, check if the move does not hit a wall or go out of bounds.
        If another player is in the way, you can jump over them and if it is a wall behind them, 
        the player can not jump over the wall. The player will have to choose another jump direction.
        This will have to check if their is no wall in the way and if the player can jump over the other player.
        """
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
               not any(self.board.horizontalWalls[player.y - 2][player.x] == 1 or \
                       (p.x == player.x and p.y == player.y - 2) for p in self.board.players):
                player.y -= 2
                return True
        elif direction == Direction.JUMP_DOWN:
            # Check if there is a player below and no wall in the way
            if player.y < self.board.height - 2 and self.board.horizontalWalls[player.y][player.x] == 0 and \
               any(p.x == player.x and p.y == player.y + 1 for p in self.board.players) and \
               not any(self.board.horizontalWalls[player.y + 1][player.x] == 1 or \
                       (p.x == player.x and p.y == player.y + 2) for p in self.board.players):
                player.y += 2
                return True
        elif direction == Direction.JUMP_LEFT:
            # Check if there is a player to the left and no wall in the way
            if player.x > 1 and self.board.verticalWalls[player.y][player.x - 1] == 0 and \
               any(p.x == player.x - 1 and p.y == player.y for p in self.board.players) and \
               not any(self.board.verticalWalls[player.y][player.x - 2] == 1 or \
                       (p.x == player.x - 2 and p.y == player.y) for p in self.board.players):
                player.x -= 2
                return True
        elif direction == Direction.JUMP_RIGHT:
            # Check if there is a player to the right and no wall in the way
            if player.x < self.board.width - 2 and self.board.verticalWalls[player.y][player.x] == 0 and \
               any(p.x == player.x + 1 and p.y == player.y for p in self.board.players) and \
               not any(self.board.verticalWalls[player.y][player.x + 1] == 1 or \
                       (p.x == player.x + 2 and p.y == player.y) for p in self.board.players):
                player.x += 2
                return True
        elif direction == Direction.JUMP_UP_LEFT:
            # Check if there is a player above and to the left and no wall in the way. It has to be a wall behind the player 
            # we jump over.
            # Case 1: Jump over player above, then move left
            # Requires a wall behind the player at (x, y-1)
            jump_over_up = (player.y > 1 and
                            any(p.x == player.x and p.y == player.y - 1 for p in self.board.players) and
                            self.board.horizontalWalls[player.y - 2][player.x] == 1 and # Wall behind jumped player
                            self.board.horizontalWalls[player.y - 1][player.x] == 0 and # No wall between current and jumped player
                            self.board.verticalWalls[player.y - 1][player.x - 1] == 0 and # No wall to the left of destination
                            not any(p.x == player.x - 1 and p.y == player.y - 1 for p in self.board.players))

            # Case 2: Jump over player to the left, then move up
            # Requires a wall behind the player at (x-1, y)
            jump_over_left = (player.x > 1 and
                              any(p.x == player.x - 1 and p.y == player.y for p in self.board.players) and
                              self.board.verticalWalls[player.y][player.x - 2] == 1 and # Wall behind jumped player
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
            jump_over_up = (player.y > 1 and
                            any(p.x == player.x and p.y == player.y - 1 for p in self.board.players) and
                            self.board.horizontalWalls[player.y - 2][player.x] == 1 and
                            self.board.horizontalWalls[player.y - 1][player.x] == 0 and
                            self.board.verticalWalls[player.y - 1][player.x] == 0 and
                            not any(p.x == player.x + 1 and p.y == player.y - 1 for p in self.board.players))

            jump_over_right = (player.x < self.board.width - 2 and
                               any(p.x == player.x + 1 and p.y == player.y for p in self.board.players) and
                               self.board.verticalWalls[player.y][player.x + 1] == 1 and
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
            jump_over_down = (player.y < self.board.height - 2 and
                              any(p.x == player.x and p.y == player.y + 1 for p in self.board.players) and
                              self.board.horizontalWalls[player.y + 1][player.x] == 1 and
                              self.board.horizontalWalls[player.y][player.x] == 0 and
                              self.board.verticalWalls[player.y + 1][player.x - 1] == 0 and
                              not any(p.x == player.x - 1 and p.y == player.y + 1 for p in self.board.players))

            jump_over_left = (player.x > 1 and
                              any(p.x == player.x - 1 and p.y == player.y for p in self.board.players) and
                              self.board.verticalWalls[player.y][player.x - 2] == 1 and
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
            jump_over_down = (player.y < self.board.height - 2 and
                              any(p.x == player.x and p.y == player.y + 1 for p in self.board.players) and
                              self.board.horizontalWalls[player.y + 1][player.x] == 1 and
                              self.board.horizontalWalls[player.y][player.x] == 0 and
                              self.board.verticalWalls[player.y + 1][player.x] == 0 and
                              not any(p.x == player.x + 1 and p.y == player.y + 1 for p in self.board.players))

            jump_over_right = (player.x < self.board.width - 2 and
                               any(p.x == player.x + 1 and p.y == player.y for p in self.board.players) and
                               self.board.verticalWalls[player.y][player.x + 1] == 1 and
                               self.board.verticalWalls[player.y][player.x] == 0 and
                               self.board.horizontalWalls[player.y][player.x + 1] == 0 and
                               not any(p.x == player.x + 1 and p.y == player.y + 1 for p in self.board.players))

            if player.y < self.board.height - 1 and player.x < self.board.width - 1 and (jump_over_down or jump_over_right):
                player.y += 1
                player.x += 1
                return True
            
        return False
        
        

    def valid_moves(self):
        """
        Return a list of valid moves for the current player.
        """
        player = self.get_current_player()
        x = player.x
        y = player.y
        valid_moves = []
        for direction in Direction:
            player.x = x
            player.y = y
            if self.move_player(direction):
                valid_moves.append(direction)

        player.x = x
        player.y = y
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
                    wall = Symbol.WALL.value if self.board.verticalWalls[y][x] == 1 else '|'
                    row += wall
            print(row)
            if y < self.board.height - 1:
                horizontal_row = '   '
                for x in range(self.board.width):
                    horizontal_row += Symbol.WALL.value*3 if self.board.horizontalWalls[y][x] == 1 else '---'
                    if x < self.board.width - 1:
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
            if self.board.horizontalWalls[y][x] == 1 or self.board.horizontalWalls[y][x + 1] == 1:
                if __name__ == "__main__":
                    print("Wall already exists at this position.")
                #print("Wall already exists at this position.")
                return False
            self.board.horizontalWalls[y][x] = 1
            self.board.horizontalWalls[y][x + 1] = 1
            if not self.valid_placed_walls():
                self.board.horizontalWalls[y][x] = 0
                self.board.horizontalWalls[y][x + 1] = 0
                return False
        elif orientation == WallOrientation.VERTICAL:
            if x < 0 or x >= self.board.width-1 or y < 0 or y >= self.board.height - 1:
                #print("Wall position out of bounds.")
                return False
            if self.board.verticalWalls[y][x] == 1 or self.board.verticalWalls[y + 1][x] == 1:
                #print("Wall already exists at this position.")
                return False
            self.board.verticalWalls[y][x] = 1
            self.board.verticalWalls[y + 1][x] = 1
            if not self.valid_placed_walls():
                self.board.horizontalWalls[y][x] = 0
                self.board.horizontalWalls[y][x + 1] = 0
                return False
        else:
            print("Invalid wall orientation.")
            return False
        
        self.get_current_player().walls -= 1
        return True
    
    def all_valid_walls_placement(self):
        """
        Return a list of all valid wall placements for the current player.
        """
        list_of_valid_walls = [] # Should append "HORIZONTAL 1A" if it can be placed their
        for x in range(self.board.width):
            for y in range(self.board.height):
                for orientation in WallOrientation:
                    if self.place_wall(x, y, orientation):
                        list_of_valid_walls.append((orientation, x, y))
                        # removed the placed wall
                        if orientation == WallOrientation.HORIZONTAL:
                            self.board.horizontalWalls[y][x] = 0
                            self.board.horizontalWalls[y][x + 1] = 0
                            self.get_current_player().walls += 1
                        elif orientation == WallOrientation.VERTICAL:
                            self.board.verticalWalls[y][x] = 0
                            self.board.verticalWalls[y + 1][x] = 0
                            self.get_current_player().walls += 1
        return list_of_valid_walls
    
    def print_all_valid_walls_placement(self):
        for i in self.all_valid_walls_placement():
            print(i)
    
    def valid_placed_walls(self):
        """
        A wall can not be placed so any player can not reach their winning position. 
        With other words the orher side!
        """
        players_that_can_win = []
        for player in self.board.players:
            players_that_can_win.append(self.shortest_path_to_win(player))

        if -1 in players_that_can_win:
            return False
        else:
            return True
            
            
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
            return -1
        
    def shorthest_path_finder(self, start_x, start_y, target_y_or_x, is_horizontal_target):
        """
        Helper function for shortest_path_to_win using BFS.
        Finds the shortest path from (start_x, start_y) to any cell in the target row/column.
        Returns the length of the shortest path, or -1 if no path exists.
        """
        queue = deque([(start_x, start_y, 0)])  # (x, y, distance)
        visited = set([(start_x, start_y)])

        while queue:
            curr_x, curr_y, dist = queue.popleft()

            if is_horizontal_target: # Target is a row (y-coordinate)
                if curr_y == target_y_or_x:
                    return dist
            else: # Target is a column (x-coordinate)
                if curr_x == target_y_or_x:
                    return dist

            # Explore neighbors (up, down, left, right)
            # This logic needs to mirror `move_player`'s basic moves, but without player collision checks
            # and considering walls.
            
            # Up
            if curr_y > 0 and self.board.horizontalWalls[curr_y - 1][curr_x] == 0 and (curr_x, curr_y - 1) not in visited:
                visited.add((curr_x, curr_y - 1))
                queue.append((curr_x, curr_y - 1, dist + 1))
            # Down
            if curr_y < self.board.height - 1 and self.board.horizontalWalls[curr_y][curr_x] == 0 and (curr_x, curr_y + 1) not in visited:
                visited.add((curr_x, curr_y + 1))
                queue.append((curr_x, curr_y + 1, dist + 1))
            # Left
            if curr_x > 0 and self.board.verticalWalls[curr_y][curr_x - 1] == 0 and (curr_x - 1, curr_y) not in visited:
                visited.add((curr_x - 1, curr_y))
                queue.append((curr_x - 1, curr_y, dist + 1))
            # Right
            if curr_x < self.board.width - 1 and self.board.verticalWalls[curr_y][curr_x] == 0 and (curr_x + 1, curr_y) not in visited:
                visited.add((curr_x + 1, curr_y))
                queue.append((curr_x + 1, curr_y, dist + 1))
        return -1
        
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

    def get_winner(self):
        """
        Determines the winner of the game.
        Returns the winning player object or None if there is no winner yet.
        If the game ended due to the turn limit, the player closest to their goal wins.
        """
        # Check if a player has reached their goal
        for player in self.board.players:
            if player.playerID == Symbol.PLAYER_1 and player.y == self.board.height - 1:
                return player
            elif player.playerID == Symbol.PLAYER_2 and player.y == 0:
                return player
            elif player.playerID == Symbol.PLAYER_3 and player.x == self.board.width - 1:
                return player
            elif player.playerID == Symbol.PLAYER_4 and player.x == 0:
                return player

        # If no one has won and the turn limit is reached, determine winner by distance
        if self.turn_count >= self.max_turns:
            shortest_distances = [self.shortest_path_to_win(p) for p in self.board.players]
            
            # Filter out players who can't win (path = -1)
            valid_distances = [(dist, p) for dist, p in zip(shortest_distances, self.board.players) if dist != -1]

            if not valid_distances:
                return None # No player has a valid path to the end

            # Find the minimum distance among valid players
            min_dist, winner = min(valid_distances, key=lambda item: item[0])
            return winner

        return None # Game is not over

    def game_over(self):
        return self.get_winner() is not None or self.turn_count >= self.max_turns
    
    def reset_game(self):
        """
        Reset the game to its initial state.
        """
        self.board = Board(self.board.width, self.board.height, self.board.totalWalls, self.board.nrPlayers)
        self.currentPlayerIndex = 0
    
if __name__ == "__main__":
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
        else:
            print("Invalid option. Please enter 'm' to move or 'p' to place a wall.")
            continue

        game.next_turn()

        
