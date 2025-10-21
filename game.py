from board import Board
from boardTypes import Symbol, Direction, WallOrientation

class Game:
    """
        Game class that contains the board and players.
    """
    def __init__(self, width, height, walls, nrPlayers):
        self.board = Board(width, height, walls, nrPlayers)
        self.currentPlayerIndex = 0

    def get_current_player(self):
        return self.board.players[self.currentPlayerIndex]

    def next_turn(self):
        self.currentPlayerIndex = (self.currentPlayerIndex + 1) % self.board.nrPlayers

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
            if player.y > 0 and player.x > 0 and (
                (self.board.horizontalWalls[player.y - 1][player.x] == 0 and \
                 self.board.verticalWalls[player.y][player.x - 1] == 0 and \
                 self.board.horizontalWalls[player.y - 2][player.x] == 1 and \
                 any(p.x == player.x and p.y == player.y - 1 for p in self.board.players) and \
                 not any(p.x == player.x - 1 and p.y == player.y - 1 for p in self.board.players))
                or
                (self.board.horizontalWalls[player.y][player.x - 1] == 0 and
                 self.board.verticalWalls[player.y][player.x] == 0 and
                 self.board.verticalWalls[player.y][player.x - 1] == 1 and
                 any(p.x == player.x - 1 and p.y == player.y for p in self.board.players) and
                 not any(p.x == player.x - 1 and p.y == player.y - 1 for p in self.board.players))
            ):
                player.y -= 1
                player.x -= 1
                return True
        elif direction == Direction.JUMP_UP_RIGHT:
            # Check if there is a player above and to the right and no wall in the way. It has to be a wall behind the player 
            # we jump over. TODO not working yet
            if player.y > 0 and player.x < self.board.width - 1 and (
                (self.board.horizontalWalls[player.y - 1][player.x] == 0 and
                 self.board.verticalWalls[player.y][player.x-1] == 0 and
                 self.board.horizontalWalls[player.y - 2][player.x] == 1 == 1 and
                 any(p.x == player.x and p.y == player.y - 1 for p in self.board.players) and
                 not any(p.x == player.x + 1 and p.y == player.y - 1 for p in self.board.players))
                or
                (self.board.horizontalWalls[player.y][player.x + 1] == 0 and
                 self.board.verticalWalls[player.y][player.x + 1] == 0 and
                 self.board.verticalWalls[player.y][player.x + 1] == 1 and
                 any(p.x == player.x + 1 and p.y == player.y for p in self.board.players) and
                 not any(p.x == player.x + 1 and p.y == player.y - 1 for p in self.board.players))
            ):
                player.y -= 1
                player.x += 1
                return True
        elif direction == Direction.JUMP_DOWN_LEFT:
            # Check if there is a player below and to the left and no wall in the way. It has to be a wall behind the player 
            # we jump over.
            if player.y < self.board.height - 1 and player.x > 0 and (
                (self.board.horizontalWalls[player.y][player.x] == 0 and
                 self.board.verticalWalls[player.y + 1][player.x - 1] == 0 and
                 self.board.horizontalWalls[player.y + 1][player.x - 1] == 1 and
                 any(p.x == player.x and p.y == player.y + 1 for p in self.board.players) and
                 not any(p.x == player.x - 1 and p.y == player.y + 1 for p in self.board.players))
                or
                (self.board.horizontalWalls[player.y][player.x - 1] == 0 and
                 self.board.verticalWalls[player.y][player.x - 1] == 0 and
                 self.board.verticalWalls[player.y][player.x - 1] == 1 and
                 any(p.x == player.x - 1 and p.y == player.y for p in self.board.players) and
                 not any(p.x == player.x - 1 and p.y == player.y + 1 for p in self.board.players))
            ):
                player.y += 1
                player.x -= 1
                return True
        elif direction == Direction.JUMP_DOWN_RIGHT:
            # Check if there is a player below and to the right and no wall in the way. It has to be a wall behind the player 
            # we jump over.
            if player.y < self.board.height - 1 and player.x < self.board.width - 1 and \
              (self.board.horizontalWalls[player.y][player.x] == 0 and \
               self.board.verticalWalls[player.y+1][player.x] == 0 and \
               self.board.horizontalWalls[player.y+1][player.x] == 1 and \
               any(p.x == player.x and p.y == player.y + 1 for p in self.board.players) and \
               not any(p.x == player.x + 1 and p.y == player.y + 1 for p in self.board.players)) or \
              (self.board.horizontalWalls[player.y][player.x + 1] == 0 and \
               self.board.verticalWalls[player.y][player.x] == 0 and \
               self.board.verticalWalls[player.y][player.x + 1] == 1 and \
               any(p.x == player.x + 1 and p.y == player.y for p in self.board.players) and \
               not any(p.x == player.x + 1 and p.y == player.y + 1 for p in self.board.players)):
                player.y += 1
                player.x += 1
                return True
        else:
            print("Invalid direction. Please try again.")
            return False
        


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
            if x < 0 or x >= self.board.width - 1 or y < 0 or y >= self.board.height:
                print("Wall position out of bounds.")
                return False
            if self.board.horizontalWalls[y][x] == 1 or self.board.horizontalWalls[y][x + 1] == 1:
                print("Wall already exists at this position.")
                return False
            self.board.horizontalWalls[y][x] = 1
            self.board.horizontalWalls[y][x + 1] = 1
        elif orientation == WallOrientation.VERTICAL:
            if x < 0 or x >= self.board.width or y < 0 or y >= self.board.height - 1:
                print("Wall position out of bounds.")
                return False
            if self.board.verticalWalls[y][x] == 1 or self.board.verticalWalls[y + 1][x] == 1:
                print("Wall already exists at this position.")
                return False
            self.board.verticalWalls[y][x] = 1
            self.board.verticalWalls[y + 1][x] = 1
        else:
            print("Invalid wall orientation.")
            return False
        
        self.get_current_player().walls -= 1
        return True

        

    def game_over(self):
        # Implement game over logic
        return False
    
    def reset_game(self):
        """
        Reset the game to its initial state.
        """
        self.board = Board(self.board.width, self.board.height, self.board.totalWalls, self.board.nrPlayers)
        self.currentPlayerIndex = 0

                    
    

game = Game(9, 9, 20, 2)


while not game.game_over():

    game.display_board()
    print(f"Current player: {game.get_current_player().playerID.value}")
    moveOrPlace = input("Do you want to move or place a wall? (m/p): ").strip().lower()
    if moveOrPlace == 'm':
        direction = input("Enter direction (up/down/left/right/jump up/jump down/jump left/jump right/jump up left/jump up right/jump down left/jump down right): ").strip().lower()
        if direction == 'up' or direction == 'w':
            direction = Direction.UP
        elif direction == 'down' or direction == 's':
            direction = Direction.DOWN
        elif direction == 'left' or direction == 'a':
            direction = Direction.LEFT
        elif direction == 'right' or direction == 'd':
            direction = Direction.RIGHT
        elif direction == 'jump up' or direction == 'jw':
            direction = Direction.JUMP_UP
        elif direction == 'jump down' or direction == 'js':
            direction = Direction.JUMP_DOWN
        elif direction == 'jump left' or direction == 'ja':
            direction = Direction.JUMP_LEFT
        elif direction == 'jump right' or direction == 'jd':
            direction = Direction.JUMP_RIGHT
        elif direction == 'jump up left' or direction == 'jwl':
            direction = Direction.JUMP_UP_LEFT
        elif direction == 'jump up right' or direction == 'jwr':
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
        if orientation == 'horizontal' or orientation == 'd':
            if game.place_wall(col, row, WallOrientation.HORIZONTAL):
                print(f"Placed horizontal wall at ({row + 1}, {col + 1}).")
            else:
                print("Failed to place wall.")
                continue
        elif orientation == 'vertical' or orientation == 'w':
            if game.place_wall(col, row, WallOrientation.VERTICAL):
                print(f"Placed vertical wall at ({row + 1}, {col + 1}).")
            else:
                print("Failed to place wall.")
                continue
    else:
        print("Invalid option. Please enter 'm' to move or 'p' to place a wall.")
        continue

    game.next_turn()


        

        




