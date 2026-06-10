from .player import Player
from .boardTypes import Symbol, Direction


class Board:
    """
        Board with walls, this will be a list of lists. 0 represents an empty space,
        1 represents a wall.
        Player list will be a list of players. That will be a class that contains the position 
    """
    def __init__(self, width, height, walls, nrPlayers):
        if nrPlayers > 4:
            raise ValueError("Number of players cannot be greater than 4.")
        self.width = width
        self.height = height
        self.verticalWalls = [[0 for _ in range(width-1)] for _ in range(height)]
        self.horizontalWalls = [[0 for _ in range(width)] for _ in range(height-1)]
        self.totalWalls = walls
        self.nrPlayers = nrPlayers
        self.players = [Player(x, y, Symbol(str(playerID + 1)), walls) for playerID, (x, y, walls) in enumerate(self._initialize_players(nrPlayers, width, height, walls))]
        #for player in self.players:
            #print(player)

    def _initialize_players(self, nrPlayers, width, height, walls):
        """
            Initialize players at the midle of the side of the board.
            Players are placed at (width/2, 0), (width/2, height - 1), (0, height/2), (width - 1, height/2).
            Walls / nrPlayers is the number of walls each player has at the start.
        """
        positions = []
        walls = walls // nrPlayers
        if walls * nrPlayers > self.totalWalls:
            raise ValueError("Not enough walls for the number of players.")
        if nrPlayers == 2:
            positions = [(width // 2, 0, walls), (width // 2, height - 1, walls)]
        elif nrPlayers == 3:
            positions = [(width // 2, 0, walls), (0, height // 2, walls), (width - 1, height // 2, walls)]
        elif nrPlayers == 4:
            positions = [(width // 2, 0, walls), (width // 2, height - 1, walls), (0, height // 2, walls), (width - 1, height // 2, walls)]
        return positions
    
    # In board.py, inside the Board class
    def clone(self):
        """Creates a fast, deep copy of the board state."""
        cloned_board = Board(self.width, self.height, self.totalWalls, self.nrPlayers)
        cloned_board.horizontalWalls = [row.copy() for row in self.horizontalWalls]
        cloned_board.verticalWalls = [row.copy() for row in self.verticalWalls]
        cloned_board.players = [p.clone() for p in self.players]
        return cloned_board


    def rotate(self):
        self.horizontalWalls = [row[::-1] for row in self.horizontalWalls[::-1]]
        self.verticalWalls = [row[::-1] for row in self.verticalWalls[::-1]]
        # After reversing, the START (1) and END (2) markers of every wall are
        # swapped in position. Swap them back so the cross-wall check (== 1)
        # works correctly in the rotated board.
        self.horizontalWalls = [[2 if v == 1 else (1 if v == 2 else v) for v in row] for row in self.horizontalWalls]
        self.verticalWalls   = [[2 if v == 1 else (1 if v == 2 else v) for v in row] for row in self.verticalWalls]
        self.players = [p.rotate(self.width, self.height) for p in self.players]

        


