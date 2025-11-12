from boardTypes import Symbol, Direction

class Player:
    """
        Player contains the position of the player.
    """
    def __init__(self, x, y, playerID: Symbol, walls):
        self.x = x
        self.y = y
        self.playerID = playerID
        self.walls = walls

    def __str__(self):
        return f"Player {self.playerID.value} at position ({self.x}, {self.y}) with {self.walls} walls remaining."
    
    # In player.py, inside the Player class
    def clone(self):
        """Creates a fast, deep copy of the player state."""
        return Player(self.x, self.y, self.playerID, self.walls)
