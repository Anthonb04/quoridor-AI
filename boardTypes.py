from enum import Enum

class Direction(Enum):
    UP = 1
    DOWN = 2
    LEFT = 3
    RIGHT = 4

    JUMP_UP = 5
    JUMP_DOWN = 6
    JUMP_LEFT = 7
    JUMP_RIGHT = 8

    JUMP_UP_LEFT = 9
    JUMP_DOWN_RIGHT = 10
    JUMP_UP_RIGHT = 11
    JUMP_DOWN_LEFT = 12
    

class Symbol(Enum):
    PLAYER_1 = '1'
    PLAYER_2 = '2'
    PLAYER_3 = '3'
    PLAYER_4 = '4'
    EMPTY = ' '
    WALL = '#'

class WallOrientation(Enum):
    HORIZONTAL = 1
    VERTICAL = 2

    def __str__(self):
        return 'Horizontal' if self == WallOrientation.HORIZONTAL else 'Vertical'