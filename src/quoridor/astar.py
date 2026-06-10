from dataclasses import dataclass
from typing import Iterable, List, Optional, Dict
import heapq
from .board import Board

@dataclass(frozen=True)
class AStarNode:
    x: int
    y: int

    def neighboring_nodes(self, board: Board) -> Iterable["AStarNode"]:
        # 1. Up
        if self.y > 0 and board.horizontalWalls[self.y - 1][self.x] == 0:
            yield AStarNode(self.x, self.y - 1)
        
        # 2. Down
        if self.y < board.height - 1 and board.horizontalWalls[self.y][self.x] == 0:
            yield AStarNode(self.x, self.y + 1)
            
        # 3. Left
        if self.x > 0 and board.verticalWalls[self.y][self.x - 1] == 0:
            yield AStarNode(self.x - 1, self.y)
            
        # 4. Right
        if self.x < board.width - 1 and board.verticalWalls[self.y][self.x] == 0:
            yield AStarNode(self.x + 1, self.y)

@dataclass
class AStarEntry:
    node: AStarNode
    back_pointer: Optional['AStarEntry']
    cost_to_here: float
    cost_estimate_to_goal: float

    def __lt__(self, other: 'AStarEntry'):
        return (self.cost_to_here + self.cost_estimate_to_goal) < \
               (other.cost_to_here + other.cost_estimate_to_goal)

class AStar:
    def guess_cost(self, target_y_or_x: int, is_horizontal_target: bool, node: AStarNode) -> int:
        if is_horizontal_target:
            return abs(target_y_or_x - node.y)
        else:
            return abs(target_y_or_x - node.x)

    def search(self, start: AStarNode, target_y_or_x: int, is_horizontal_target: bool, board: Board) -> List[AStarNode]:
        start_h = self.guess_cost(target_y_or_x, is_horizontal_target, start)
        start_entry = AStarEntry(start, None, 0, start_h)
        
        priority_queue: List[AStarEntry] = [start_entry]
        visited: Dict[AStarNode, float] = {start: 0}

        while priority_queue:
            entry = heapq.heappop(priority_queue)

            if is_horizontal_target:
                if entry.node.y == target_y_or_x:
                    return self.path(entry)
            else:
                if entry.node.x == target_y_or_x:
                    return self.path(entry)

            if entry.cost_to_here > visited.get(entry.node, float('inf')):
                continue

            for neighbor in entry.node.neighboring_nodes(board):
                new_cost = entry.cost_to_here + 1
                if new_cost < visited.get(neighbor, float('inf')):
                    visited[neighbor] = new_cost
                    h = self.guess_cost(target_y_or_x, is_horizontal_target, neighbor)
                    new_entry = AStarEntry(neighbor, entry, new_cost, h)
                    heapq.heappush(priority_queue, new_entry)
                
        return []

    def path(self, entry: AStarEntry) -> List[AStarNode]:
        path_list = []
        curr: Optional[AStarEntry] = entry
        while curr is not None:
            path_list.append(curr.node)
            curr = curr.back_pointer
        return path_list[::-1]
