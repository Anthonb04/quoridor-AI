import numpy as np
import math
from boardTypes import Symbol

class Node:
    def __init__(self, game, args, state, parent=None, action_taken=None):
        self.game = game
        self.args = args
        self.state = state
        self.parent = parent
        self.action_taken = action_taken

        self.children = []
        self.expandable_moves = self.state.get_valid_moves()

        self.visit_count = 0
        self.value_sum = 0

    def is_fully_expanded(self):
        return len(self.expandable_moves) == 0 and len(self.children) > 0
    
    def select(self):
        best_child = None
        best_ucb = -np.inf

        for child in self.children:
            ucb = self.get_ucb(child)
            if ucb > best_ucb:
                best_child = child
                best_ucb = ucb

        return best_child
    
    def get_ucb(self, child):
        q_value = 1 - (child.value_sum / child.visit_count)
        return q_value + self.args['C'] * math.sqrt(math.log(self.visit_count) / child.visit_count)
    
    def expand(self):
        action_index = np.random.choice(len(self.expandable_moves))
        action = self.expandable_moves.pop(action_index)

        child_state = self.state.clone()
        child_state.player_action(action) 
        child_state.next_turn()
        
        child = Node(self.game, self.args, child_state, self, action)
        self.children.append(child)
        return child
    
    def simulate(self):
        value, is_terminal = self.state.get_value_and_terminated()
        if self.state.get_current_player().playerID != self.parent.state.get_current_player().playerID:
            value = 1 - value

        if is_terminal:
            return value
        
        rollout_state = self.state.clone()
        while True:
            valid_moves = rollout_state.get_valid_moves()
            if len(valid_moves) == 0:
                for p in rollout_state.board.players:
                    print(p.playerID, p.walls)
                rollout_state.print_valid_moves()
                rollout_state.display_board()
                print("Current player", rollout_state.get_current_player())
            action = valid_moves[np.random.choice(len(valid_moves))]
            rollout_state.player_action(action)
            rollout_state.next_turn()
            value, is_terminal = rollout_state.get_value_and_terminated()
            if is_terminal:
                if rollout_state.get_current_player().playerID != self.state.get_current_player().playerID:
                    value = 1 - value
                return value

    def backpropogate(self, value):
        self.value_sum += value
        self.visit_count += 1

        if self.parent is not None:
            self.parent.backpropogate(1 - value)

class MCTS:
    def __init__(self, game, args):
        self.game = game
        self.args = args
    
    def search(self, state):
        root = Node(self.game, self.args, state)

        for _ in range(self.args['num_searches']):
            node = root
            
            while node.is_fully_expanded():
                node = node.select()

            value, is_terminal = node.state.get_value_and_terminated()
            if node.state.get_current_player().playerID != root.state.get_current_player().playerID:
                value = 1 - value

            if not is_terminal:
                node = node.expand()
                value = node.simulate()
                
            node.backpropogate(value)

        action_probs = np.zeros(self.game.action_size)
        for child in root.children:
            action_probs[self.game.player_action_to_int(child.action_taken)] = child.visit_count
        action_probs /= np.sum(action_probs)
        return action_probs