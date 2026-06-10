import numpy as np
import math
from ..boardTypes import Symbol
import sys

class Node:
    def __init__(self, game, args, state, parent=None, action_taken=None):
        self.game = game
        self.args = args
        self.state = state
        self.parent = parent
        self.action_taken = action_taken

        self.state.max_turns = self.state.turn_count + self.args['depth_limit']
        self.random_c = self.args['random_c']

        self.children = []
        self.expandable_moves = self.state.for_fully_expanded_MCTS()# self.state.get_valid_moves()
        if len(self.expandable_moves) == 0:
            raise RuntimeError("Expandable moves is empty")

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

        if is_terminal:
            return value
        
        rollout_state = self.state.clone()
        while True:
            valid_moves = rollout_state.get_moves_for_MCTS(self.random_c)
            if len(valid_moves) == 0:
                # Print debug info to stderr only (avoids garbled output in worker processes).
                for p in rollout_state.board.players:
                    print(p.playerID, p.walls, file=sys.stderr)
                rollout_state.print_valid_moves()
                rollout_state.display_board()
                print("Current player", rollout_state.get_current_player(), file=sys.stderr)
                raise RuntimeError("simulate() reached a state with no valid moves — check get_moves_for_MCTS()")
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

        verbose = False if not "verbose" in self.args else self.args["verbose"]
        is_first_display = True

        if state.get_winner_MCTS() == state.get_current_player():
            # Current player has the shortest path — advance along it
            action = state.shortest_path_to_win_next_move(state.get_current_player())
            if action is None:
                import random
                action = random.choice(state.valid_moves())
            action_probs = np.zeros(state.action_size)
            action_probs[state.player_action_to_int(action)] = 1
            return action_probs

        if state.nr_walls_left() == 0:
            # No walls left for either player — MCTS would immediately see a terminal
            # root (get_winner_MCTS resolves by path length). Just advance along the
            # shortest path; that is the only sensible move without walls.
            action = state.shortest_path_to_win_next_move(state.get_current_player())
            if action is None:
                import random
                action = random.choice(state.valid_moves())
            action_probs = np.zeros(state.action_size)
            action_probs[state.player_action_to_int(action)] = 1
            return action_probs

        for i in range(self.args['num_searches']):
            if verbose and i % (self.args['num_searches'] // 10) == 9:
                # loader
                if not is_first_display:
                    # If it's not the first display, move the cursor up to overwrite the old board
                    # The \033[F sequence moves the cursor up one line
                    sys.stdout.write(f'\033[{1}F')

                is_first_display = False

                procent = round(i / self.args['num_searches'] * 100)

                print(f"{procent}% [{'='*procent}{' '*(100-procent)}]")
                sys.stdout.flush()

            node = root
            
            while node.is_fully_expanded():
                node = node.select()

            value, is_terminal = node.state.get_value_and_terminated()
            if node.state.get_current_player().playerID != root.state.get_current_player().playerID:
                value = 1 - value
                if i == 0:
                    raise RuntimeError("Shouldn't happen is terminal first iteration")

            if not is_terminal:
                node = node.expand()
                value = node.simulate()
                
            node.backpropogate(value)

        # Check for a guaranteed winning move among the children of the root.
        for child in root.children:
            winner = child.state.get_winner()
            if winner is not None:
                if winner.playerID == root.state.get_current_player().playerID:
                    # Found a winning move.
                    action_probs = np.zeros(self.game.action_size)
                    action_probs[self.game.player_action_to_int(child.action_taken)] = 1.0
                    return action_probs

        action_probs = np.zeros(self.game.action_size)
        for child in root.children:
            action_probs[self.game.player_action_to_int(child.action_taken)] = child.visit_count
        action_probs /= np.sum(action_probs)

        if verbose:
            sys.stdout.write(f'\033[{1}F')

        return action_probs