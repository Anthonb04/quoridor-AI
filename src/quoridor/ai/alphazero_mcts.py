import numpy as np
import math
import sys
import torch
import random

class AlphaZeroNode:
    def __init__(self, game, args, state, parent=None, action_taken=None, prior_prob=0.0):
        self.game = game
        self.args = args
        self.state = state
        self.parent = parent
        self.action_taken = action_taken
        self.prior_prob = prior_prob
        
        self.children = []
        self.visit_count = 0
        self.value_sum = 0
        self.is_expanded = False
        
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
        if child.visit_count == 0:
            q_value = 0.5  # Neutral value for unexplored nodes
        else:
            # Invert child's value sum since it represents value for the NEXT player.
            # We want the Q-value from the perspective of THIS node's player.
            q_value = 1 - (child.value_sum / child.visit_count)
            
        puct = self.args['C'] * child.prior_prob * math.sqrt(self.visit_count) / (1 + child.visit_count)
        return q_value + puct
        
    def expand(self, policy_probs):
        self.is_expanded = True
        
        valid_moves = self.state.get_valid_moves()
        
        if not valid_moves:
            return
            
        valid_action_indices = [self.state.player_action_to_int(m) for m in valid_moves]
        masked_probs = np.zeros_like(policy_probs)
        masked_probs[valid_action_indices] = policy_probs[valid_action_indices]
        
        sum_probs = np.sum(masked_probs)
        if sum_probs > 0:
            masked_probs /= sum_probs
        else:
            # Fallback if network outputs 0 for all valid moves
            masked_probs[valid_action_indices] = 1.0 / len(valid_action_indices)
            
        for move in valid_moves:
            child_state = self.state.clone()
            try:
                child_state.player_action(move)
            except RuntimeError:
                # Path block catch
                fallback = child_state.shortest_path_to_win_next_move(child_state.get_current_player())
                if fallback is None:
                    continue
                child_state = self.state.clone()
                child_state.player_action(fallback)
                move = fallback
                
            child_state.next_turn()
            prior_p = masked_probs[self.state.player_action_to_int(move)]
            child = AlphaZeroNode(self.game, self.args, child_state, self, move, prior_p)
            self.children.append(child)

    def backpropagate(self, value):
        self.value_sum += value
        self.visit_count += 1
        
        if self.parent is not None:
            self.parent.backpropagate(1 - value)

class AlphaZeroMCTS:
    def __init__(self, game, model, args):
        self.game = game
        self.model = model
        self.args = args
        
    def search(self, state):
        """
        Runs the AlphaZero MCTS search.
        """
        from train import state_to_tensor, DEVICE
        root = AlphaZeroNode(self.game, self.args, state)
        
        verbose = False if not "verbose" in self.args else self.args["verbose"]
        is_first_display = True
        
        if state.get_winner_MCTS() == state.get_current_player():
            action = state.shortest_path_to_win_next_move(state.get_current_player())
            if action is None:
                action = random.choice(state.valid_moves())
            action_probs = np.zeros(state.action_size)
            action_probs[state.player_action_to_int(action)] = 1
            return action_probs
            
        if state.nr_walls_left() == 0:
            action = state.shortest_path_to_win_next_move(state.get_current_player())
            if action is None:
                action = random.choice(state.valid_moves())
            action_probs = np.zeros(state.action_size)
            action_probs[state.player_action_to_int(action)] = 1
            return action_probs
            
        for i in range(self.args['num_searches']):
            if verbose and i % max(1, (self.args['num_searches'] // 10)) == 0 and i > 0:
                if not is_first_display:
                    sys.stdout.write(f'\033[{1}F')
                is_first_display = False
                procent = round(i / self.args['num_searches'] * 100)
                print(f"{procent}% [{'='*(procent//2)}{' '*(50-(procent//2))}]")
                sys.stdout.flush()
                
            node = root
            
            # Selection
            while node.is_expanded and len(node.children) > 0:
                node = node.select()
                
            value, is_terminal = node.state.get_value_and_terminated()
            
            # Expansion & Evaluation
            if not is_terminal:
                if node.is_expanded:
                    # Should not happen ideally
                    value = 0
                else:
                    state_tensor = state_to_tensor(node.state).to(DEVICE)
                    with torch.no_grad():
                        log_policies, nn_value = self.model(state_tensor)
                    policy_probs = torch.exp(log_policies).cpu().numpy()[0]
                    # value from tanh is in [-1, 1], scale to [0, 1] win probability
                    value = (nn_value.item() + 1) / 2
                    
                node.expand(policy_probs)
                
                # Apply Dirichlet noise to the root node if enabled
                if node == root and self.args.get('add_noise', False) and len(root.children) > 0:
                    alpha = self.args.get('dirichlet_alpha', 0.3)
                    noise = np.random.dirichlet([alpha] * len(root.children))
                    for i, child in enumerate(root.children):
                        child.prior_prob = 0.75 * child.prior_prob + 0.25 * noise[i]
            
            # Backpropagation
            node.backpropagate(value)
            
        # Action Selection
        action_probs = np.zeros(self.game.action_size)
        if len(root.children) == 0:
            action = random.choice(state.valid_moves())
            action_probs[state.player_action_to_int(action)] = 1
            return action_probs
            
        for child in root.children:
            action_probs[self.game.player_action_to_int(child.action_taken)] = child.visit_count
            
        action_probs /= np.sum(action_probs)
        
        if verbose and not is_first_display:
            sys.stdout.write(f'\033[{1}F')
            
        return action_probs
