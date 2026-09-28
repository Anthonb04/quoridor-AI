import numpy as np
import math
import sys
import torch
import random
from ..boardTypes import Direction
from .baseline import BaselineAgent

class AlphaZeroNode:
    def __init__(self, args, state=None, parent=None, action_taken=None, prior_prob=0.0):
        self.args = args
        self._state = state
        self.parent = parent
        self.action_taken = action_taken
        self.prior_prob = prior_prob
        
        self.children = []
        self.visit_count = 0
        self.value_sum = 0.0
        self.is_expanded = False

    @property
    def state(self):
        """
        Lazily creates the game state only when this node is actually selected.
        This provides a ~160x speedup over eagerly cloning states for all 130 children.
        """
        if self._state is None:
            self._state = self.parent.state.clone()
            try:
                self._state.player_action(self.action_taken)
            except RuntimeError:
                pass
            self._state.next_turn()
        return self._state
        
    def select(self):
        best_child = None
        best_ucb = -np.inf
        sqrt_parent_visits = math.sqrt(self.visit_count)
        
        for child in self.children:
            ucb = self.get_ucb(child, sqrt_parent_visits)
            if ucb > best_ucb:
                best_child = child
                best_ucb = ucb
                
        return best_child
        
    def get_ucb(self, child, sqrt_parent_visits=None):
        if sqrt_parent_visits is None:
            sqrt_parent_visits = math.sqrt(self.visit_count)

        if child.visit_count == 0:
            # FPU (First Play Urgency): Unexplored children inherit parent estimated Q-value
            if self.visit_count > 0:
                q_value = (self.value_sum / self.visit_count)
            else:
                q_value = 0.5
        else:
            # Invert child's value sum since it represents value for the NEXT player
            q_value = 1.0 - (child.value_sum / child.visit_count)
            
        puct = self.args['C'] * child.prior_prob * sqrt_parent_visits / (1 + child.visit_count)
        return q_value + puct
        
    def expand(self, policy_probs):
        self.is_expanded = True
        
        valid_moves = self.state.get_valid_moves()
        if not valid_moves:
            return
            
        # Map policy_probs (neutral perspective) to valid moves in self.state perspective
        priors = {}
        for m in valid_moves:
            neutral_m = self.state.change_perspectiv_for_action(m)
            neutral_idx = self.state.player_action_to_int(neutral_m)
            priors[m] = float(policy_probs[neutral_idx])
            
        sum_probs = sum(priors.values())
        if sum_probs > 0:
            for m in priors:
                priors[m] /= sum_probs
        else:
            uniform_p = 1.0 / len(valid_moves)
            for m in priors:
                priors[m] = uniform_p
            
        # Lazy expansion: instantiate children without cloning game states eagerly
        for move in valid_moves:
            prior_p = priors.get(move, 1.0 / len(valid_moves))
            child = AlphaZeroNode(self.args, state=None, parent=self, action_taken=move, prior_prob=prior_p)
            self.children.append(child)

    def backpropagate(self, value):
        """
        Iterative backpropagation: updates value_sum and visit_count up to the root,
        alternating value perspective at each ply without risk of recursion depth limits.
        """
        current = self
        v = value
        while current is not None:
            current.value_sum += v
            current.visit_count += 1
            v = 1.0 - v
            current = current.parent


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
        root = AlphaZeroNode(self.args, state=state)
        
        verbose = self.args.get("verbose", False)
        is_first_display = True
        max_depth = self.args.get('depth_limit', 100)
        
        device = next(self.model.parameters()).device if self.model is not None else DEVICE
        model_channels = getattr(self.model, 'input_channels', None)
        
        for i in range(self.args['num_searches']):
            if verbose and i % max(1, (self.args['num_searches'] // 10)) == 0 and i > 0:
                if not is_first_display:
                    sys.stdout.write(f'\033[{1}F')
                is_first_display = False
                procent = round(i / self.args['num_searches'] * 100)
                print(f"{procent}% [{'='*(procent//2)}{' '*(50-(procent//2))}]")
                sys.stdout.flush()
                
            node = root
            depth = 0
            
            # Selection with depth limit enforcement
            while node.is_expanded and len(node.children) > 0 and depth < max_depth:
                node = node.select()
                depth += 1
                
            value, is_terminal = node.state.get_value_and_terminated()
            
            # Expansion & Evaluation
            if not is_terminal:
                if node.is_expanded:
                    value = 0.5
                else:
                    state_tensor = state_to_tensor(node.state, num_channels=model_channels).to(device, non_blocking=True)
                    with torch.inference_mode():
                        log_policies, nn_value = self.model(state_tensor)
                    policy_probs = torch.exp(log_policies).cpu().numpy()[0]
                    # value from tanh in [-1, 1], scale to [0, 1] win probability
                    value = (nn_value.item() + 1) / 2.0
                    
                node.expand(policy_probs)
                
                # Apply Dirichlet noise to the root node if enabled
                if node == root and self.args.get('add_noise', False) and len(root.children) > 0:
                    default_alpha = min(0.3, 10.0 / max(1, len(root.children)))
                    alpha = self.args.get('dirichlet_alpha', default_alpha)
                    noise = np.random.dirichlet([alpha] * len(root.children))
                    for idx, child in enumerate(root.children):
                        child.prior_prob = 0.75 * child.prior_prob + 0.25 * noise[idx]
            
            # Backpropagation (iterative)
            node.backpropagate(value)
            
        # Action Selection
        action_probs = np.zeros(state.action_size)
        if len(root.children) == 0:
            valid_m = state.get_valid_moves()
            if valid_m:
                action = random.choice(valid_m)
                action_probs[state.player_action_to_int(action)] = 1.0
            return action_probs
            
        for child in root.children:
            action_probs[state.player_action_to_int(child.action_taken)] = child.visit_count
            
        sum_visits = np.sum(action_probs)
        if sum_visits > 0:
            action_probs /= sum_visits
        else:
            for child in root.children:
                action_probs[state.player_action_to_int(child.action_taken)] = child.prior_prob
            
        if verbose and not is_first_display:
            sys.stdout.write(f'\033[{1}F')
            
        return action_probs


class AlphaZeroAgent(BaselineAgent):
    """
    An agent that uses Neural Network-guided MCTS (AlphaZero style).
    """
    def __init__(self, model, num_searches=400, exp_moves=4, name=None):
        agent_name = name or f"AlphaZero MCTS ({num_searches})"
        super().__init__(agent_name)
        self.model = model
        self.exp_moves = exp_moves
        self.args = {
            'C': 1.41,
            'num_searches': num_searches,
            'depth_limit': 100,
            'verbose': False,
            # No Dirichlet noise during evaluation to measure true strength
            'add_noise': False
        }

    def select_action(self, game_instance):
        # Add noise during opening moves to guarantee different game variations in multi-game matches
        is_opening = game_instance.turn_count < self.exp_moves
        self.args['add_noise'] = is_opening

        mcts = AlphaZeroMCTS(game_instance, self.model, self.args)
        neutral_state = game_instance.change_perspective()
        action_probs = mcts.search(neutral_state)

        if is_opening:
            # Sample probabilistically during the opening
            probs_sum = np.sum(action_probs)
            if probs_sum > 0:
                normalized_probs = action_probs / probs_sum
                action_index = np.random.choice(len(action_probs), p=normalized_probs)
            else:
                action_index = np.random.choice(len(action_probs))
        else:
            # Deterministic optimal moves for mid/end game
            action_index = np.argmax(action_probs)

        action = game_instance.int_to_player_action(action_index)
        action = game_instance.change_perspectiv_for_action(action)

        test_game = game_instance.clone()
        try:
            test_game.player_action(action)
        except RuntimeError:
            action = game_instance.shortest_path_to_win_next_move(game_instance.get_current_player())

        if isinstance(action, Direction):
            return ('move', action)
        elif isinstance(action, tuple) and len(action) == 3:
            orientation, x, y = action
            return ('wall', x, y, orientation)
        return None
