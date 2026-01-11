import unittest
from unittest.mock import Mock, MagicMock
import numpy as np

# Assuming Monto_Carlos_tree_search.py is in the same directory
from Monto_Carlos_tree_search import MCTS, Node

class MockGame:
    def __init__(self, action_size=4):
        self.action_size = action_size

    def player_action_to_int(self, action):
        return action

class MockState:
    def __init__(self, player_id=0, is_terminal=False, value=0.0, valid_moves=[0, 1, 2, 3], turn_count=0):
        self._player_id = player_id
        self._is_terminal = is_terminal
        self._value = value
        self._valid_moves = valid_moves
        self.turn_count = turn_count
        self.max_turns = 100 # Default for testing purposes

    def get_valid_moves(self):
        return self._valid_moves

    def get_moves_for_MCTS(self, random_c):
        return self._valid_moves

    def get_value_and_terminated(self):
        return self._value, self._is_terminal

    def get_current_player(self):
        # Mock object for player with playerID attribute
        player_mock = Mock()
        player_mock.playerID = self._player_id
        return player_mock

    def clone(self):
        # Create a new MockState with current properties.
        # This is a simplified clone for testing backprop.
        return MockState(self._player_id, self._is_terminal, self._value, list(self._valid_moves), self.turn_count)

    def player_action(self, action):
        # For testing, we can simulate a change in state or just pass
        pass

    def next_turn(self):
        # For testing, we can simulate switching player or just pass
        self._player_id = 1 - self._player_id # Toggle player 0 <-> 1
        self.turn_count += 1

class TestMCTSValueCalculation(unittest.TestCase):

    def setUp(self):
        self.mock_game = MockGame()
        self.args = {
            'C': 1.0,
            'num_searches': 100,
            'depth_limit': 10,
            'random_c': 1.0 # not used in current backprop logic but good to have
        }

    def test_backpropagation_of_value_single_simulation(self):
        # Scenario: Root -> Child1 -> Terminal (value 1.0 for Child1's player)
        
        # Mock initial state for root (Player 0's turn)
        initial_state = MockState(player_id=0, valid_moves=[0])
        root = Node(self.mock_game, self.args, initial_state)

        # Simulate expanding a child (action 0 leads to state for Player 1)
        child_state_after_action = MockState(player_id=1, is_terminal=True, value=1.0)
        # We need to mock the expand method to control the child node's state
        root.expand = MagicMock(return_value=Node(self.mock_game, self.args, child_state_after_action, parent=root, action_taken=0))
        
        # Get the child (Player 1's turn, and it's a win for Player 1)
        child_node = root.expand()
        
        # Simulate value for the child (should be from child's perspective, so 1.0)
        simulated_value = child_node.simulate() # This should return 1.0

        # Backpropagate this value from the child
        child_node.backpropogate(simulated_value)

        # Assertions
        # Child node (Player 1 won)
        self.assertEqual(child_node.visit_count, 1)
        self.assertAlmostEqual(child_node.value_sum, 1.0)

        # Root node (Parent of child)
        # Root (Player 0) gets 1 - child_value. Since child_value is 1.0 (win for P1),
        # P0 sees it as 0.0 (loss for P0).
        self.assertEqual(root.visit_count, 1)
        self.assertAlmostEqual(root.value_sum, 0.0)
    
    def test_backpropagation_multiple_simulations_same_node_different_outcomes(self):
        # Scenario: Root -> Child1 (Player 1's turn)
        # Sim 1: Child1 leads to value 1.0 for P1
        # Sim 2: Child1 leads to value 0.0 for P1
        
        initial_state = MockState(player_id=0, valid_moves=[0])
        root = Node(self.mock_game, self.args, initial_state)

        # Mock the state for child node (Player 1's turn)
        child_state_player1_turn = MockState(player_id=1, valid_moves=[])
        child_node = Node(self.mock_game, self.args, child_state_player1_turn, parent=root, action_taken=0)
        root.children.append(child_node) # Manually add child for controlled test

        # First simulation: Child1's simulation returns 1.0 (win for P1)
        child_node.simulate = MagicMock(return_value=1.0)
        child_node.backpropogate(child_node.simulate())

        self.assertEqual(child_node.visit_count, 1)
        self.assertAlmostEqual(child_node.value_sum, 1.0)
        self.assertEqual(root.visit_count, 1)
        self.assertAlmostEqual(root.value_sum, 0.0) # 1 - 1.0 = 0.0 for root (P0)

        # Second simulation: Child1's simulation returns 0.0 (loss for P1)
        child_node.simulate = MagicMock(return_value=0.0)
        child_node.backpropogate(child_node.simulate())

        self.assertEqual(child_node.visit_count, 2)
        self.assertAlmostEqual(child_node.value_sum, 1.0) # 1.0 (from sim1) + 0.0 (from sim2)
        self.assertEqual(root.visit_count, 2)
        self.assertAlmostEqual(root.value_sum, 1.0) # 0.0 (from sim1) + (1 - 0.0) (from sim2) = 1.0

        # Average value for child from its perspective: 1.0 / 2 = 0.5
        self.assertAlmostEqual(child_node.value_sum / child_node.visit_count, 0.5)
        # Average value for root from its perspective: 1.0 / 2 = 0.5
        self.assertAlmostEqual(root.value_sum / root.visit_count, 0.5)

    def test_value_calculation_with_loss_for_child(self):
        # Scenario: Root -> Child1 -> Terminal (value 0.0 for Child1's player)

        initial_state = MockState(player_id=0, valid_moves=[0])
        root = Node(self.mock_game, self.args, initial_state)

        child_state_after_action = MockState(player_id=1, is_terminal=True, value=0.0)
        root.expand = MagicMock(return_value=Node(self.mock_game, self.args, child_state_after_action, parent=root, action_taken=0))
        
        child_node = root.expand()
        simulated_value = child_node.simulate() # Should return 0.0

        child_node.backpropogate(simulated_value)

        # Child node (Player 1 lost)
        self.assertEqual(child_node.visit_count, 1)
        self.assertAlmostEqual(child_node.value_sum, 0.0)

        # Root node (Parent of child)
        # Root (Player 0) gets 1 - child_value. Since child_value is 0.0 (loss for P1),
        # P0 sees it as 1.0 (win for P0).
        self.assertEqual(root.visit_count, 1)
        self.assertAlmostEqual(root.value_sum, 1.0)

    def test_value_calculation_two_levels_deep(self):
        # Root (P0) -> Child1 (P1) -> Grandchild1 (P0)
        # Simulate Grandchild1 resulting in 1.0 for P0 (Grandchild1's player)
        
        initial_state = MockState(player_id=0, valid_moves=[0])
        root = Node(self.mock_game, self.args, initial_state)

        # Mock Child1
        child_state = MockState(player_id=1, valid_moves=[1])
        child_node = Node(self.mock_game, self.args, child_state, parent=root, action_taken=0)
        root.children.append(child_node)

        # Mock Grandchild1 (P0's turn, assumes Child1.expand returns this)
        grandchild_state = MockState(player_id=0, is_terminal=True, value=1.0)
        grandchild_node = Node(self.mock_game, self.args, grandchild_state, parent=child_node, action_taken=1)
        child_node.children.append(grandchild_node)
        
        # Simulate the grandchild
        simulated_value = grandchild_node.simulate() # Should be 1.0 (win for P0)
        grandchild_node.backpropogate(simulated_value)

        # Assertions
        # Grandchild node (Player 0 won)
        self.assertEqual(grandchild_node.visit_count, 1)
        self.assertAlmostEqual(grandchild_node.value_sum, 1.0)

        # Child node (Parent of grandchild, Player 1)
        # Child (P1) gets 1 - grandchild_value. Grandchild_value is 1.0 (win for P0),
        # so P1 sees it as 0.0 (loss for P1).
        self.assertEqual(child_node.visit_count, 1)
        self.assertAlmostEqual(child_node.value_sum, 0.0)

        # Root node (Parent of child, Player 0)
        # Root (P0) gets 1 - child_value. Child_value is 0.0 (loss for P1),
        # so P0 sees it as 1.0 (win for P0).
        self.assertEqual(root.visit_count, 1)
        self.assertAlmostEqual(root.value_sum, 1.0)

if __name__ == '__main__':
    unittest.main()
