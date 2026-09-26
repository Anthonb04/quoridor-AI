"""
Baseline agents for Quoridor to benchmark your AI model against.
Compatible with your game implementation.
"""
from torch import clone
from numpy import polynomial
import random
from ..boardTypes import Direction, WallOrientation, Symbol
from .Monto_Carlos_tree_search import MCTS
from .mcts_multiprocess import MCTS_multiprocess
import numpy as np
import sys
import time
import math

class BaselineAgent:
    """Base class for baseline agents"""
    def __init__(self, name):
        self.name = name
    
    def select_action(self, game_instance):
        """
        Select an action given the current game state.
        Returns: (action_type, action_data)
        - ('move', Direction) for pawn moves
        - ('wall', x, y, WallOrientation) for wall placement
        - None if no valid action
        """
        raise NotImplementedError

class MCTSAgent(BaselineAgent):
    """
    Agent that uses Monte Carlo Tree Search to select actions.
    """
    def __init__(self, game, args):
        super().__init__("MCTS")
        self.mcts = MCTS(game, args)

    def select_action(self, game_instance):
        """Select action using MCTS"""
        neutral_state = game_instance.change_perspective()
        action_probs = self.mcts.search(neutral_state)
        action_index = np.argmax(action_probs)
        action = game_instance.int_to_player_action(action_index)

        action = game_instance.change_perspectiv_for_action(action)

        if isinstance(action, Direction):
            return ('move', action)
        elif isinstance(action, tuple) and len(action) == 3:
            orientation, x, y = action
            return ('wall', x, y, orientation)
        return None
    
class MCTS_multiprocessAgent(BaselineAgent):
    """
    Agent that uses Monte Carlo Tree Search to select actions.
    """
    def __init__(self, game, args):
        super().__init__("MCTS_multiprocess")
        self.mcts = MCTS_multiprocess(game, args)

    def select_action(self, game_instance):
        """Select action using MCTS"""
        neutral_state = game_instance.change_perspective()
        action_probs = self.mcts.search(neutral_state)
        action_index = np.argmax(action_probs)
        action = game_instance.int_to_player_action(action_index)

        action = game_instance.change_perspectiv_for_action(action)

        if isinstance(action, Direction):
            return ('move', action)
        elif isinstance(action, tuple) and len(action) == 3:
            orientation, x, y = action
            return ('wall', x, y, orientation)
        return None

class RolloutMCTSNode:
    """Node in a rollout-based MCTS tree."""
    def __init__(self, state, parent=None, action_taken=None):
        self.state = state
        self.parent = parent
        self.action_taken = action_taken
        self.children = []
        self.unexplored_moves = state.get_valid_moves()
        self.visit_count = 0
        self.value_sum = 0.0

    def is_fully_expanded(self):
        return len(self.unexplored_moves) == 0 and len(self.children) > 0

    def select(self, C=1.41):
        best_child = None
        best_ucb = -np.inf
        log_parent = math.log(max(1, self.visit_count))
        for child in self.children:
            if child.visit_count == 0:
                return child
            # Child value_sum is from next player perspective -> invert
            q_value = 1.0 - (child.value_sum / child.visit_count)
            ucb = q_value + C * math.sqrt(log_parent / child.visit_count)
            if ucb > best_ucb:
                best_ucb = ucb
                best_child = child
        return best_child

    def expand(self):
        if not self.unexplored_moves:
            return self
        action = self.unexplored_moves.pop(random.randrange(len(self.unexplored_moves)))
        child_state = self.state.clone()
        try:
            if isinstance(action, Direction):
                child_state.move_player(action)
            elif isinstance(action, tuple) and len(action) == 3:
                child_state.place_wall(action[1], action[2], action[0])
            child_state.next_turn()
        except Exception:
            return self
        child = RolloutMCTSNode(child_state, parent=self, action_taken=action)
        self.children.append(child)
        return child

    def simulate(self, rollout_agent, max_depth=25):
        val, is_term = self.state.get_value_and_terminated()
        if is_term:
            return val
        sim_state = self.state.clone()
        sim_state.max_turns = sim_state.turn_count + max_depth
        while not sim_state.game_over():
            action_tuple = rollout_agent.select_action(sim_state)
            if action_tuple is None:
                break
            if action_tuple[0] == 'move':
                sim_state.move_player(action_tuple[1])
            elif action_tuple[0] == 'wall':
                sim_state.place_wall(action_tuple[1], action_tuple[2], action_tuple[3])
            sim_state.next_turn()
        val, _ = sim_state.get_value_and_terminated()
        if sim_state.get_current_player().playerID != self.state.get_current_player().playerID:
            val = 1.0 - val
        return val

    def backpropagate(self, value):
        curr = self
        v = value
        while curr is not None:
            curr.value_sum += v
            curr.visit_count += 1
            v = 1.0 - v
            curr = curr.parent

class RolloutMCTSAgent(BaselineAgent):
    """
    Monte Carlo Tree Search agent that uses any heuristic agent (TryToBeSmart,
    ShortestPath, Random, etc.) as its simulation rollout policy.
    """
    def __init__(self, simulation_agent, num_searches=50, max_rollout_depth=25, C=1.41, name=None):
        agent_name = name or f"MCTS ({num_searches}) [{simulation_agent.name}]"
        super().__init__(agent_name)
        self.simulation_agent = simulation_agent
        self.num_searches = num_searches
        self.max_rollout_depth = max_rollout_depth
        self.C = C

    def select_action(self, game_instance):
        root = RolloutMCTSNode(state=game_instance.clone())
        for _ in range(self.num_searches):
            node = root
            while node.is_fully_expanded() and len(node.children) > 0:
                node = node.select(self.C)
            val, is_term = node.state.get_value_and_terminated()
            if not is_term:
                if len(node.unexplored_moves) > 0:
                    node = node.expand()
                val = node.simulate(self.simulation_agent, max_depth=self.max_rollout_depth)
            node.backpropagate(val)
            
        if not root.children:
            return self.simulation_agent.select_action(game_instance)
            
        best_child = max(root.children, key=lambda c: c.visit_count)
        action = best_child.action_taken
        if isinstance(action, Direction):
            return ('move', action)
        elif isinstance(action, tuple) and len(action) == 3:
            return ('wall', action[1], action[2], action[0])
        return None


class ShortestPathAgent(BaselineAgent):
    """
    Agent that always moves toward its goal using shortest path.
    Never places walls - purely greedy pathfinding.
    """
    def __init__(self):
        super().__init__("ShortestPath")
    
    def select_action(self, game_instance):
        """Select the move that minimizes distance to goal"""
        current_player = game_instance.get_current_player()
        current_distance = game_instance.shortest_path_to_win(current_player)
        
        # Get all valid pawn moves
        pawn_moves = game_instance.valid_moves()
        
        if not pawn_moves:
            # No valid moves (shouldn't happen)
            return None
        
        # Find the move that gets closest to goal
        best_move = None
        best_distance = current_distance
        
        for move in pawn_moves:
            # Clone game and try the move
            test_game = game_instance.clone()
            if test_game.move_player(move):
                new_distance = test_game.shortest_path_to_win(test_game.get_current_player())
                if new_distance < best_distance:
                    best_distance = new_distance
                    best_move = move
        
        # If no improving move found, just take any valid move
        if best_move is None:
            best_move = random.choice(pawn_moves)
        
        return ('move', best_move)


class ShortestPathWithBlockingAgent(BaselineAgent):
    """
    Agent that moves toward goal but also tries to block opponent.
    Places walls when opponent is closer to winning.
    """
    def __init__(self, wall_probability=0.3):
        super().__init__(f"ShortestPath+Blocking ({wall_probability})")
        self.wall_probability = wall_probability
    
    def select_action(self, game_instance):
        """Select move or wall placement based on game state"""
        current_player = game_instance.get_current_player()
        opponent = self._get_opponent(game_instance, current_player)
        
        # Check if we have walls left
        walls_left = current_player.walls > 0
        
        # Get distances
        my_distance = game_instance.shortest_path_to_win(current_player)
        opp_distance = game_instance.shortest_path_to_win(opponent) if opponent else float('inf')
        
        # Decide whether to place wall based on situation
        should_try_wall = False
        if walls_left:
            # Place wall if opponent is closer or with some probability
            if opp_distance < my_distance:
                should_try_wall = True
            elif opp_distance <= my_distance + 2 and random.random() < self.wall_probability:
                should_try_wall = True
        
        # Try to place a blocking wall
        if should_try_wall:
            wall_action = self._find_blocking_wall(game_instance, opponent)
            if wall_action:
                return wall_action
        
        # Otherwise, move toward goal (same as ShortestPathAgent)
        pawn_moves = game_instance.valid_moves()
        if not pawn_moves:
            return None
        
        best_move = None
        best_distance = my_distance
        
        for move in pawn_moves:
            test_game = game_instance.clone()
            if test_game.move_player(move):
                new_distance = test_game.shortest_path_to_win(test_game.get_current_player())
                if new_distance < best_distance:
                    best_distance = new_distance
                    best_move = move
        
        if best_move is None:
            best_move = random.choice(pawn_moves)
        
        return ('move', best_move)
    
    def _get_opponent(self, game_instance, current_player):
        """Get the opponent player"""
        for player in game_instance.board.players:
            if player.playerID != current_player.playerID:
                return player
        return None
    
    def _find_blocking_wall(self, game_instance, opponent):
        """Find a wall that increases opponent's path length"""
        if not opponent:
            return None
        
        wall_placements = game_instance.all_valid_walls_placement()
        if not wall_placements:
            return None
        
        current_opp_distance = game_instance.shortest_path_to_win(opponent)
        
        # Try to find a wall that maximally increases opponent distance
        best_wall = None
        best_new_distance = current_opp_distance
        
        # Sample some walls (checking all can be slow)
        sample_size = min(20, len(wall_placements))
        sampled_walls = random.sample(wall_placements, sample_size)
        
        for orientation, x, y in sampled_walls:
            test_game = game_instance.clone()
            if test_game.place_wall(x, y, orientation):
                # Check if this blocks opponent more
                new_opp_distance = test_game.shortest_path_to_win(
                    self._get_opponent(test_game, test_game.get_current_player())
                )
                if new_opp_distance > best_new_distance:
                    best_new_distance = new_opp_distance
                    best_wall = (x, y, orientation)
        
        if best_wall:
            return ('wall', best_wall[0], best_wall[1], best_wall[2])
        return None


class RandomAgent(BaselineAgent):
    """Agent that plays randomly - useful as weakest baseline"""
    def __init__(self):
        super().__init__("Random")
    
    def select_action(self, game_instance):
        """Select a random valid action"""
        pawn_moves = game_instance.valid_moves()
        wall_placements = game_instance.all_valid_walls_placement()
        
        # Combine all possible actions
        all_actions = []
        for move in pawn_moves:
            all_actions.append(('move', move))
        
        current_player = game_instance.get_current_player()
        if current_player.walls > 0:
            for orientation, x, y in wall_placements:
                all_actions.append(('wall', x, y, orientation))
        
        if not all_actions:
            return None
        
        return random.choice(all_actions)
    
class TryToBeSmartAgent(BaselineAgent):
    """Agent tries to play smart"""
    def __init__(self):
        super().__init__("TryToBeSmart")

    def select_action(self, game_instance):
        cloned_game = game_instance.clone()
        player = cloned_game.get_current_player()
        opponent_idx = (cloned_game.currentPlayerIndex + 1) % 2
        opponent = cloned_game.board.players[opponent_idx]

        player_dist = cloned_game.shortest_path_to_win(player)
        opponent_dist = cloned_game.shortest_path_to_win(opponent)

        if (player_dist - opponent_dist > 2 or player.walls > 3 and opponent_dist < 3) and player.walls > 0:
            array_of_moves = cloned_game.add_new_dist_to_wall_placement(cloned_game.all_valid_optimal_wall_placements())
            if len(array_of_moves) > 0:
                max_dist = -1
                moves = []
                for move in array_of_moves:
                    if move[0] > max_dist:
                        max_dist = move[0]
                        moves = [move[1]]
                    elif move[0] == max_dist:
                        moves.append(move[1])
                
                if len(moves) > 0:
                    move = random.choice(moves)
                    return ["wall"] + [move[1], move[2],move[0]]
                
        if player_dist - opponent_dist > 2 and player.walls > 0:
            array_of_moves = cloned_game.all_valid_stop_opponent_longer_dist()
            if len(array_of_moves) > 0:
                move = list(min(array_of_moves, key=lambda x: x[0])[1])
                return ["wall"] + [move[1], move[2],move[0]]
            
        return ["move", random.choice(cloned_game.shortest_path_to_win_next_move_array(player))]

class TryToBeSmartAgentWithRandomBlocking(BaselineAgent):
    """Agent tries to play smart but blocks randomly when it helps"""
    def __init__(self):
        super().__init__("TryToBeSmartWithRandomBlocking")

    def select_action(self, game_instance):
        cloned_game = game_instance.clone()
        player = cloned_game.get_current_player()
        opponent_idx = (cloned_game.currentPlayerIndex + 1) % 2
        opponent = cloned_game.board.players[opponent_idx]

        player_dist = cloned_game.shortest_path_to_win(player)
        opponent_dist = cloned_game.shortest_path_to_win(opponent)
        
        
        # blocking move if leading randomly
        if player.walls > 0 and random.random() < 0.3 and cloned_game.turn_count >= 6 and cloned_game.turn_count <= 10:
            array_of_moves = cloned_game.add_new_dist_to_wall_placement(cloned_game.all_valid_optimal_wall_placements())
            if len(array_of_moves) > 0:
                move = list(random.choice(array_of_moves))[1]
                return ["wall"] + [move[1], move[2], move[0]]

        
            

        if (player_dist - opponent_dist > 2 or player.walls > 3 and opponent_dist < 3) and player.walls > 0:
            array_of_moves = cloned_game.add_new_dist_to_wall_placement(cloned_game.all_valid_optimal_wall_placements())
            if len(array_of_moves) > 0:
                max_dist = -1
                moves = []
                for move in array_of_moves:
                    if move[0] > max_dist:
                        max_dist = move[0]
                        moves = [move[1]]
                    elif move[0] == max_dist:
                        moves.append(move[1])
                
                if len(moves) > 0:
                    move = random.choice(moves)
                    return ["wall"] + [move[1], move[2],move[0]]
                
        if player_dist - opponent_dist > 2 and player.walls > 0:
            array_of_moves = cloned_game.all_valid_stop_opponent_longer_dist()
            if len(array_of_moves) > 0:
                move = list(min(array_of_moves, key=lambda x: x[0])[1])
                return ["wall"] + [move[1], move[2],move[0]]
            
        return ["move", random.choice(cloned_game.shortest_path_to_win_next_move_array(player))]
            
        
        


def play_match(agent1, agent2, game_instance, verbose=False, display_Board=False):
    """
    Play a match between two agents.
    Returns 1 if agent1 wins, -1 if agent2 wins, 0 if draw
    
    Args:
        agent1: Agent for player 1
        agent2: Agent for player 2
        game_instance: Fresh game instance
        verbose: Print game progress
    """
    move_count = 0
    max_moves = 200  # Prevent infinite games
    
    # Map player IDs to agents
    player_agents = {
        game_instance.board.players[0].playerID: agent1,
        game_instance.board.players[1].playerID: agent2,
    }

    is_first_display = True
    BOARD_HEIGHT = 22 # IMPORTANT: Adjust this to the actual number of lines your display_board() prints!

    while not game_instance.game_over() and move_count < max_moves:
        current_player = game_instance.get_current_player()
        agent = player_agents[current_player.playerID]

        if display_Board:
            

            if not is_first_display:
                # If it's not the first display, move the cursor up to overwrite the old board
                # The \033[F sequence moves the cursor up one line
                sys.stdout.write(f'\033[{BOARD_HEIGHT}F')
                
            
            # Display the board
            print("Player1:", player_agents[Symbol.PLAYER_1].name + ',', "Nr walls:", game_instance.board.players[0].walls, "st ")
            print("Player2:", player_agents[Symbol.PLAYER_2].name + ',', "Nr walls:", game_instance.board.players[1].walls, "st ")
            print("Turn:", game_instance.turn_count)
            game_instance.display_board()
            
            # Ensure the output is written to the terminal immediately
            sys.stdout.flush()

            # After the first display, set the flag to false for subsequent updates
            is_first_display = False
            if agent.name != "MCTS" or agent.name != "MCTS_multiprocess":
                time.sleep(1)

        
        # Get action from agent
        action = agent.select_action(game_instance)
        
        if action is None:
            if verbose:
                print(f"Agent {agent.name} returned no action")
            break

        # Execute action
        action_type = action[0]
        if action_type == 'move':
            direction = action[1]
            success = game_instance.move_player(direction)
            if verbose and success:
                print(f"{agent.name} moved {direction.name}")
        elif action_type == 'wall':
            x, y, orientation = action[1], action[2], action[3]
            success = game_instance.place_wall(x, y, orientation)
            if verbose and success:
                print(f"{agent.name} placed {orientation.name} wall at ({x}, {y})")
        
        game_instance.next_turn()
        move_count += 1
        
        if verbose and move_count % 10 == 0:
            print(f"Move {move_count}, distances: ", end="")
            for p in game_instance.board.players:
                dist = game_instance.shortest_path_to_win(p)
                print(f"P{p.playerID.value}={dist} ", end="")
            print()
    
    winner = game_instance.get_winner(verbose or display_Board)
    if display_Board:
        sys.stdout.write(f'\033[{BOARD_HEIGHT}F')
                    
                
        # Display the board
        print("Player1:", player_agents[Symbol.PLAYER_1].name)
        print("Player2:", player_agents[Symbol.PLAYER_2].name)
        print("Turn:", game_instance.turn_count)
        game_instance.display_board()


    if winner is None:
        return 0  # Draw
    
    # Return 1 if agent1 won, -1 if agent2 won
    if winner.playerID == game_instance.board.players[0].playerID:
        return 1
    else:
        return -1


def benchmark_against_baselines(your_agent, num_games=20, board_size=9, verbose=False, baselines=None):
    """
    Benchmark your AI against all baseline agents.
    
    Args:
        your_agent: Your AI agent (should follow BaselineAgent interface)
        num_games: Number of games to play against each baseline
        board_size: Size of the board
        verbose: Print detailed game info
        baselines: Optional list of agents to test against (defaults to standard baselines)
    
    Returns:
        Dictionary with win rates against each baseline
    """
    from ..game import Game  # Import your game class
    
    if baselines is None:
        baselines = [
            RandomAgent(),
            ShortestPathAgent(),
            ShortestPathWithBlockingAgent(wall_probability=0.2),
            ShortestPathWithBlockingAgent(wall_probability=0.4),
            TryToBeSmartAgent(),
            TryToBeSmartAgentWithRandomBlocking(),
        ]
    
    results = {}
    
    print(f"\n{'='*60}")
    print(f"Benchmarking {your_agent.name} ({num_games} games per opponent)")
    print(f"{'='*60}")
    
    for baseline in baselines:
        wins = 0
        losses = 0
        draws = 0
        
        for game_num in range(num_games):
            # Alternate who goes first
            if game_num % 2 == 0:
                # Your agent goes first
                game = Game(board_size, board_size, 20, 2, max_turns=100)
                result = play_match(your_agent, baseline, game, verbose=verbose)
                if result == 1:
                    wins += 1
                elif result == -1:
                    losses += 1
                else:
                    draws += 1
            else:
                # Baseline goes first
                game = Game(board_size, board_size, 20, 2, max_turns=100)
                result = play_match(baseline, your_agent, game, verbose=verbose)
                if result == -1:
                    wins += 1
                elif result == 1:
                    losses += 1
                else:
                    draws += 1
        
        win_rate = wins / num_games if num_games > 0 else 0
        results[baseline.name] = {
            'wins': wins,
            'losses': losses,
            'draws': draws,
            'win_rate': win_rate
        }
        
        print(f"\nVs {baseline.name}:")
        print(f"  Wins:   {wins:3d}/{num_games} ({win_rate*100:5.1f}%)")
        print(f"  Losses: {losses:3d}/{num_games}")
        print(f"  Draws:  {draws:3d}/{num_games}")
    
    print(f"\n{'='*60}")
    avg_win_rate = sum(r['win_rate'] for r in results.values()) / len(results) if results else 0
    print(f"Average win rate: {avg_win_rate*100:.1f}%")
    print(f"{'='*60}\n")
    
    return results


# Example usage and integration with your training code:
if __name__ == "__main__":
    from ..game import Game, BOARD_SIZE
    
    print("Testing Baseline Agents\n")
    
    # MCTS Agent setup
    game = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, max_turns=100)
    """args = {
        'C': 1.41,
        'num_searches': 1000,
        'depth_limit': 100,
        'verbose': False,
        'random_c': 0.99,
        'add_noise': False,
        'dirichlet_alpha': 0.3
    }"""
    #mcts_agent = MCTSAgent(game, args)
    
    print("\n" + "=" * 60)
    print("Full benchmark: MCTS agent vs all baselines")
    print("=" * 60)

    baselines = [
            #RandomAgent(),
            #ShortestPathAgent(),
            #ShortestPathWithBlockingAgent(wall_probability=0.2),
            #ShortestPathWithBlockingAgent(wall_probability=0.4),
            TryToBeSmartAgent(),
        ]
    # benchmark_against_baselines(MCTS_multiprocessAgent(game, args), num_games=2, board_size=BOARD_SIZE, baselines=baselines)
    # benchmark_against_baselines(TryToBeSmartAgent(), num_games=2, board_size=BOARD_SIZE, baselines=baselines)
    play_match(TryToBeSmartAgentWithRandomBlocking(), TryToBeSmartAgent(), game, display_Board=True)

