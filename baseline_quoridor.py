"""
Baseline agents for Quoridor to benchmark your AI model against.
Compatible with your game implementation.
"""
import random
from boardTypes import Direction, WallOrientation, Symbol
from Monto_Carlos_tree_search import MCTS
import numpy as np
import sys
import time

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
    
    while not game_instance.game_over() and move_count < max_moves:
        current_player = game_instance.get_current_player()
        agent = player_agents[current_player.playerID]

        if display_Board:
            BOARD_HEIGHT = 22 # IMPORTANT: Adjust this to the actual number of lines your display_board() prints!

            if not is_first_display:
                # If it's not the first display, move the cursor up to overwrite the old board
                # The \033[F sequence moves the cursor up one line
                sys.stdout.write(f'\033[{BOARD_HEIGHT}F')
                
            
            # Display the board
            print("Player1:", player_agents[Symbol.PLAYER_1].name)
            print("Player2:", player_agents[Symbol.PLAYER_2].name)
            print("Turn:", game_instance.turn_count)
            game_instance.display_board()
            
            # Ensure the output is written to the terminal immediately
            sys.stdout.flush()

            # After the first display, set the flag to false for subsequent updates
            is_first_display = False
            if agent.name != "MCTS":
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
    
    winner = game_instance.get_winner()
    if winner is None:
        return 0  # Draw
    
    # Return 1 if agent1 won, -1 if agent2 won
    if winner.playerID == game_instance.board.players[0].playerID:
        return 1
    else:
        return -1


def benchmark_against_baselines(your_agent, num_games=20, board_size=9, verbose=False):
    """
    Benchmark your AI against all baseline agents.
    
    Args:
        your_agent: Your AI agent (should follow BaselineAgent interface)
        num_games: Number of games to play against each baseline
        board_size: Size of the board
        verbose: Print detailed game info
    
    Returns:
        Dictionary with win rates against each baseline
    """
    from game import Game  # Import your game class
    
    baselines = [
        RandomAgent(),
        ShortestPathAgent(),
        ShortestPathWithBlockingAgent(wall_probability=0.2),
        ShortestPathWithBlockingAgent(wall_probability=0.4),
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
    from game import Game, BOARD_SIZE
    
    print("Testing Baseline Agents\n")
    
    # MCTS Agent setup
    game = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, max_turns=100)
    args = {
        'C': 1.41,
        'num_searches': 1000
    }
    mcts_agent = MCTSAgent(game, args)

    # Play test games
    print("=" * 60)
    print("MCTS vs Random (5 games):")
    print("=" * 60)
    for i in range(5):
        game_instance = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, max_turns=100)
        result = play_match(mcts_agent, RandomAgent(), game_instance, verbose=False, display_Board=True)
        winner = "MCTS" if result == 1 else "Random" if result == -1 else "Draw"
        print(f"  Game {i+1}: {winner} wins")
    
    print("\n" + "=" * 60)
    print("Full benchmark: MCTS agent vs all baselines")
    print("=" * 60)
    benchmark_against_baselines(mcts_agent, num_games=10, board_size=BOARD_SIZE)

