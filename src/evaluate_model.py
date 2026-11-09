import torch
import numpy as np
import time
import os
import copy
import sys
import hashlib
import argparse

from quoridor.game import Game
from quoridor.boardTypes import Direction, WallOrientation, Symbol
from model import QuoridorNet
from train import state_to_tensor, DEVICE, BOARD_SIZE, NUM_CHANNELS

from quoridor.ai.baseline import (
    BaselineAgent, benchmark_against_baselines, play_match,
    RandomAgent, ShortestPathAgent, ShortestPathWithBlockingAgent,
    TryToBeSmartAgent, TryToBeSmartAgentWithRandomBlocking,
    RolloutMCTSAgent
)
from quoridor.ai.alphazero_mcts import AlphaZeroMCTS, AlphaZeroAgent
from quoridor.ai.mcts_multiprocess import MCTS_multiprocess

# Human is player 1, AI is player 2 for interactive play
HUMAN_PLAYER = 1


def get_file_hash(filepath):
    """Computes MD5 hash of a file to check for duplicates."""
    hasher = hashlib.md5()
    try:
        with open(filepath, 'rb') as f:
            for chunk in iter(lambda: f.read(65536), b''):
                hasher.update(chunk)
        return hasher.hexdigest()
    except Exception:
        return None


def resolve_model_path(filepath):
    """
    Finds a model file even if called from root directory or src/ directory.
    """
    if os.path.exists(filepath):
        return filepath
    candidates = [
        filepath,
        os.path.join("models", filepath),
        os.path.join("..", "models", filepath),
        os.path.join("src", filepath),
        os.path.join("..", filepath),
        os.path.join("..", "src", filepath),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return filepath


def load_model(filepath="quoridor_model.pth", required=False):
    """
    Loads a PyTorch QuoridorNet model from the given path, automatically detecting
    architecture (input_channels=6 or 8, and presence of Squeeze-and-Excitation blocks).
    """
    resolved_path = resolve_model_path(filepath)
    if not os.path.exists(resolved_path):
        if required:
            print(f"Error: Could not find model at '{filepath}' (searched '{resolved_path}').")
        return None
    try:
        sd = torch.load(resolved_path, map_location=DEVICE, weights_only=True)
        in_channels = sd['conv_input.weight'].shape[1]
        has_se = any('se.' in k for k in sd.keys())
        model = QuoridorNet(board_size=BOARD_SIZE, input_channels=in_channels, use_se=has_se).to(DEVICE)
        model.load_state_dict(sd)
        model.eval()
        print(f"Successfully loaded model from {resolved_path} ({in_channels} channels, SE={has_se})")
        return model
    except Exception as e:
        if required:
            print(f"Error: Failed to load {resolved_path}: {e}")
        return None


def find_available_models():
    """
    Discovers all available .pth model checkpoints across common project folders
    (models/, src/, root, etc.), ignoring virtual environment paths.
    Returns a sorted list of model dictionaries.
    """
    candidate_dirs = ['.', 'models', '../models', 'src', '../src']
    seen_paths = set()
    models = []

    for d in candidate_dirs:
        if os.path.exists(d) and os.path.isdir(d):
            for filename in os.listdir(d):
                if filename.endswith(".pth") and not filename.startswith("."):
                    full_path = os.path.normpath(os.path.join(d, filename))
                    real_path = os.path.realpath(full_path)
                    if real_path in seen_paths:
                        continue
                    seen_paths.add(real_path)

                    # Extract generation if present
                    gen = None
                    if "gen_" in filename:
                        try:
                            gen_part = filename.split("gen_")[-1].replace(".pth", "")
                            gen = int(gen_part)
                        except ValueError:
                            pass

                    fhash = get_file_hash(real_path)
                    models.append({
                        'path': full_path,
                        'real_path': real_path,
                        'filename': filename,
                        'generation': gen,
                        'hash': fhash
                    })

    # Find matches for current best
    gen_hashes = {m['hash']: m['generation'] for m in models if m['generation'] is not None and m['hash']}
    for m in models:
        if m['filename'] == "quoridor_model.pth":
            matched_gen = gen_hashes.get(m['hash'])
            if matched_gen is not None:
                m['label'] = f"Current Best / Champion ({m['path']}, matches Gen {matched_gen})"
            else:
                m['label'] = f"Current Best / Champion ({m['path']})"
        elif m['generation'] is not None:
            m['label'] = f"Generation {m['generation']} ({m['path']})"
        else:
            m['label'] = f"{m['filename']} ({m['path']})"

    def sort_key(item):
        if item['generation'] is not None:
            return (0, -item['generation'])
        elif item['filename'] == 'quoridor_model.pth':
            return (1, 0)
        else:
            return (2, item['filename'])

    models.sort(key=sort_key)
    return models


def get_short_model_name(filepath):
    """
    Extracts a concise, readable identifier from a model path.
    e.g. 'models/quoridor_model_gen_2.pth' -> 'Gen-2'
         'src/quoridor_model.pth' -> 'Current'
    """
    basename = os.path.basename(filepath)
    if "gen_" in basename:
        gen = basename.split("gen_")[-1].replace(".pth", "")
        return f"Gen-{gen}"
    elif basename == "quoridor_model.pth":
        return "Current"
    else:
        return os.path.splitext(basename)[0]


class NeuralNetAgent(BaselineAgent):
    """
    An agent that plays Quoridor by picking the action with the highest
    probability predicted by the trained neural network policy head.
    """
    def __init__(self, model, name=None):
        super().__init__(name or "NeuralNetwork (Raw)")
        self.model = model

    def select_action(self, game_instance):
        # 1. Get state tensor matching model's expected channels
        model_channels = getattr(self.model, 'input_channels', None)
        state_tensor = state_to_tensor(game_instance, num_channels=model_channels).to(DEVICE)

        # 2. Get predictions
        with torch.inference_mode():
            log_policies, value = self.model(state_tensor)
            policy_probs = torch.exp(log_policies).cpu().numpy()[0]

        # 3. Mask out invalid moves
        neutral_state = game_instance.change_perspective()
        valid_moves = neutral_state.get_valid_moves()

        if not valid_moves:
            return None

        valid_action_indices = [neutral_state.player_action_to_int(m) for m in valid_moves]
        masked_probs = np.zeros_like(policy_probs)
        masked_probs[valid_action_indices] = policy_probs[valid_action_indices]

        sum_probs = np.sum(masked_probs)
        if sum_probs > 0:
            masked_probs /= sum_probs
            best_action_idx = np.argmax(masked_probs)
        else:
            best_action_idx = np.random.choice(valid_action_indices)

        # 4. Convert index to action
        action = neutral_state.int_to_player_action(best_action_idx)
        action = game_instance.change_perspectiv_for_action(action)

        # Double check if action fails path blocking (rotation asymmetry)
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


# AlphaZeroAgent is imported from quoridor.ai.alphazero_mcts above


class OriginalMCTSAgent(BaselineAgent):
    """
    An agent that uses the original random-rollout MCTS.
    """
    def __init__(self, searches=1000):
        super().__init__(f"Original MCTS ({searches})")
        self.searches = searches
        self.args = {
            'C': 1.41,
            'num_searches': searches,
            'depth_limit': 100,
            'verbose': False,
            'random_c': 0.8
        }
        self.mcts = None

    def select_action(self, game_instance):
        if self.mcts is None:
            self.mcts = MCTS_multiprocess(game_instance, self.args)
        else:
            self.mcts.game = game_instance

        neutral_state = game_instance.change_perspective()
        action_probs = self.mcts.search(neutral_state)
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
        else:
            return ('wall', action[1], action[2], action[0])


def create_model_agent(filepath, agent_type="alphazero", num_searches=400, exp_moves=4, custom_name=None):
    """
    Creates an agent (AlphaZero or Raw Policy) from a model checkpoint path.
    """
    model = load_model(filepath, required=True)
    if model is None:
        return None
    short_name = get_short_model_name(filepath)
    if agent_type == "alphazero":
        name = custom_name or f"AlphaZero MCTS ({num_searches}) [{short_name}]"
        return AlphaZeroAgent(model, num_searches=num_searches, exp_moves=exp_moves, name=name)
    elif agent_type == "raw":
        name = custom_name or f"NeuralNet (Raw) [{short_name}]"
        return NeuralNetAgent(model, name=name)
    else:
        raise ValueError(f"Unknown agent_type '{agent_type}'")


def select_model_checkpoint(available_models, prompt="Select model checkpoint:"):
    """
    Interactive selection helper for model checkpoints.
    """
    print(f"\n{prompt}")
    for idx, m in enumerate(available_models):
        print(f"  {idx+1}. {m['label']}")
    print(f"  {len(available_models)+1}. Enter custom file path...")

    choice = input(f"Choice (1-{len(available_models)+1}, default 1): ").strip()
    if not choice:
        choice = "1"
    try:
        choice_idx = int(choice) - 1
        if 0 <= choice_idx < len(available_models):
            return available_models[choice_idx]['path']
        elif choice_idx == len(available_models):
            path = input("Enter path to .pth model file: ").strip()
            resolved = resolve_model_path(path)
            if os.path.exists(resolved):
                return resolved
            else:
                print(f"Error: File '{path}' does not exist.")
                return None
    except ValueError:
        pass
    print("Invalid choice.")
    return None


def configure_agent(available_models, role="Primary", default_searches=400):
    """
    Guides user through:
      Step 1: Select whether to use MCTS search or not (and searches count if MCTS).
      Step 2: Select what model / algorithm should be used (either for MCTS simulation or direct play).
    Returns: (agent, model_path_or_None)
    """
    print(f"\n{'='*55}")
    print(f"       Configure {role} Agent")
    print(f"{'='*55}")
    print("Step 1: Do you want to use MCTS search?")
    print("  1. Yes - With MCTS (Lookahead tree search)")
    print("  2. No  - Without MCTS (Direct play, immediate response)")

    mcts_choice = input("Choice (1-2, default 1): ").strip()
    use_mcts = (mcts_choice != "2")

    searches = default_searches
    if use_mcts:
        s_in = input(f"Number of searches for MCTS (default {default_searches}): ").strip()
        searches = int(s_in) if s_in else default_searches
        mode_desc = f"with MCTS ({searches} searches)"
    else:
        mode_desc = "without MCTS (direct play)"

    print(f"\nStep 2: Select which model / algorithm should be used {mode_desc}:")
    print("  1. Trained Neural Network (AlphaZero policy/value head)")
    print("  2. TryToBeSmartAgentWithRandomBlocking (Your New Algorithm)")
    print("  3. TryToBeSmartAgent")
    print("  4. ShortestPathWithBlockingAgent (wall_prob=0.4)")
    print("  5. ShortestPathAgent")
    print("  6. RandomAgent")

    model_choice = input("Choice (1-6, default 1): ").strip()
    if not model_choice:
        model_choice = "1"

    if model_choice == "1":
        model_path = select_model_checkpoint(available_models, prompt=f"Select neural network checkpoint for {role} Agent:")
        if not model_path:
            return None, None
        agent_type = "alphazero" if use_mcts else "raw"
        agent = create_model_agent(model_path, agent_type=agent_type, num_searches=searches)
        return agent, model_path

    elif model_choice == "2":
        base = TryToBeSmartAgentWithRandomBlocking()
        agent = RolloutMCTSAgent(base, num_searches=searches) if use_mcts else base
        return agent, None

    elif model_choice == "3":
        base = TryToBeSmartAgent()
        agent = RolloutMCTSAgent(base, num_searches=searches) if use_mcts else base
        return agent, None

    elif model_choice == "4":
        base = ShortestPathWithBlockingAgent(wall_probability=0.4)
        agent = RolloutMCTSAgent(base, num_searches=searches) if use_mcts else base
        return agent, None

    elif model_choice == "5":
        base = ShortestPathAgent()
        agent = RolloutMCTSAgent(base, num_searches=searches) if use_mcts else base
        return agent, None

    elif model_choice == "6":
        base = RandomAgent()
        agent = RolloutMCTSAgent(base, num_searches=searches) if use_mcts else base
        return agent, None

    else:
        print("Invalid choice.")
        return None, None



def run_evaluation(primary_agent, opponents, num_games=10, show_board=False):
    """
    Plays matches between primary_agent and each opponent in opponents list,
    alternating Player 1 and Player 2 turns to ensure fairness.
    Prints individual match logs and a consolidated summary scoreboard.
    """
    print(f"\nEvaluating {primary_agent.name} against {len(opponents)} opponent(s).")
    summary_results = []

    for opp in opponents:
        print(f"\n{'='*65}")
        print(f"Playing {num_games} matches: {primary_agent.name} vs {opp.name}")
        print(f"{'='*65}")
        wins, losses, draws = 0, 0, 0
        p1_wins, p2_wins = 0, 0

        for i in range(num_games):
            print(f"Match {i+1}/{num_games}... ", end="", flush=True)
            game = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, 100)

            if i % 2 == 0:
                # primary_agent is P1, opp is P2
                res = play_match(primary_agent, opp, game, verbose=False, display_Board=show_board)
                if res == 1:
                    wins += 1; p1_wins += 1; print(f"{primary_agent.name} (P1) won")
                elif res == -1:
                    losses += 1; p2_wins += 1; print(f"{opp.name} (P2) won")
                else:
                    draws += 1; print("Draw")
            else:
                # opp is P1, primary_agent is P2
                res = play_match(opp, primary_agent, game, verbose=False, display_Board=show_board)
                if res == -1:
                    wins += 1; p2_wins += 1; print(f"{primary_agent.name} (P2) won")
                elif res == 1:
                    losses += 1; p1_wins += 1; print(f"{opp.name} (P1) won")
                else:
                    draws += 1; print("Draw")

        win_rate = (wins / num_games) * 100 if num_games > 0 else 0
        print(f"\nResults vs {opp.name}:")
        print(f"  {primary_agent.name} Wins: {wins}/{num_games} ({win_rate:.1f}%) | Losses: {losses} | Draws: {draws}")

        total_decisive = p1_wins + p2_wins
        p1_pct = (p1_wins / total_decisive * 100) if total_decisive > 0 else 0.0
        print(f"  First-move statistics: Player 1 (starting) won {p1_wins} ({p1_pct:.1f}%) | Player 2 won {p2_wins}")

        summary_results.append({
            'opponent': opp.name,
            'games': num_games,
            'wins': wins,
            'losses': losses,
            'draws': draws,
            'win_rate': win_rate,
            'p1_wins': p1_wins,
            'p2_wins': p2_wins,
        })

    # Consolidated scoreboard if multiple opponents played
    if len(opponents) > 1:
        print("\n" + "=" * 80)
        print("                               EVALUATION SUMMARY")
        print("=" * 80)
        print(f"Primary Agent: {primary_agent.name}")
        print("-" * 80)
        print(f"{'Opponent':<42} {'Games':>6} {'Wins':>6} {'Losses':>6} {'Draws':>6} {'Win Rate':>10}")
        print("-" * 80)
        tot_games, tot_wins, tot_losses, tot_draws = 0, 0, 0, 0
        tot_p1, tot_p2 = 0, 0
        for r in summary_results:
            print(f"{r['opponent']:<42} {r['games']:>6} {r['wins']:>6} {r['losses']:>6} {r['draws']:>6} {r['win_rate']:>9.1f}%")
            tot_games += r['games']
            tot_wins += r['wins']
            tot_losses += r['losses']
            tot_draws += r['draws']
            tot_p1 += r['p1_wins']
            tot_p2 += r['p2_wins']
        print("-" * 80)
        overall_wr = (tot_wins / tot_games * 100) if tot_games > 0 else 0.0
        print(f"{'TOTAL':<42} {tot_games:>6} {tot_wins:>6} {tot_losses:>6} {tot_draws:>6} {overall_wr:>9.1f}%")
        tot_decisive = tot_p1 + tot_p2
        p1_rate = (tot_p1 / tot_decisive * 100) if tot_decisive > 0 else 0.0
        print(f"First-player stats: P1 (starting player) won {tot_p1}/{tot_decisive} ({p1_rate:.1f}%) | Player 2 won {tot_p2}")
        print("=" * 80 + "\n")


def play_interactively(agent):
    """
    Play Quoridor in the terminal: Human (Player 1) vs AI (Player 2).
    """
    quoridor = Game(BOARD_SIZE, BOARD_SIZE, 20, 2, 100)

    print(f"\nYou are Player 1. The AI ({agent.name}) is Player 2.")
    print("Commands:")
    print("  Move: up/u, down/d, left/l, right/r, ju, jd, jl, jr, jul, jur, jdl, jdr")
    print("  Wall: wh 1a (horizontal at 1A), wv 1a (vertical at 1A)")
    print("------------------------------\n")

    while not quoridor.game_over():
        quoridor.display_board()
        current_player = quoridor.get_current_player()
        print(f"Current player: {current_player.playerID.value}, Walls remaining: {current_player.walls}, Turn: {quoridor.turn_count}")
        print("Player 1 has", quoridor.shortest_path_to_win(quoridor.board.players[0]), "moves to win")
        print("Player 2 has", quoridor.shortest_path_to_win(quoridor.board.players[1]), "moves to win")

        if current_player.playerID.value == str(HUMAN_PLAYER):
            # --- HUMAN TURN ---
            move_input = input("Enter your move (e.g., 'up', 'wh 1a'): ").strip().lower()
            direction_map = {
                'up': Direction.UP, 'u': Direction.UP,
                'down': Direction.DOWN, 'd': Direction.DOWN,
                'left': Direction.LEFT, 'l': Direction.LEFT,
                'right': Direction.RIGHT, 'r': Direction.RIGHT,
                'jump_up': Direction.JUMP_UP, 'ju': Direction.JUMP_UP,
                'jump_down': Direction.JUMP_DOWN, 'jd': Direction.JUMP_DOWN,
                'jump_left': Direction.JUMP_LEFT, 'jl': Direction.JUMP_LEFT,
                'jump_right': Direction.JUMP_RIGHT, 'jr': Direction.JUMP_RIGHT,
                'jump_up_left': Direction.JUMP_UP_LEFT, 'jul': Direction.JUMP_UP_LEFT,
                'jump_up_right': Direction.JUMP_UP_RIGHT, 'jur': Direction.JUMP_UP_RIGHT,
                'jump_down_left': Direction.JUMP_DOWN_LEFT, 'jdl': Direction.JUMP_DOWN_LEFT,
                'jump_down_right': Direction.JUMP_DOWN_RIGHT, 'jdr': Direction.JUMP_DOWN_RIGHT
            }

            if move_input in direction_map:
                if not quoridor.move_player(direction_map[move_input]):
                    print("Invalid move. Try again.")
                    continue
            elif move_input.startswith('w'):
                try:
                    parts = move_input.split()
                    orientation_str = parts[0][1] # 'h' or 'v'
                    pos_str = parts[1].upper() # '1A'

                    row_str = ''.join(filter(str.isdigit, pos_str))
                    col_char = ''.join(filter(str.isalpha, pos_str))

                    row = int(row_str) - 1
                    col = ord(col_char) - ord('A')

                    orientation = WallOrientation.HORIZONTAL if orientation_str == 'h' else WallOrientation.VERTICAL

                    if not quoridor.place_wall(col, row, orientation):
                        print("Invalid wall placement. Try again.")
                        continue
                except (IndexError, ValueError):
                    print("Invalid wall input format. Use 'wh 1a' or 'wv 1a'.")
                    continue
            else:
                print("Invalid input.")
                continue

        else:
            # --- AI TURN ---
            start_time = time.time()
            action_tuple = agent.select_action(quoridor)

            if action_tuple:
                action_type = action_tuple[0]
                if action_type == 'move':
                    action = action_tuple[1]
                else: # wall
                    action = (action_tuple[3], action_tuple[1], action_tuple[2])

                quoridor.player_action(action)
                print(f"AI chose: {action}")
            else:
                print("AI had no valid moves.")

            end_time = time.time()
            print(f"AI took {end_time - start_time :.4f} seconds")

        quoridor.next_turn()

    winner = quoridor.get_winner()
    quoridor.display_board()
    print("Game over!")
    if winner:
        print(f"Player {winner.playerID.value} has won!")
    else:
        print("The game is a draw!")


def interactive_menu():
    """Interactive console UI for pitting models and baselines against each other."""
    available_models = find_available_models()

    print("\n" + "=" * 65)
    print("           Quoridor AI Evaluation & Match Arena")
    print("=" * 65)

    if available_models:
        print("\nDiscovered model checkpoint(s):")
        for idx, m in enumerate(available_models):
            print(f"  [{idx+1}] {m['label']}")
    else:
        print("\nNo trained .pth models detected in models/ or src/.")

    # 1. Configure Primary Agent
    primary_agent, primary_model_path = configure_agent(available_models, role="Primary", default_searches=400)
    if not primary_agent:
        return

    print("\n" + "=" * 65)
    print("Select the OPPONENT(S):")
    print("1. Configure another Agent (Choose MCTS vs No-MCTS, then choose model/algorithm)")
    print("2. All Other Neural Network Generations (Gauntlet/Tournament)")
    print("3. All Classical Baselines (Direct heuristics without MCTS)")
    print("4. All Classical Baselines WITH MCTS (50 searches each)")
    print("5. Play interactively (Human vs Agent)")
    print("6. Itself (Self-Play)")

    opp_choice = input("Enter choice (1-6, default 1): ").strip()
    if not opp_choice:
        opp_choice = "1"

    if opp_choice == "5":
        play_interactively(primary_agent)
        return

    opponents = []

    if opp_choice == "1":
        opp_agent, _ = configure_agent(available_models, role="Opponent", default_searches=400)
        if opp_agent:
            opponents = [opp_agent]

    elif opp_choice == "2":
        # Gauntlet against all distinct other models
        print("\n--- Configure Opponent Model Generations ---")
        print("Step 1: Do you want opponent models to use MCTS search?")
        print("  1. Yes - With MCTS (AlphaZero-guided search, default)")
        print("  2. No  - Without MCTS (Raw neural network policy head only)")
        opp_mcts_choice = input("Choice (1-2, default 1): ").strip()
        opp_use_mcts = (opp_mcts_choice != "2")

        if opp_use_mcts:
            opp_s_in = input("Number of searches for opponent MCTS (default 400): ").strip()
            opp_searches = int(opp_s_in) if opp_s_in else 400
            opp_agent_type = "alphazero"
        else:
            opp_agent_type = "raw"
            opp_searches = 400

        primary_hash = get_file_hash(primary_model_path) if primary_model_path else None
        seen_hashes = set([primary_hash]) if primary_hash else set()

        for m in available_models:
            if m['hash'] and m['hash'] in seen_hashes:
                continue
            if primary_model_path and os.path.realpath(m['path']) == os.path.realpath(primary_model_path):
                continue
            if m['hash']:
                seen_hashes.add(m['hash'])
            opp_agent = create_model_agent(m['path'], agent_type=opp_agent_type, num_searches=opp_searches)
            if opp_agent:
                opponents.append(opp_agent)

        if not opponents:
            print("No other distinct model generations found to compete against!")
            return

    elif opp_choice == "3":
        baselines = [
            RandomAgent(),
            ShortestPathAgent(),
            ShortestPathWithBlockingAgent(wall_probability=0.2),
            ShortestPathWithBlockingAgent(wall_probability=0.4),
            TryToBeSmartAgent(),
            TryToBeSmartAgentWithRandomBlocking(),
        ]
        opponents = [b for b in baselines if b.name != primary_agent.name]

    elif opp_choice == "4":
        s_in = input("Number of searches for MCTS baselines (default 50): ").strip()
        b_searches = int(s_in) if s_in else 50
        baselines = [
            RolloutMCTSAgent(RandomAgent(), num_searches=b_searches),
            RolloutMCTSAgent(ShortestPathAgent(), num_searches=b_searches),
            RolloutMCTSAgent(ShortestPathWithBlockingAgent(wall_probability=0.2), num_searches=b_searches),
            RolloutMCTSAgent(ShortestPathWithBlockingAgent(wall_probability=0.4), num_searches=b_searches),
            RolloutMCTSAgent(TryToBeSmartAgent(), num_searches=b_searches),
            RolloutMCTSAgent(TryToBeSmartAgentWithRandomBlocking(), num_searches=b_searches),
        ]
        opponents = [b for b in baselines if b.name != primary_agent.name]

    elif opp_choice == "6":
        opp_clone = copy.deepcopy(primary_agent)
        opp_clone.name = f"{primary_agent.name} (Clone)"
        opponents = [opp_clone]
    else:
        print("Invalid opponent choice.")
        return

    if not opponents:
        return

    try:
        num_games = int(input("\nNumber of games to play per opponent (default 10): ").strip() or "10")
    except ValueError:
        num_games = 10

    show_board = input("Show board during matches? (y/n, default n): ").strip().lower() == 'y'

    run_evaluation(primary_agent, opponents, num_games=num_games, show_board=show_board)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quoridor AI Evaluation & Match Arena: Play different model versions and baselines against each other."
    )
    parser.add_argument("--model1", type=str, default=None,
                        help="Path to primary model .pth checkpoint (default: quoridor_model.pth or interactive)")
    parser.add_argument("--model2", type=str, default=None,
                        help="Path to opponent model .pth checkpoint for head-to-head matches")
    parser.add_argument("--all-models", action="store_true",
                        help="Pit model1 against all other available model generations")
    parser.add_argument("--baselines", action="store_true",
                        help="Pit model1 against all classical heuristic baselines")
    parser.add_argument("--opponent", type=str, default=None,
                        choices=["random", "shortest_path", "blocking_02", "blocking_04", "try_to_be_smart", "smart_blocking", "mcts"],
                        help="Evaluate model1 against a specific baseline agent")
    parser.add_argument("--games", type=int, default=10,
                        help="Number of games to play per opponent (default: 10)")
    parser.add_argument("--searches", type=int, default=400,
                        help="Number of AlphaZero MCTS searches for primary model (default: 400)")
    parser.add_argument("--searches2", type=int, default=None,
                        help="Number of AlphaZero MCTS searches for opponent model (defaults to --searches)")
    parser.add_argument("--raw1", action="store_true",
                        help="Use raw neural net policy head (no search) for model 1")
    parser.add_argument("--raw2", action="store_true",
                        help="Use raw neural net policy head (no search) for model 2")
    parser.add_argument("--human", action="store_true",
                        help="Play interactively as human against model1")
    parser.add_argument("--show-board", action="store_true",
                        help="Display board after every turn")
    parser.add_argument("--list-models", action="store_true",
                        help="List all discovered model checkpoints and exit")
    parser.add_argument("--interactive", action="store_true",
                        help="Force interactive terminal menu")
    return parser.parse_args()


def run_cli(args):
    """Executes evaluation configured via command line arguments."""
    available_models = find_available_models()

    if args.list_models:
        print("\nDiscovered model checkpoints:")
        if not available_models:
            print("  No .pth models found.")
        for idx, m in enumerate(available_models):
            print(f"  [{idx+1}] {m['label']} (Hash: {m['hash'][:8] if m['hash'] else 'N/A'})")
        return

    # Determine Model 1
    model1_path = args.model1
    if model1_path is None:
        if available_models:
            model1_path = available_models[0]['path']
        else:
            model1_path = "quoridor_model.pth"

    agent1_type = "raw" if args.raw1 else "alphazero"
    primary_agent = create_model_agent(model1_path, agent_type=agent1_type, num_searches=args.searches)
    if primary_agent is None:
        return

    if args.human:
        play_interactively(primary_agent)
        return

    opponents = []
    searches2 = args.searches2 or args.searches
    agent2_type = "raw" if args.raw2 else "alphazero"

    if args.model2:
        opp_agent = create_model_agent(args.model2, agent_type=agent2_type, num_searches=searches2)
        if opp_agent:
            opponents.append(opp_agent)

    elif args.all_models:
        m1_hash = get_file_hash(resolve_model_path(model1_path))
        seen_hashes = set([m1_hash]) if m1_hash else set()

        for m in available_models:
            if m['hash'] and m['hash'] in seen_hashes:
                continue
            if os.path.realpath(m['path']) == os.path.realpath(resolve_model_path(model1_path)):
                continue
            if m['hash']:
                seen_hashes.add(m['hash'])
            opp_agent = create_model_agent(m['path'], agent_type=agent2_type, num_searches=searches2)
            if opp_agent:
                opponents.append(opp_agent)

        if not opponents:
            print("No other distinct model generations found to compete against!")
            return

    elif args.baselines:
        opponents = [
            RandomAgent(),
            ShortestPathAgent(),
            ShortestPathWithBlockingAgent(wall_probability=0.2),
            ShortestPathWithBlockingAgent(wall_probability=0.4),
            TryToBeSmartAgent(),
            TryToBeSmartAgentWithRandomBlocking(),
        ]

    elif args.opponent:
        mapping = {
            "random": RandomAgent(),
            "shortest_path": ShortestPathAgent(),
            "blocking_02": ShortestPathWithBlockingAgent(wall_probability=0.2),
            "blocking_04": ShortestPathWithBlockingAgent(wall_probability=0.4),
            "try_to_be_smart": TryToBeSmartAgent(),
            "smart_blocking": TryToBeSmartAgentWithRandomBlocking(),
            "mcts": OriginalMCTSAgent(1000)
        }
        opponents = [mapping[args.opponent]]

    else:
        # If model1 was specified but no opponent, default to all models if available or baselines
        print("No opponent specified. Comparing against all available models...")
        m1_hash = get_file_hash(resolve_model_path(model1_path))
        for m in available_models:
            if m['hash'] and m['hash'] != m1_hash:
                opp_agent = create_model_agent(m['path'], agent_type="alphazero", num_searches=searches2)
                if opp_agent:
                    opponents.append(opp_agent)
        if not opponents:
            print("No other model generations found; testing against baselines...")
            opponents = [
                ShortestPathWithBlockingAgent(wall_probability=0.4),
                TryToBeSmartAgentWithRandomBlocking(),
            ]

    run_evaluation(primary_agent, opponents, num_games=args.games, show_board=args.show_board)


def main():
    args = parse_args()
    # If no flags passed or --interactive specified, run interactive UI
    if len(sys.argv) == 1 or args.interactive:
        interactive_menu()
    else:
        run_cli(args)


if __name__ == "__main__":
    main()
