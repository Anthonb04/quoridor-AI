import torch
import torch.multiprocessing as mp
import numpy as np
import random
import time
import traceback

from quoridor.game import Game
from quoridor.boardTypes import Symbol
from quoridor.ai.alphazero_mcts import AlphaZeroMCTS
from model import QuoridorNet

def self_play_worker(worker_id, num_games, mcts_searches, model_state_dict, exp_moves, progress_queue=None):
    """
    Worker function that runs self-play games. Each worker instantiates its own 
    copy of the model to avoid CUDA IPC sharing issues and ensure lock-free 
    parallel inference on the GPU.
    """
    try:
        # Prevent intra-op thread contention across parallel workers
        torch.set_num_threads(1)

        # Import state_to_tensor locally to avoid any circular import issues
        from train import state_to_tensor

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 1. Initialize model for this specific worker (auto-detect channels & SE)
        in_channels = model_state_dict['conv_input.weight'].shape[1]
        has_se = any('se.' in k for k in model_state_dict.keys())
        model = QuoridorNet(board_size=9, input_channels=in_channels, use_se=has_se).to(device)
        model.load_state_dict(model_state_dict)
        model.eval()

        # 2. Setup MCTS arguments
        mcts_args = {
            'C': 1.41,
            'num_searches': mcts_searches,
            'depth_limit': 100,
            'verbose': False,  # Keep console clean
            'random_c': 0.99,
            'add_noise': True
        }
        
        mcts = AlphaZeroMCTS(None, model, mcts_args)
        data = []
        
        for game_idx in range(num_games):
            game = Game(9, 9, 20, 2, max_turns=100)
            mcts.game = game
            game_history = []
            
            # Initial turn notification for the dashboard
            if progress_queue is not None:
                progress_queue.put(('turn', worker_id, game_idx + 1, num_games, 0))

            while not game.game_over():
                state_tensor = state_to_tensor(game, num_channels=in_channels)
                active_player = game.get_current_player()
                active_id = active_player.playerID

                # AlphaZero MCTS search from neutral perspective
                neutral_state = game.change_perspective()
                policy_probs = mcts.search(neutral_state)
                
                game_history.append((state_tensor, policy_probs, active_id))

                # Exploration vs Exploitation
                if game.turn_count < exp_moves:
                    probs_sum = np.sum(policy_probs)
                    if probs_sum > 0:
                        normalized_probs = policy_probs / probs_sum
                        action_idx = np.random.choice(len(policy_probs), p=normalized_probs)
                    else:
                        action_idx = np.random.choice(len(policy_probs))
                else:
                    action_idx = np.argmax(policy_probs)
                    
                action = game.int_to_player_action(action_idx)
                action = game.change_perspectiv_for_action(action)
                
                # Double check if action fails path blocking
                test_game = game.clone()
                try:
                    test_game.player_action(action)
                except RuntimeError:
                    action = game.shortest_path_to_win_next_move(game.get_current_player())
                    
                game.player_action(action)
                game.next_turn()

                # Stream live turn updates to the dashboard
                if progress_queue is not None:
                    progress_queue.put(('turn', worker_id, game_idx + 1, num_games, game.turn_count))

            # End of game, assign rewards
            winner = game.get_winner()
            winner_val = 0
            if winner is not None:
                winner_val = 1 if winner.playerID == Symbol.PLAYER_1 else 2

            if progress_queue is not None:
                progress_queue.put(('game_done', worker_id, game_idx + 1, num_games, winner_val))
            else:
                print(f"Worker {worker_id}: Game {game_idx + 1}/{num_games} finished. Winner: {winner.playerID.value if winner else 'Draw'}")
            
            total_moves = len(game_history)
            
            # Calculate distance advantage if draw / timeout
            draw_margin = 0.0
            if winner is None:
                p1 = game.board.players[0]
                p2 = game.board.players[1]
                d1 = game.shortest_path_to_win(p1)
                d2 = game.shortest_path_to_win(p2)
                tot = d1 + d2
                if tot > 0:
                    draw_margin = (d2 - d1) / tot  # positive if p1 closer

            for turn_index, (st, pol, a_id) in enumerate(game_history):
                discount = 0.99 ** (total_moves - turn_index - 1)
                if winner is not None:
                    if winner.playerID == a_id:
                        value = 1.0 * discount
                    else:
                        value = -1.0 * discount
                else:
                    p1 = game.board.players[0]
                    player_margin = draw_margin if a_id == p1.playerID else -draw_margin
                    # Scale by 0.8 so that reaching the goal (1.0) is strictly superior
                    value = (0.8 * player_margin) * discount
                data.append((st, pol, value))
                
        return data

    except Exception as e:
        traceback.print_exc()
        if progress_queue is not None:
            try:
                progress_queue.put(('error', worker_id, str(e)))
            except Exception:
                pass
        raise

def collect_self_play_data_multiprocess(num_games=10, mcts_searches=400, model=None, exp_moves=10, num_workers=8, dashboard=None):
    """
    Spawns multiple processes to generate self-play data in parallel.
    With 8 workers, 50 games are divided so each worker plays ~6 games simultaneously.
    If dashboard is provided, streams progress updates live to the dashboard.
    """
    if dashboard is None:
        print(f"Starting {num_workers} parallel workers to generate {num_games} games...")
    
    # 1. Pull the model weights to CPU memory so they can be securely passed to worker processes
    model.eval()
    model_state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
    
    # 2. Divide the games evenly across workers
    base_games = num_games // num_workers
    extra_games = num_games % num_workers
    worker_games = [base_games + (1 if i < extra_games else 0) for i in range(num_workers)]
    
    # 3. Create a spawn context. Spawn is required for PyTorch + CUDA multiprocessing.
    ctx = mp.get_context('spawn')
    
    # 4. Launch workers in parallel
    combined_data = []

    if dashboard is not None:
        manager = ctx.Manager()
        progress_queue = manager.Queue()
        with ctx.Pool(num_workers) as pool:
            args_list = [(i, worker_games[i], mcts_searches, model_state_dict, exp_moves, progress_queue) for i in range(num_workers)]
            async_res = pool.starmap_async(self_play_worker, args_list)
            while not async_res.ready():
                while not progress_queue.empty():
                    msg = progress_queue.get()
                    ev_type = msg[0]
                    if ev_type == 'turn':
                        _, wid, g_idx, tot_g, turn = msg
                        dashboard.update_worker_turn(wid, g_idx, tot_g, turn)
                    elif ev_type == 'game_done':
                        _, wid, g_idx, tot_g, win_v = msg
                        dashboard.update_self_play(wid, g_idx, tot_g, win_v)
                    elif ev_type == 'error':
                        _, wid, err_str = msg
                        dashboard.set_worker_error(wid, err_str)
                dashboard.tick()
                time.sleep(0.1)

            # Drain any remaining progress updates
            while not progress_queue.empty():
                msg = progress_queue.get()
                ev_type = msg[0]
                if ev_type == 'turn':
                    _, wid, g_idx, tot_g, turn = msg
                    dashboard.update_worker_turn(wid, g_idx, tot_g, turn)
                elif ev_type == 'game_done':
                    _, wid, g_idx, tot_g, win_v = msg
                    dashboard.update_self_play(wid, g_idx, tot_g, win_v)
                elif ev_type == 'error':
                    _, wid, err_str = msg
                    dashboard.set_worker_error(wid, err_str)
            results = async_res.get()
    else:
        with ctx.Pool(num_workers) as pool:
            args_list = [(i, worker_games[i], mcts_searches, model_state_dict, exp_moves, None) for i in range(num_workers)]
            results = pool.starmap(self_play_worker, args_list)
        
    for res in results:
        combined_data.extend(res)
        
    if dashboard is not None:
        dashboard.finish_self_play(len(combined_data))
    else:
        print(f"Successfully generated {len(combined_data)} total states from {num_games} parallel games.")
    return combined_data


def eval_match_worker(worker_id, num_games, candidate_state_dict, best_state_dict, num_searches, start_offset, verbose=True):
    """
    Worker function that plays evaluation matches between candidate and champion models in parallel.
    """
    torch.set_num_threads(1)
    from quoridor.ai.alphazero_mcts import AlphaZeroAgent
    from quoridor.ai.baseline import play_match
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    cand_channels = candidate_state_dict['conv_input.weight'].shape[1]
    cand_se = any('se.' in k for k in candidate_state_dict.keys())
    cand_model = QuoridorNet(board_size=9, input_channels=cand_channels, use_se=cand_se).to(device)
    cand_model.load_state_dict(candidate_state_dict)
    cand_model.eval()
    
    best_channels = best_state_dict['conv_input.weight'].shape[1]
    best_se = any('se.' in k for k in best_state_dict.keys())
    best_model = QuoridorNet(board_size=9, input_channels=best_channels, use_se=best_se).to(device)
    best_model.load_state_dict(best_state_dict)
    best_model.eval()
    
    cand_agent = AlphaZeroAgent(cand_model, num_searches=num_searches)
    cand_agent.name = "Candidate Model"
    
    best_agent = AlphaZeroAgent(best_model, num_searches=num_searches)
    best_agent.name = "Best Model"
    
    cand_wins, losses, draws = 0, 0, 0
    
    for i in range(num_games):
        game = Game(9, 9, 20, 2, max_turns=100)
        game_num = start_offset + i
        
        # Fair turn alternation: alternate starting player (P1 vs P2)
        if game_num % 2 == 0:
            res = play_match(cand_agent, best_agent, game, verbose=False)
            if res == 1:
                cand_wins += 1
            elif res == -1:
                losses += 1
            else:
                draws += 1
        else:
            res = play_match(best_agent, cand_agent, game, verbose=False)
            if res == -1:
                cand_wins += 1
            elif res == 1:
                losses += 1
            else:
                draws += 1
                
        if verbose:
            print(f"Eval Worker {worker_id}: Finished Game {i+1}/{num_games} (Match game #{game_num+1})")
        
    return cand_wins, losses, draws


def eval_baseline_match_worker(worker_id, num_games, candidate_state_dict, baseline_agent_name, num_searches, start_offset, verbose=True):
    """
    Worker function that plays evaluation matches between candidate model and a baseline agent (e.g. TryToBeSmartAgent).
    """
    torch.set_num_threads(1)
    from quoridor.ai.alphazero_mcts import AlphaZeroAgent
    from quoridor.ai.baseline import play_match, TryToBeSmartAgent, TryToBeSmartAgentWithRandomBlocking
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    cand_channels = candidate_state_dict['conv_input.weight'].shape[1]
    cand_se = any('se.' in k for k in candidate_state_dict.keys())
    cand_model = QuoridorNet(board_size=9, input_channels=cand_channels, use_se=cand_se).to(device)
    cand_model.load_state_dict(candidate_state_dict)
    cand_model.eval()
    
    cand_agent = AlphaZeroAgent(cand_model, num_searches=num_searches)
    cand_agent.name = "Candidate Model"
    
    if baseline_agent_name == "TryToBeSmartWithRandomBlocking":
        baseline_agent = TryToBeSmartAgentWithRandomBlocking()
    else:
        baseline_agent = TryToBeSmartAgent()
        
    cand_wins, losses, draws = 0, 0, 0
    
    for i in range(num_games):
        game = Game(9, 9, 20, 2, max_turns=100)
        game_num = start_offset + i
        
        # Fair turn alternation: alternate starting player (P1 vs P2)
        if game_num % 2 == 0:
            res = play_match(cand_agent, baseline_agent, game, verbose=False)
            if res == 1:
                cand_wins += 1
            elif res == -1:
                losses += 1
            else:
                draws += 1
        else:
            res = play_match(baseline_agent, cand_agent, game, verbose=False)
            if res == -1:
                cand_wins += 1
            elif res == 1:
                losses += 1
            else:
                draws += 1
                
        if verbose:
            print(f"Baseline Eval Worker {worker_id}: Finished Game {i+1}/{num_games} (Match game #{game_num+1})")
        
    return cand_wins, losses, draws


def evaluate_against_baseline_multiprocess(candidate_model, baseline_agent_name="TryToBeSmart", games=10, num_searches=400, num_workers=10, verbose=True):
    """
    Pits candidate_model against a classical baseline agent across parallel worker processes.
    Returns: (candidate_wins, losses, draws)
    """
    actual_workers = min(num_workers, games)
    if verbose:
        print(f"\n--- Evaluating Candidate Model vs {baseline_agent_name} ({games} games using {actual_workers} parallel workers) ---")
    
    candidate_model.eval()
    candidate_state_dict = {k: v.cpu() for k, v in candidate_model.state_dict().items()}
    
    # Evenly divide matches across parallel workers
    base_games = games // actual_workers
    extra_games = games % actual_workers
    worker_games = [base_games + (1 if i < extra_games else 0) for i in range(actual_workers)]
    
    start_offsets = []
    curr = 0
    for g in worker_games:
        start_offsets.append(curr)
        curr += g
        
    ctx = mp.get_context('spawn')
    with ctx.Pool(actual_workers) as pool:
        args_list = [
            (i, worker_games[i], candidate_state_dict, baseline_agent_name, num_searches, start_offsets[i], verbose)
            for i in range(actual_workers)
        ]
        results = pool.starmap(eval_baseline_match_worker, args_list)
        
    total_wins = sum(r[0] for r in results)
    total_losses = sum(r[1] for r in results)
    total_draws = sum(r[2] for r in results)
    
    if verbose:
        print(f"\nParallel Baseline Evaluation Complete: Candidate Wins: {total_wins}, Losses: {total_losses}, Draws: {total_draws}")
    return total_wins, total_losses, total_draws


def evaluate_models_multiprocess(candidate_model, best_model, games=20, num_searches=400, num_workers=10, verbose=True):
    """
    Pits candidate_model against best_model using parallel worker processes.
    Reduces evaluation time by ~10x (from 35 minutes down to ~3 minutes).
    Returns: (candidate_wins, losses, draws)
    """
    actual_workers = min(num_workers, games)
    if verbose:
        print(f"\n--- Evaluating Candidate Model vs Best Model ({games} games using {actual_workers} parallel workers) ---")
    
    candidate_model.eval()
    best_model.eval()
    candidate_state_dict = {k: v.cpu() for k, v in candidate_model.state_dict().items()}
    best_state_dict = {k: v.cpu() for k, v in best_model.state_dict().items()}
    
    # Evenly divide matches across parallel workers
    base_games = games // actual_workers
    extra_games = games % actual_workers
    worker_games = [base_games + (1 if i < extra_games else 0) for i in range(actual_workers)]
    
    start_offsets = []
    curr = 0
    for g in worker_games:
        start_offsets.append(curr)
        curr += g
        
    ctx = mp.get_context('spawn')
    with ctx.Pool(actual_workers) as pool:
        args_list = [
            (i, worker_games[i], candidate_state_dict, best_state_dict, num_searches, start_offsets[i], verbose)
            for i in range(actual_workers)
        ]
        results = pool.starmap(eval_match_worker, args_list)
        
    total_wins = sum(r[0] for r in results)
    total_losses = sum(r[1] for r in results)
    total_draws = sum(r[2] for r in results)
    
    if verbose:
        print(f"\nParallel Evaluation Complete: Candidate Wins: {total_wins}, Losses: {total_losses}, Draws: {total_draws}")
    return total_wins, total_losses, total_draws
