import torch
import torch.multiprocessing as mp
import numpy as np
import random

from quoridor.game import Game
from quoridor.ai.alphazero_mcts import AlphaZeroMCTS
from model import QuoridorNet

def self_play_worker(worker_id, num_games, mcts_searches, model_state_dict, exp_moves):
    """
    Worker function that runs self-play games. Each worker instantiates its own 
    copy of the model to avoid CUDA IPC sharing issues and ensure lock-free 
    parallel inference on the GPU.
    """
    # Import state_to_tensor locally to avoid any circular import issues
    from train import state_to_tensor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Initialize model for this specific worker
    model = QuoridorNet(board_size=9, input_channels=6).to(device)
    model.load_state_dict(model_state_dict)
    model.eval()

    # 2. Setup MCTS arguments
    mcts_args = {
        'C': 1.41,
        'num_searches': mcts_searches,
        'depth_limit': 100,
        'verbose': False,  # Keep console clean
        'random_c': 0.99,
        'add_noise': True,
        'dirichlet_alpha': 0.3
    }
    
    mcts = AlphaZeroMCTS(None, model, mcts_args)
    data = []
    
    for game_idx in range(num_games):
        game = Game(9, 9, 20, 2, max_turns=100)
        mcts.game = game
        game_history = []
        
        while not game.game_over():
            state_tensor = state_to_tensor(game)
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

        # End of game, assign rewards
        winner = game.get_winner()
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

def collect_self_play_data_multiprocess(num_games=10, mcts_searches=200, model=None, exp_moves=10, num_workers=8):
    """
    Spawns multiple processes to generate self-play data in parallel.
    With 8 workers, 50 games are divided so each worker plays ~6 games simultaneously.
    """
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
    with ctx.Pool(num_workers) as pool:
        args_list = [(i, worker_games[i], mcts_searches, model_state_dict, exp_moves) for i in range(num_workers)]
        # This will block until all workers are finished generating their games
        results = pool.starmap(self_play_worker, args_list)
        
    for res in results:
        combined_data.extend(res)
        
    print(f"Successfully generated {len(combined_data)} total states from {num_games} parallel games.")
    return combined_data
