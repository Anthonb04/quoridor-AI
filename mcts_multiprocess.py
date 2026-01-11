import multiprocessing
import numpy as np
from Monto_Carlos_tree_search import MCTS
import sys

def worker_search(game, state, args):
    """
    A worker function that runs MCTS search for a given number of iterations.
    It returns the approximate visit counts for each action from the root.
    """
    # Each worker gets its own MCTS instance.
    mcts = MCTS(game, args)
    
    # We run a standard search in this process.
    action_probs = mcts.search(state)
    
    # The number of searches performed by this worker.
    num_searches = args.get('num_searches', 0)
    
    # We convert the probabilities back to approximate visit counts.
    # This is because we need to sum the visit counts from all processes
    # to get a meaningful result.
    visit_counts = action_probs * num_searches
    return visit_counts

class MCTS_multiprocess:
    """
    A parallelized version of the MCTS search using multiprocessing.
    """
    def __init__(self, game, args):
        self.game = game
        self.args = args
        # Use all available CPU cores.
        self.num_processes = multiprocessing.cpu_count()
        #print(f"Using {self.num_processes} processes for MCTS.", file=sys.stderr)

    def search(self, state):
        """
        Runs MCTS search in parallel using a pool of worker processes.
        """
        
        # The total number of searches is divided among the worker processes.
        searches_per_process = self.args['num_searches'] // self.num_processes
        if searches_per_process < 1:
            searches_per_process = 1

        #print(f"Total searches: {self.args['num_searches']}. Searches per process: {searches_per_process}", file=sys.stderr)

        # Prepare the arguments for each worker.
        # Each worker needs the game object, a clone of the state, and the modified args.
        worker_args = []
        for i in range(self.num_processes):
            # The state must be cloned for each process.
            # We also disable verbose logging in worker processes to avoid messy output.
            worker_args.append((self.game, state.clone(), {**self.args, 'num_searches': searches_per_process, 'verbose': False}))

        # Create a pool of worker processes.
        with multiprocessing.Pool(self.num_processes) as pool:
            # The starmap function sends the arguments to the worker_search function.
            results = pool.starmap(worker_search, worker_args)

        # Aggregate the visit counts from all worker processes.
        total_visit_counts = np.sum(results, axis=0)

        # Normalize the total visit counts to get the final action probabilities.
        if np.sum(total_visit_counts) > 0:
            action_probs = total_visit_counts / np.sum(total_visit_counts)
        else:
            # This is a fallback in case no visits were made, which can happen with
            # a very low number of searches. It creates a uniform probability
            # over all valid moves.
            print("Warning: MCTS search resulted in zero visits.", file=sys.stderr)
            valid_moves = state.get_valid_moves()
            action_probs = np.zeros(self.game.action_size)
            if valid_moves:
                move_indices = [self.game.player_action_to_int(m) for m in valid_moves]
                action_probs[move_indices] = 1 / len(valid_moves)
            else:
                action_probs.fill(1 / self.game.action_size)

        return action_probs
