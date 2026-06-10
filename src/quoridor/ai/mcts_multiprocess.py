import multiprocessing
import numpy as np
from .Monto_Carlos_tree_search import MCTS
import sys

def worker_search(game, state, args):
    """
    A worker function that runs MCTS search for a given number of iterations.
    Returns the action probabilities from the root — proportional to visit counts.
    """
    # Each worker gets its own MCTS instance.
    mcts = MCTS(game, args)

    # Run a standard search in this process and return the raw probabilities.
    # These are already proportional to visit counts (or 1.0 for shortcut paths),
    # so we do NOT multiply by num_searches — that was incorrect when early-exit
    # paths (winning move / get_winner_MCTS shortcut) were triggered.
    action_probs = mcts.search(state)
    return action_probs

class MCTS_multiprocess:
    """
    A parallelized version of the MCTS search using multiprocessing (root parallelism).
    Each worker independently builds its own tree; results are aggregated by summing
    the action probability vectors and renormalizing.
    """
    def __init__(self, game, args):
        self.game = game
        self.args = args
        # Allow num_processes to be configured via args, fall back to all CPU cores.
        self.num_processes = args.get('num_processes', multiprocessing.cpu_count())
        # Create the pool once and reuse it across turns — avoids spawn overhead per move.
        self._pool = multiprocessing.Pool(self.num_processes)
        #print(f"Using {self.num_processes} processes for MCTS.", file=sys.stderr)

    def search(self, state):
        """
        Runs MCTS search in parallel using a pool of worker processes.
        Uses root parallelism: each worker builds an independent tree, then
        the action probability vectors are summed and renormalized.
        """
        # Divide the total search budget evenly among workers.
        searches_per_process = self.args['num_searches'] // self.num_processes
        if searches_per_process < 1:
            searches_per_process = 1

        #print(f"Total searches: {self.args['num_searches']}. Searches per process: {searches_per_process}", file=sys.stderr)

        # Prepare arguments for each worker — each gets its own state clone so
        # workers don't share mutable state.
        worker_args = [
            (self.game, state.clone(), {**self.args, 'num_searches': searches_per_process, 'verbose': False})
            for _ in range(self.num_processes)
        ]

        # Dispatch to the persistent pool.
        results = self._pool.starmap(worker_search, worker_args)

        # Aggregate: sum probability vectors across workers, then renormalize.
        # Each worker's vector is already proportional to visit counts, so summing
        # is equivalent to pooling all simulations into a single visit-count table.
        total = np.sum(results, axis=0)

        if np.sum(total) > 0:
            return total / np.sum(total)

        # Fallback: if all workers returned zero (shouldn't normally happen),
        # produce a uniform distribution over valid moves.
        print("Warning: MCTS search resulted in zero visits.", file=sys.stderr)
        valid_moves = state.get_valid_moves()
        action_probs = np.zeros(self.game.action_size)
        if valid_moves:
            move_indices = [self.game.player_action_to_int(m) for m in valid_moves]
            action_probs[move_indices] = 1 / len(valid_moves)
        else:
            action_probs.fill(1 / self.game.action_size)
        return action_probs

    def __del__(self):
        """Clean up the worker pool on destruction."""
        try:
            self._pool.terminate()
            self._pool.join()
        except Exception:
            pass
