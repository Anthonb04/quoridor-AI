"""
Wrapper to make your trained AI model compatible with the baseline agent interface.
Add this to your training code to benchmark during training.
"""
import torch
import numpy as np
from baseline_quoridor import BaselineAgent
from boardTypes import Direction


class AIModelAgent(BaselineAgent):
    """
    Wrapper around your trained QuoridorNet model to work with baseline interface.
    """
    def __init__(self, model, action_to_idx, idx_to_action, device, temperature=0.1):
        super().__init__("TrainedAI")
        self.model = model
        self.action_to_idx = action_to_idx
        self.idx_to_action = idx_to_action
        self.device = device
        self.temperature = temperature  # Lower = more greedy
        
    def select_action(self, game_instance):
        """Select action using the trained model"""
        self.model.eval()
        
        # Get current state as tensor (using your state_to_tensor function)
        from train import state_to_tensor  # Import your function
        current_state_tensor = state_to_tensor(game_instance).to(self.device)
        
        # Get model predictions
        with torch.no_grad():
            log_policy, _ = self.model(current_state_tensor)
        
        policy_probs = torch.exp(log_policy).squeeze().cpu().numpy()
        
        # Get valid moves
        pawn_moves = game_instance.valid_moves()
        wall_placements = game_instance.all_valid_walls_placement()
        
        # Convert wall placements from (orientation, x, y) to (x, y, orientation)
        wall_placements_converted = [(x, y, orientation) for orientation, x, y in wall_placements]
        
        game_valid_actions = pawn_moves + wall_placements_converted
        
        # Filter policy to only valid actions
        valid_action_indices = [self.action_to_idx[action] for action in game_valid_actions 
                               if action in self.action_to_idx]
        
        if not valid_action_indices:
            # Fallback: random valid move
            if pawn_moves:
                return ('move', np.random.choice(pawn_moves))
            return None
        
        # Get probabilities for valid actions
        valid_probs = policy_probs[valid_action_indices]

        # Apply temperature (lower = more greedy)
        if self.temperature > 0:
            valid_probs = valid_probs ** (1.0 / self.temperature)

        # Normalize safely
        sum_probs = np.sum(valid_probs)

        if sum_probs <= 0 or np.isnan(sum_probs):
            print("WARNING: invalid valid_probs, falling back to uniform distribution")
            valid_probs = np.ones_like(valid_probs) / len(valid_probs)
        else:
            valid_probs = valid_probs / sum_probs
        
        # Select action (greedy or sample based on temperature)
        if self.temperature < 0.01:
            # Greedy selection
            chosen_idx = valid_action_indices[np.argmax(valid_probs)]
        else:
            # Sample from distribution
            chosen_idx = np.random.choice(valid_action_indices, p=valid_probs)
        
        chosen_action = self.idx_to_action[chosen_idx]
        
        # Convert to baseline format
        if isinstance(chosen_action, Direction):
            return ('move', chosen_action)
        elif isinstance(chosen_action, tuple) and len(chosen_action) == 3:
            x, y, orientation = chosen_action
            return ('wall', x, y, orientation)
        
        return None


# Integration into your training loop:
"""
Add this to your train() function after each epoch or every N epochs:

# Inside your training loop (in train.py):
if (epoch + 1) % 10 == 0:  # Benchmark every 10 epochs
    print(f"\n{'='*70}")
    print(f"BENCHMARKING at Epoch {epoch + 1}")
    print(f"{'='*70}")
    
    # Create AI agent wrapper
    ai_agent = AIModelAgent(
        model=model,
        action_to_idx=action_to_idx,
        idx_to_action=idx_to_action,
        device=DEVICE,
        temperature=0.1  # Low temperature for evaluation (more greedy)
    )
    
    # Run benchmark
    from baseline_quoridor import benchmark_against_baselines
    results = benchmark_against_baselines(
        your_agent=ai_agent,
        num_games=20,  # 20 games per baseline
        board_size=BOARD_SIZE,
        verbose=False
    )
    
    # Optional: Log results to a file or plot
    with open('benchmark_results.txt', 'a') as f:
        f.write(f"\nEpoch {epoch + 1}:\n")
        for baseline_name, stats in results.items():
            f.write(f"  {baseline_name}: {stats['win_rate']*100:.1f}% "
                   f"({stats['wins']}/{stats['wins']+stats['losses']+stats['draws']})\n")
    
    # Resume training
    model.train()
"""


# You can also add benchmark tracking to your plots:
def add_benchmark_tracking_to_training():
    """
    Example of how to track and plot benchmark results during training.
    Add this logic to your train() function.
    """
    
    # At the top of train(), after initializing your plots:
    benchmark_epochs = []
    benchmark_win_rates = {
        'Random': [],
        'ShortestPath': [],
        'ShortestPath+Blocking (0.2)': [],
        'ShortestPath+Blocking (0.4)': []
    }
    
    # Add a 4th subplot for win rates
    # fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(10, 12))
    
    # Inside your training loop, when you run benchmark:
    """
    if (epoch + 1) % 10 == 0:
        # ... run benchmark as shown above ...
        
        # Track results
        benchmark_epochs.append(epoch + 1)
        for baseline_name, stats in results.items():
            if baseline_name in benchmark_win_rates:
                benchmark_win_rates[baseline_name].append(stats['win_rate'])
        
        # Update benchmark plot (ax4)
        ax4.clear()
        for baseline_name, win_rates in benchmark_win_rates.items():
            if win_rates:  # Only plot if we have data
                ax4.plot(benchmark_epochs, win_rates, marker='o', label=baseline_name)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Win Rate')
        ax4.set_title('Win Rate vs Baseline Agents')
        ax4.legend()
        ax4.grid(True)
        ax4.set_ylim([0, 1])
        
        plt.tight_layout()
        fig.canvas.draw()
        fig.canvas.flush_events()
    """


if __name__ == "__main__":
    print("This module provides the AIModelAgent wrapper.")
    print("Import it into your training code to benchmark your model.")
    print("\nExample usage:")
    print("""
    from ai_agent_wrapper import AIModelAgent
    from baseline_quoridor import benchmark_against_baselines
    
    # Create wrapper for your model
    ai_agent = AIModelAgent(model, action_to_idx, idx_to_action, DEVICE)
    
    # Run benchmark
    results = benchmark_against_baselines(ai_agent, num_games=20)
    """)
