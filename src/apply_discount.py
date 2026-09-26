import torch
import numpy as np

def apply_discount(filepath="training_data.pt", out_filepath="training_data_discounted.pt"):
    try:
        data = torch.load(filepath, weights_only=False)
        print(f"Loaded {len(data)} samples from {filepath}")
    except FileNotFoundError:
        print(f"Could not find {filepath}")
        return

    if len(data) == 0:
        print("Data is empty.")
        return

    # The first state is definitely the start of a game
    initial_state = data[0][0]

    # Group into games
    games = []
    current_game = []

    for state, policy, value in data:
        # Check if this state is the initial state
        if torch.allclose(state, initial_state):
            # If we already have a game accumulated, save it and start a new one
            # (We also check if current_game > 0 to avoid appending an empty list at the very beginning)
            if len(current_game) > 0:
                games.append(current_game)
                current_game = []
        
        current_game.append((state, policy, value))

    # Append the last game
    if len(current_game) > 0:
        games.append(current_game)

    print(f"Detected {len(games)} individual games.")

    if len(games) == 100:


        # Apply discount
        new_data = []
        for game in games:
            total_moves = len(game)
            for turn_index, (state, policy, value) in enumerate(game):
                # value is currently exactly 1.0, -1.0, or 0.0
                if value != 0.0:
                    # Determine sign
                    sign = 1.0 if value > 0 else -1.0
                    # Calculate discounted magnitude
                    discount = 0.99 ** (total_moves - turn_index - 1)
                    new_value = sign * discount
                else:
                    new_value = 0.0
                
                new_data.append((state, policy, new_value))

        torch.save(new_data, out_filepath)
        print(f"Saved {len(new_data)} discounted samples to {out_filepath}")

    else:
        print("Didn't find all the games")

if __name__ == "__main__":
    apply_discount("training_data.pt", "training_data.pt")
