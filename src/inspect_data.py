import torch
try:
    data = torch.load("/home/anthon/Documents/git/quoridor-AI/src/training_data.pt")
    print(f"Loaded {len(data)} samples.")
    print("Sample 0:", type(data[0][0]), type(data[0][1]), type(data[0][2]), data[0][2])
    print("Sample 1:", data[1][2])
    
    # Try to find game boundaries
    game_lengths = []
    current_length = 0
    for i in range(len(data)-1):
        current_length += 1
        # If the value is 0.0, it's a draw, so boundaries are ambiguous.
        # But maybe we can look at the state tensor to see if it's an initial board state?
        # Initial board state: players are at start positions. 
        # But this is complex. Let's just count.
except Exception as e:
    print("Error:", e)
