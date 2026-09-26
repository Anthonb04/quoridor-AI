import torch

def inspect_file(filepath):
    try:
        data = torch.load(filepath, weights_only=False)
        print(f"{filepath} has {len(data)} items")
    except Exception as e:
        print(f"Error loading {filepath}: {e}")

if __name__ == "__main__":
    inspect_file("synthetic_nav_data.pt")
    inspect_file("training_data.pt")
    inspect_file("merged_training_data.pt")
