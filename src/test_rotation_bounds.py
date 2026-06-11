import sys
from quoridor.game import Game
from quoridor.boardTypes import Symbol, WallOrientation, Direction

def test_action_bounds():
    game = Game(9, 9, 20, 2)
    
    print("Running comprehensive test on all 140 action indices...")
    
    # Test Player 1 perspective (no rotation) and Player 2 perspective (180 degree rotation)
    for p_id in [Symbol.PLAYER_1, Symbol.PLAYER_2]:
        # Force the active player to match the perspective we're testing
        while game.get_current_player().playerID != p_id:
            game.next_turn()
            
        print(f"\n--- Testing Perspective: {p_id} ---")
        
        errors_found = 0
        for i in range(140):
            try:
                # 1. Convert integer to action tuple
                action = game.int_to_player_action(i)
                
                # 2. Rotate the action based on the current player's perspective
                rotated_action = game.change_perspectiv_for_action(action)
                
                # 3. Check bounds if it's a wall
                if isinstance(rotated_action, tuple) and len(rotated_action) == 3:
                    orientation, x, y = rotated_action
                    if x < 0 or x >= 8 or y < 0 or y >= 8:
                        print(f"ERROR OUT OF BOUNDS: Int {i} -> Original {action} -> Rotated {rotated_action}")
                        errors_found += 1
                        
                # 4. Check that converting it BACK to an int gives the original integer
                # (This proves that our mapping functions are perfectly symmetrical)
                # Note: We convert the original action back to int, not the rotated one
                back_to_int = game.player_action_to_int(action)
                if back_to_int != i:
                    print(f"ERROR MISMATCH: Int {i} converted to {action}, but converted back to {back_to_int}")
                    errors_found += 1
                        
            except Exception as e:
                print(f"ERROR CRASH: Int {i} caused {type(e).__name__}: {e}")
                errors_found += 1
                
        if errors_found == 0:
            print(f"All 140 actions successfully passed bounds and rotation checks for {p_id}!")
        else:
            print(f"Total Errors Found: {errors_found}")

if __name__ == '__main__':
    test_action_bounds()
