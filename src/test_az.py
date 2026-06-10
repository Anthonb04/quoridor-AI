import torch
import numpy as np
from quoridor.game import Game
from evaluate_model import load_model
from quoridor.ai.alphazero_mcts import AlphaZeroMCTS

model = load_model()
game = Game(9, 9, 20, 2, 200)

args = {
    'C': 1.41,
    'num_searches': 10,
    'depth_limit': 100,
    'verbose': True,
}

mcts = AlphaZeroMCTS(game, model, args)
neutral_state = game.change_perspective()
action_probs = mcts.search(neutral_state)

print("Sum of action probs:", np.sum(action_probs))
