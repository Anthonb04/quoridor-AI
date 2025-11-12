import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    """
    A standard residual block to add depth to the network.
    """
    def __init__(self, num_hidden):
        super().__init__()
        self.conv1 = nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_hidden)
        self.conv2 = nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_hidden)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out)
        return out

class QuoridorNet(nn.Module):
    """
    The neural network for the Quoridor AI.
    It takes the board state as input and outputs a policy and a value.
    """
    def __init__(self, board_size=9, num_res_blocks=5, num_hidden=128, input_channels=4):
        super().__init__()
        
        # Total possible moves: 12 pawn moves + 2 * (board_size-1)*(board_size-1) wall placements
        num_actions = 12 + 2 * (board_size - 1) * (board_size - 1)

        self.start_block = nn.Sequential(
            nn.Conv2d(input_channels, num_hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_hidden),
            nn.ReLU()
        )

        self.res_blocks = nn.ModuleList([ResBlock(num_hidden) for _ in range(num_res_blocks)])

        # Policy head
        self.policy_head = nn.Sequential(
            nn.Conv2d(num_hidden, 32, kernel_size=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * board_size * board_size, num_actions)
        )

        # Value head
        self.value_head = nn.Sequential(
            nn.Conv2d(num_hidden, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(board_size * board_size, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Tanh() # Outputs a value between -1 (loss) and 1 (win)
        )

    def forward(self, x):
        x = self.start_block(x)
        for res_block in self.res_blocks:
            x = res_block(x)
        
        policy = self.policy_head(x)
        value = self.value_head(x)
        
        return F.log_softmax(policy, dim=1), torch.tanh(value)