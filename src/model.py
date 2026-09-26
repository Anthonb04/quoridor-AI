import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # First convolution in the block
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        
        # Second convolution in the block
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x  # Save the original input (The "Skip Connection")
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        # Add the original input back BEFORE the final ReLU
        out += residual
        out = F.relu(out)
        return out

class QuoridorNet(nn.Module):
    def __init__(self, board_size=9, input_channels=6, action_size=140, num_res_blocks=5, hidden_channels=128):
        super().__init__()
        self.board_size = board_size
        
        # 1. Initial Convolutional Block
        self.conv_input = nn.Conv2d(input_channels, hidden_channels, kernel_size=3, padding=1)
        self.bn_input = nn.BatchNorm2d(hidden_channels)
        
        # 2. Residual Blocks (DeepMind AlphaZero style)
        # 5 blocks means 10 convolutional layers, easily spanning the entire 9x9 board multiple times over!
        self.res_blocks = nn.ModuleList([ResBlock(hidden_channels) for _ in range(num_res_blocks)])
        
        # 3. Policy Head (AlphaZero uses 2 channels)
        self.policy_conv = nn.Conv2d(hidden_channels, 2, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * board_size * board_size, action_size)
        
        # 4. Value Head (AlphaZero uses 1 channel)
        self.value_conv = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(1 * board_size * board_size, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # Initial block
        x = F.relu(self.bn_input(self.conv_input(x)))
        
        # Pass through all the Residual blocks (Gradient Highway)
        for block in self.res_blocks:
            x = block(x)
            
        # Policy head (What move should I play?)
        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = policy.view(policy.size(0), -1)
        policy = self.policy_fc(policy)
        log_policy = F.log_softmax(policy, dim=1)
        
        # Value head (Who is winning?)
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.view(value.size(0), -1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))
        
        return log_policy, value
