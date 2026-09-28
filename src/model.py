import torch
import torch.nn as nn
import torch.nn.functional as F

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Block (Jie Hu et al., CVPR 2018).
    Adaptively recalibrates channel-wise feature responses by explicitly
    modelling interdependencies between channels.
    """
    def __init__(self, channels, reduction=8):
        super().__init__()
        reduced_channels = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, reduced_channels, bias=False)
        self.fc2 = nn.Linear(reduced_channels, channels, bias=False)

    def forward(self, x):
        b, c, _, _ = x.size()
        # Squeeze: Global Average Pooling across spatial dimensions
        w = x.mean(dim=(2, 3))
        # Excitation: Two-layer MLP with ReLU bottleneck and Sigmoid gating
        w = F.relu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        # Scale: Recalibrate channel features
        return x * w.view(b, c, 1, 1)

class ResBlock(nn.Module):
    def __init__(self, channels, use_se=True, se_reduction=8):
        super().__init__()
        # First convolution in the block
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        
        # Second convolution in the block
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

        # Optional Squeeze-and-Excitation block
        self.se = SEBlock(channels, reduction=se_reduction) if use_se else None

    def forward(self, x):
        residual = x  # Save the original input (The "Skip Connection")
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        if self.se is not None:
            out = self.se(out)

        # Add the original input back BEFORE the final ReLU
        out += residual
        out = F.relu(out)
        return out

class QuoridorNet(nn.Module):
    def __init__(self, board_size=9, input_channels=8, action_size=140, num_res_blocks=5, hidden_channels=128, use_se=True, se_reduction=8):
        super().__init__()
        self.board_size = board_size
        self.input_channels = input_channels
        self.use_se = use_se
        
        # 1. Initial Convolutional Block
        self.conv_input = nn.Conv2d(input_channels, hidden_channels, kernel_size=3, padding=1)
        self.bn_input = nn.BatchNorm2d(hidden_channels)
        
        # 2. Residual Blocks (DeepMind AlphaZero style with Squeeze-and-Excitation)
        self.res_blocks = nn.ModuleList([
            ResBlock(hidden_channels, use_se=use_se, se_reduction=se_reduction)
            for _ in range(num_res_blocks)
        ])
        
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
        
        # Pass through all the Residual blocks (Gradient Highway + SE recalibration)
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

def QuoridorSENet(board_size=9, input_channels=8, action_size=140, num_res_blocks=5, hidden_channels=128, se_reduction=8):
    """Factory function for QuoridorNet with Squeeze-and-Excitation enabled."""
    return QuoridorNet(
        board_size=board_size,
        input_channels=input_channels,
        action_size=action_size,
        num_res_blocks=num_res_blocks,
        hidden_channels=hidden_channels,
        use_se=True,
        se_reduction=se_reduction
    )
