import torch
import torch.nn as nn

# Recurrent Convolutional Towers
class TowerBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x

        x = self.relu(self.conv1(x))
        x = self.conv2(x)

        return self.relu(x + residual)

# Full Connect 4 neural net
class AlphaNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.stem = nn.Conv2d(2, 64, kernel_size=3, padding=1)

        self.tower = nn.Sequential(
            TowerBlock(64),
            TowerBlock(64),
            TowerBlock(64),
            TowerBlock(64),
        )

        # policy head
        self.policy_head = nn.Sequential(
            nn.Conv2d(64, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * 6 * 7, 7)
        )

        # value head
        self.value_head = nn.Sequential(
            nn.Conv2d(64, 1, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(6 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.tower(x)

        policy = self.policy_head(x)
        value = self.value_head(x)

        return policy, value
