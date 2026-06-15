import torch
import torch.nn as nn
import torch.nn.functional as F

class QNetwork(nn.Module):
    """
    Standard MLP for Q-Value mapping used in Deep Q-Networks.
    Architecture: Input -> 128 -> ReLU -> 64 -> ReLU -> Output
    """
    def __init__(self, n_observations: int = 5, n_actions: int = 9):
        super(QNetwork, self).__init__()
        self.layer1 = nn.Linear(n_observations, 128)
        self.layer2 = nn.Linear(128, 64)
        self.layer3 = nn.Linear(64, n_actions)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)
