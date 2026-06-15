import math
import random
from collections import namedtuple, deque
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
except ImportError:
    print("Warning: PyTorch is not installed. DQN Agent will not function. Run 'pip install torch'.")
    torch = None
    nn = None
    optim = None
    F = None

# Transition Tuple for Replay Memory
Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

class ReplayMemory(object):
    def __init__(self, capacity: int):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Save a transition"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size: int):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class QNetwork(nn.Module) if nn else object:
    """
    Standard MLP for Q-Value mapping.
    Maps 5-dimensional state vector to 9-dimensional action (interval) space.
    """
    def __init__(self, n_observations: int = 5, n_actions: int = 9):
        super(QNetwork, self).__init__()
        self.layer1 = nn.Linear(n_observations, 64)
        self.layer2 = nn.Linear(64, 64)
        self.layer3 = nn.Linear(64, n_actions)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)


class DQNScheduler:
    """
    Deep Q-Network Agent for Spaced Repetition.
    """
    def __init__(self, 
                 n_observations: int = 5,
                 n_actions: int = 9,
                 batch_size: int = 64,
                 gamma: float = 0.99,
                 eps_start: float = 0.9,
                 eps_end: float = 0.05,
                 eps_decay: int = 1000,
                 tau: float = 0.005,
                 lr: float = 1e-4,
                 memory_size: int = 10000):
        
        if torch is None:
            raise ImportError("PyTorch is required for DQNScheduler.")
            
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.n_actions = n_actions
        self.batch_size = batch_size
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.tau = tau
        
        self.policy_net = QNetwork(n_observations, n_actions).to(self.device)
        self.target_net = QNetwork(n_observations, n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
        self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=lr, amsgrad=True)
        self.memory = ReplayMemory(memory_size)
        
        self.steps_done = 0
        
    def select_action(self, state: np.ndarray, evaluate: bool = False) -> int:
        """
        Epsilon-greedy action selection. 
        If evaluate=True, always picks the greedy action.
        """
        sample = random.random()
        eps_threshold = self.eps_end + (self.eps_start - self.eps_end) * \
            math.exp(-1. * self.steps_done / self.eps_decay)
            
        if not evaluate:
            self.steps_done += 1
            
        if evaluate or sample > eps_threshold:
            with torch.no_grad():
                # t.max(1) returns max values and indices. We want the index.
                state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                return self.policy_net(state_tensor).max(1)[1].view(1, 1).item()
        else:
            return random.randrange(self.n_actions)
            
    def store_transition(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool):
        """Stores experience into replay buffer."""
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        action_t = torch.tensor([[action]], device=self.device, dtype=torch.long)
        reward_t = torch.tensor([reward], device=self.device, dtype=torch.float32)
        next_state_t = torch.tensor(next_state, dtype=torch.float32, device=self.device).unsqueeze(0)
        done_t = torch.tensor([done], device=self.device, dtype=torch.bool)
        
        self.memory.push(state_t, action_t, reward_t, next_state_t, done_t)
        
    def optimize_model(self) -> float:
        """Samples from memory and computes Bellman Loss."""
        if len(self.memory) < self.batch_size:
            return 0.0
            
        transitions = self.memory.sample(self.batch_size)
        batch = Transition(*zip(*transitions))
        
        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)
        next_state_batch = torch.cat(batch.next_state)
        done_batch = torch.cat(batch.done)
        
        # Compute Q(s_t, a)
        state_action_values = self.policy_net(state_batch).gather(1, action_batch)
        
        # Compute V(s_{t+1}) for all next states.
        with torch.no_grad():
            next_state_values = self.target_net(next_state_batch).max(1)[0]
            # Zero out terminal states
            next_state_values[done_batch] = 0.0
            
        # Compute expected Q values
        expected_state_action_values = (next_state_values * self.gamma) + reward_batch
        
        # Huber loss
        criterion = nn.SmoothL1Loss()
        loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        
        # In-place gradient clipping
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()
        
        # Soft update of target network
        target_net_state_dict = self.target_net.state_dict()
        policy_net_state_dict = self.policy_net.state_dict()
        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*self.tau + target_net_state_dict[key]*(1-self.tau)
        self.target_net.load_state_dict(target_net_state_dict)
        
        return loss.item()

    def save(self, filepath: str):
        torch.save(self.policy_net.state_dict(), filepath)
        
    def load(self, filepath: str):
        self.policy_net.load_state_dict(torch.load(filepath, map_location=self.device))
        self.target_net.load_state_dict(self.policy_net.state_dict())
