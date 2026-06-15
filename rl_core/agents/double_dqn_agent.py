import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from rl_core.models.dqn_network import QNetwork
from rl_core.agents.replay_buffer import ReplayBuffer

class DoubleDQNAgent:
    """
    Double Deep Q-Network (DDQN) Agent for Spaced Repetition.
    Implements Online Network, Target Network, Experience Replay, 
    Epsilon-Greedy Exploration, and Soft Updates.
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
                 memory_size: int = 10000,
                 target_update_freq: int = None,
                 **kwargs):
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.n_actions = n_actions
        self.batch_size = batch_size
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.tau = tau
        self.target_update_freq = target_update_freq
        
        # 1. Online Network
        self.online_net = QNetwork(n_observations, n_actions).to(self.device)
        
        # 2. Target Network
        self.target_net = QNetwork(n_observations, n_actions).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()  # Target network is only for evaluation
        
        self.optimizer = optim.AdamW(self.online_net.parameters(), lr=lr, amsgrad=True)
        
        # 3. Experience Replay (Research-Grade Pre-allocated Buffer)
        self.memory = ReplayBuffer(capacity=memory_size, state_dim=n_observations, device=self.device)
        
        self.steps_done = 0
        
    @property
    def policy_net(self):
        return self.online_net
        
    def select_action(self, state: np.ndarray, evaluate: bool = False) -> int:
        """
        4. Epsilon-greedy action selection. 
        If evaluate=True, always picks the greedy action.
        """
        sample = random.random()
        eps_threshold = self.eps_end + (self.eps_start - self.eps_end) * \
            math.exp(-1. * self.steps_done / self.eps_decay)
            
        if not evaluate:
            self.steps_done += 1
            
        if evaluate or sample > eps_threshold:
            with torch.no_grad():
                state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                # Greedily pick action from online network
                return self.online_net(state_tensor).max(1)[1].view(1, 1).item()
        else:
            return random.randrange(self.n_actions)
            
    def store_transition(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool):
        """Stores experience into replay buffer."""
        self.memory.push(state, action, reward, next_state, done)
        
    def optimize_model(self) -> float:
        """Samples from memory and computes Double DQN Loss."""
        if len(self.memory) < self.batch_size:
            return 0.0
            
        state_batch, action_batch, reward_batch, next_state_batch, done_batch = self.memory.sample(self.batch_size)
        
        # Compute Q(s_t, a) using Online Network
        state_action_values = self.online_net(state_batch).gather(1, action_batch)
        
        # Compute V(s_{t+1}) using Double DQN logic
        with torch.no_grad():
            # 1. Use Online Network to select the best action for next state
            best_actions_next = self.online_net(next_state_batch).max(1)[1].unsqueeze(1)
            
            # 2. Use Target Network to evaluate that action's Q-value
            next_state_values = self.target_net(next_state_batch).gather(1, best_actions_next)
            
            # Zero out terminal states
            next_state_values[done_batch] = 0.0
            
        # Compute expected Q values
        expected_state_action_values = (next_state_values * self.gamma) + reward_batch
        
        # Huber loss
        criterion = nn.SmoothL1Loss()
        loss = criterion(state_action_values, expected_state_action_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        
        # In-place gradient clipping
        torch.nn.utils.clip_grad_value_(self.online_net.parameters(), 100)
        self.optimizer.step()
        
        # 5. Target Network Update
        if self.target_update_freq is not None:
            if self.steps_done % self.target_update_freq == 0:
                self.target_net.load_state_dict(self.online_net.state_dict())
        else:
            self._soft_update_target_network()
        
        return loss.item()

    def _soft_update_target_network(self):
        """Soft update model parameters. θ_target = τ*θ_local + (1 - τ)*θ_target"""
        target_net_state_dict = self.target_net.state_dict()
        online_net_state_dict = self.online_net.state_dict()
        for key in online_net_state_dict:
            target_net_state_dict[key] = online_net_state_dict[key]*self.tau + target_net_state_dict[key]*(1-self.tau)
        self.target_net.load_state_dict(target_net_state_dict)

    def save(self, filepath: str):
        torch.save(self.online_net.state_dict(), filepath)
        
    def load(self, filepath: str):
        self.online_net.load_state_dict(torch.load(filepath, map_location=self.device))
        self.target_net.load_state_dict(self.online_net.state_dict())

    def update(self, *args, **kwargs):
        """
        Unified update interface.
        If 5 arguments are provided (state, action, reward, next_state, done),
        stores the transition and performs model optimization.
        If fewer arguments are provided, acts as a no-op.
        """
        if len(args) >= 5:
            state, action, reward, next_state, done = args[:5]
            self.store_transition(state, action, reward, next_state, done)
            self.optimize_model()
        elif all(k in kwargs for k in ['state', 'action', 'reward', 'next_state', 'done']):
            self.store_transition(
                kwargs['state'],
                kwargs['action'],
                kwargs['reward'],
                kwargs['next_state'],
                kwargs['done']
            )
            self.optimize_model()
