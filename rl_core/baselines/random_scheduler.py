import random
import numpy as np
from rl_core.baselines.base_scheduler import BaseScheduler

class RandomScheduler(BaseScheduler):
    """
    A naive baseline that completely randomly selects the next review interval.
    Used to establish the absolute minimum performance threshold for the Gym Environment.
    """
    def __init__(self, action_space: list):
        super().__init__(action_space)
        self.num_actions = len(action_space)
        
    def select_action(self, state: np.ndarray) -> int:
        """Randomly picks an action index."""
        return random.randrange(self.num_actions)
        
    def update(self, reward: float, response_correct: bool):
        """Random scheduler doesn't learn, so update is a no-op."""
        pass
