import numpy as np
from rl_core.baselines.base_scheduler import BaseScheduler

class FixedScheduler(BaseScheduler):
    """
    A baseline that always selects the exact same fixed interval index.
    Used to compare dynamic RL scheduling against static rigid systems (e.g. 'review every 3 days').
    """
    def __init__(self, action_space: list, fixed_action_index: int = 2):
        """
        :param fixed_action_index: The index of the interval to always pick. 
                                   Default 2 often corresponds to e.g., 3 days in our action space.
        """
        super().__init__(action_space)
        if fixed_action_index < 0 or fixed_action_index >= len(action_space):
            raise ValueError("fixed_action_index is out of bounds for the action_space.")
        self.fixed_action_index = fixed_action_index
        
    def select_action(self, state: np.ndarray) -> int:
        """Always returns the pre-configured fixed action index."""
        return self.fixed_action_index
        
    def update(self, reward: float, response_correct: bool):
        """Fixed scheduler doesn't learn, so update is a no-op."""
        pass
