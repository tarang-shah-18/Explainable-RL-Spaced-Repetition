from abc import ABC, abstractmethod
import numpy as np

class BaseScheduler(ABC):
    """
    Unified abstract interface for all Spaced Repetition Baseline Schedulers.
    Ensures that SM-2, Random, and Fixed schedulers have the exact same API 
    so they can be hot-swapped into the Gymnasium evaluation loop.
    """
    
    def __init__(self, action_space: list):
        """
        :param action_space: List of allowed interval days, e.g., [1, 2, 3, 5, 7, 10, 15, 21, 30]
        """
        self.action_space = action_space
        
    @abstractmethod
    def select_action(self, state: np.ndarray) -> int:
        """
        Determines the next interval based on the current state.
        Must return an integer representing the INDEX of the selected interval in `action_space`.
        """
        pass
        
    @abstractmethod
    def update(self, reward: float, response_correct: bool):
        """
        Updates internal scheduler states (like SM-2's E-Factor) after receiving the result.
        """
        pass
        
    def reset(self):
        """
        Resets internal states for a new episode/learner.
        """
        pass
