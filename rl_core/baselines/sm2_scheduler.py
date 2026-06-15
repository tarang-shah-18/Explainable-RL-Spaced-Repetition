import numpy as np
from rl_core.baselines.base_scheduler import BaseScheduler

class SM2Scheduler(BaseScheduler):
    """
    Implementation of the classic SuperMemo-2 (SM-2) spaced repetition algorithm.
    It adapts the interval based on the user's past success/failure (E-Factor).
    Since our Gym environment has a discrete action space, this maps the ideal SM-2 
    interval to the closest available discrete interval in the action_space.
    """
    def __init__(self, action_space: list):
        super().__init__(action_space)
        self.reset()
        
    def reset(self):
        """Resets the SM-2 states for a new item/learner."""
        self.repetitions = 0
        self.easiness_factor = 2.5
        self.interval = 1
        
    def select_action(self, state: np.ndarray) -> int:
        """
        Calculates ideal SM-2 interval and returns the closest available discrete action.
        Note: The 'state' vector is ignored by SM-2 since it tracks its own history.
        """
        if self.repetitions == 0:
            ideal_interval = 1
        elif self.repetitions == 1:
            ideal_interval = 6
        else:
            ideal_interval = int(round(self.interval * self.easiness_factor))
            
        self.interval = ideal_interval
        
        # Map ideal_interval to closest discrete action index
        action_diffs = np.abs(np.array(self.action_space) - ideal_interval)
        closest_action_idx = int(np.argmin(action_diffs))
        
        return closest_action_idx
        
    def update(self, reward: float, response_correct: bool):
        """
        Updates the SM-2 E-Factor and repetitions based on success/failure.
        In SM-2, quality (q) ranges from 0-5. For our binary system:
        - Correct = Quality 4
        - Incorrect = Quality 0
        """
        q = 4 if response_correct else 0
        
        if response_correct:
            self.repetitions += 1
        else:
            self.repetitions = 0
            self.interval = 1
            
        # Standard SM-2 E-Factor update formula
        self.easiness_factor = self.easiness_factor + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
        if self.easiness_factor < 1.3:
            self.easiness_factor = 1.3
