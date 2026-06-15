import numpy as np

class HLRScheduler:
    """
    Half-Life Regression (HLR) Baseline Scheduler.
    Schedules the next review such that the projected recall probability
    exactly matches a target retention threshold (e.g., 90%).
    """
    def __init__(self, action_intervals, target_retention=0.90):
        self.action_intervals = action_intervals
        self.target_retention = target_retention
        
    def select_action(self, state, evaluate=False):
        """
        State: [memory_strength (h_norm), forgetting_rate_norm, recall_prob, review_count_norm, learner_type]
        We need to un-normalize memory_strength to get raw 'h'.
        Assuming max_h = 100.0 based on StateEncoder defaults.
        """
        # Un-normalize memory_strength (h)
        # Assuming state[0] = log(h + 1) / log(100 + 1) roughly or linearly.
        # Wait, the state encoder linearly scales h: np.clip(h / 100.0, 0, 1)
        # Let's verify by just passing raw 'h' if we can, or using the un-normalized 'h' if available.
        # But wait! 'state' is the normalized observation.
        # The true 'h' is usually: state[0] * 100.0 (if max_h=100.0).
        h = max(0.1, state[0] * 100.0) 
        
        # P = exp(-t / h) => t = -h * ln(P)
        target_t = -h * np.log(self.target_retention)
        
        # Find closest available interval
        idx = (np.abs(np.array(self.action_intervals) - target_t)).argmin()
        return idx
        
    def update(self, reward, correct):
        pass

    def reset(self):
        pass
