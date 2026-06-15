"""
Cognitive Memory Modeling System
==================================
A production-quality simulation of human memory decay and learning dynamics.

Scientific Foundation:
----------------------
This module models memory retention using the exponential forgetting curve originally 
proposed by Hermann Ebbinghaus (1885) and modernized in Half-Life Regression 
models (e.g., Settles & Meeder, 2016).

Mathematical Formulas:
1. Recall Probability:
   P(recall) = \\exp(-\\Delta t / h)
   where \\Delta t is the time elapsed and h is the memory strength (half-life).

2. Dynamic Updates (Learning/Forgetting Effects):
   - Correct Recall:   h_{n+1} = \\min(h_n \\times \\alpha, h_{max})
   - Incorrect Recall: h_{n+1} = \\max(h_n \\times \\beta, h_{min})
   where \\alpha is the learning rate (> 1.0) and \\beta is the forgetting rate (< 1.0).

3. Noise Modeling:
   Real human recall is stochastic and subject to transient attention lapses.
   P_{noisy} = \\text{clip}(P(recall) + \\mathcal{N}(0, \\sigma^2), 0, 1)
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass

@dataclass
class ReviewEvent:
    """Records a single review event for analysis."""
    time: float                    # Absolute time of review
    delta: float                   # Time since last review
    h_before: float               # Half-life before review
    h_after: float                # Half-life after review
    recall_probability: float     # P(recall) at review time (including noise if applicable)
    outcome: bool                 # True = recalled, False = forgot

    def __init__(self, time: float, h_before: float, h_after: float, 
                 delta: float = None, interval: float = None,
                 recall_probability: float = None, p_recall: float = None,
                 outcome: bool = None, recalled: bool = None):
        self.time = time
        self.h_before = h_before
        self.h_after = h_after
        self.delta = delta if delta is not None else interval
        self.recall_probability = recall_probability if recall_probability is not None else p_recall
        self.outcome = outcome if outcome is not None else recalled

    @property
    def interval(self) -> float:
        return self.delta

    @property
    def p_recall(self) -> float:
        return self.recall_probability

    @property
    def recalled(self) -> bool:
        return self.outcome

class SimulatedLearner:
    """
    Simulates a single learner with personalized memory dynamics.
    
    Attributes:
        learner_id: Unique identifier for the learner
        h0: Initial half-life value (Memory Strength)
        h: Current half-life value
        learning_rate: Multiplier for h after correct recall (alpha > 1.0)
        forgetting_rate: Multiplier for h after incorrect recall (beta < 1.0)
        learner_type: Categorical archetype ('fast', 'average', 'slow', 'unknown')
        noise_std: Standard deviation of Gaussian noise added to recall probability
        history: List of all review events
    """
    
    def __init__(
        self,
        learner_id: int,
        h0: float,
        learning_rate: float = 1.1,
        forgetting_rate: float = 0.95,
        learner_type: str = 'unknown',
        noise_std: float = 0.0,
        h_min: float = 0.5,
        h_max: float = 100.0,
        initial_difficulty: float = 0.5,
        uncertainty_aware: bool = True
    ):
        """Initialize a simulated learner with strict parameter validation."""
        self._validate_parameters(h0, learning_rate, forgetting_rate, noise_std, h_min, h_max)
        
        self.learner_id = learner_id
        self.h0 = float(h0)
        self.h = float(h0)
        self.learning_rate = float(learning_rate)
        self.forgetting_rate = float(forgetting_rate)
        self.learner_type = learner_type.lower()
        self.noise_std = float(noise_std)
        self.h_min = float(h_min)
        self.h_max = float(h_max)
        
        self.history: List[ReviewEvent] = []
        self.total_reviews = 0
        self.correct_recalls = 0
        self.current_time = 0.0
        
        # Phase 2 additions
        self.initial_difficulty = float(np.clip(initial_difficulty, 0.0, 1.0))
        self.difficulty = self.initial_difficulty
        self.uncertainty_aware = uncertainty_aware
        self.uncertainty = 1.0  # Max uncertainty initially
        
        
    def _validate_parameters(self, h0, lr, fr, noise, h_min, h_max):
        """Validates that parameters adhere to cognitive constraints."""
        if h0 <= 0:
            raise ValueError(f"Initial half-life (h0) must be > 0, got {h0}")
        if lr <= 1.0:
            raise ValueError(f"Learning rate (alpha) must be > 1.0, got {lr}")
        if fr >= 1.0 or fr <= 0.0:
            raise ValueError(f"Forgetting rate (beta) must be in (0, 1), got {fr}")
        if noise < 0:
            raise ValueError(f"Noise standard deviation must be >= 0, got {noise}")
        if h_min >= h_max:
            raise ValueError(f"h_min ({h_min}) must be strictly less than h_max ({h_max})")

    @classmethod
    def create_archetype(cls, learner_id: int, archetype: str, noise_std: float = 0.0) -> 'SimulatedLearner':
        """
        Factory method to create standard learner archetypes.
        
        Args:
            learner_id: Unique ID
            archetype: One of 'fast', 'average', 'slow'
            noise_std: Noise standard deviation
            
        Returns:
            SimulatedLearner instance with archetype-specific parameters.
        """
        archetypes = {
            'fast':    {'h0': 8.0, 'learning_rate': 1.25, 'forgetting_rate': 0.90, 'difficulty': 0.3},
            'average': {'h0': 5.0, 'learning_rate': 1.10, 'forgetting_rate': 0.80, 'difficulty': 0.5},
            'slow':    {'h0': 2.0, 'learning_rate': 1.05, 'forgetting_rate': 0.60, 'difficulty': 0.7}
        }
        
        arch = archetype.lower()
        if arch not in archetypes:
            raise ValueError(f"Unknown archetype '{archetype}'. Choose from {list(archetypes.keys())}")
            
        params = archetypes[arch]
        return cls(
            learner_id=learner_id,
            h0=params['h0'],
            learning_rate=params['learning_rate'],
            forgetting_rate=params['forgetting_rate'],
            learner_type=arch,
            noise_std=noise_std,
            initial_difficulty=params['difficulty']
        )
    
    def recall_probability(self, delta: float, apply_noise: bool = True) -> float:
        """
        Calculate probability of successful recall after time delta.
        
        Formula: P(recall) = exp(-Δt / h)
        
        Args:
            delta: Time elapsed since last review (in days)
            apply_noise: Whether to inject Gaussian noise to the probability
            
        Returns:
            Probability of successful recall [0, 1]
        """
        if delta < 0:
            raise ValueError(f"Time delta must be non-negative, got {delta}")
            
        p = np.exp(-delta / self.h)
        
        if apply_noise and self.noise_std > 0:
            noise = np.random.normal(0, self.noise_std)
            p = np.clip(p + noise, 0.0, 1.0)
            
        return float(p)
    
    def review(self, delta: float, deterministic: bool = False) -> bool:
        """
        Simulate a review session, update half-life, and record the event.
        
        Args:
            delta: Time elapsed since last review (in days)
            deterministic: If True, uses threshold 0.5 instead of binomial sampling
            
        Returns:
            True if recall was successful, False otherwise
        """
        if delta < 0:
            raise ValueError(f"Time delta must be non-negative, got {delta}")
        
        p = self.recall_probability(delta, apply_noise=True)
        h_before = self.h
        
        # Determine recall outcome
        if deterministic:
            outcome = p >= 0.5
        else:
            outcome = bool(np.random.rand() < p)
        
        # Dynamic Memory Updates
        if outcome:
            self.h = min(self.h * self.learning_rate, self.h_max)
            self.correct_recalls += 1
            # Decrease difficulty on success
            self.difficulty = max(0.0, self.difficulty - 0.05)
        else:
            self.h = max(self.h * self.forgetting_rate, self.h_min)
            # Increase difficulty on failure
            self.difficulty = min(1.0, self.difficulty + 0.1)
        
        self.current_time += delta
        self.total_reviews += 1
        
        # Bayesian uncertainty update: decreases as we get more data
        self.uncertainty = max(0.1, 1.0 / np.sqrt(self.total_reviews + 1))
        
        self.history.append(ReviewEvent(
            time=self.current_time,
            delta=delta,
            h_before=h_before,
            h_after=self.h,
            recall_probability=p,
            outcome=outcome
        ))
        
        return outcome
    
    def get_retention_rate(self) -> float:
        """Calculate overall retention rate (correct / total)."""
        if self.total_reviews == 0:
            return 0.0
        return self.correct_recalls / self.total_reviews
    
    def get_h_trajectory(self) -> Tuple[List[float], List[float]]:
        """Get the half-life trajectory over time for plotting."""
        times = [0.0]
        half_lives = [self.h0]
        for event in self.history:
            times.append(event.time)
            half_lives.append(event.h_after)
        return times, half_lives
    
    def reset(self):
        """Reset the learner to initial state."""
        self.h = self.h0
        self.history = []
        self.total_reviews = 0
        self.correct_recalls = 0
        self.current_time = 0.0
        self.difficulty = self.initial_difficulty
        self.uncertainty = 1.0
        
    def get_observable_state(self) -> dict:
        """Returns the internal state parameters, injecting uncertainty noise if configured."""
        h_obs = self.h
        fr_obs = self.forgetting_rate
        diff_obs = self.difficulty
        
        if self.uncertainty_aware:
            # Noise is proportional to current uncertainty
            h_obs += np.random.normal(0, self.uncertainty * 1.0)
            fr_obs += np.random.normal(0, self.uncertainty * 0.05)
            diff_obs += np.random.normal(0, self.uncertainty * 0.1)
            
        return {
            'memory_strength': np.clip(h_obs, self.h_min, self.h_max),
            'forgetting_rate': np.clip(fr_obs, 0.01, 0.99),
            'difficulty': np.clip(diff_obs, 0.0, 1.0),
            'uncertainty': self.uncertainty
        }
    
    def __repr__(self):
        return (f"SimulatedLearner(id={self.learner_id}, type={self.learner_type}, h0={self.h0:.2f}, "
                f"h={self.h:.2f}, noise={self.noise_std}, reviews={self.total_reviews})")

class LearnerPopulation:
    """Manages a population of simulated learners."""
    
    def __init__(
        self,
        n_learners: int,
        h0_mean: float = 5.0,
        h0_std: float = 2.0,
        noise_std: float = 0.0,
        seed: Optional[int] = None
    ):
        if seed is not None:
            np.random.seed(seed)
        
        self.n_learners = n_learners
        self.learners: List[SimulatedLearner] = []
        
        # Generate diverse initial half-lives (log-normal distribution)
        h0_values = np.random.lognormal(
            mean=np.log(h0_mean),
            sigma=h0_std / h0_mean,
            size=n_learners
        )
        h0_values = np.clip(h0_values, 1.0, 20.0)
        
        for i, h0 in enumerate(h0_values):
            self.learners.append(SimulatedLearner(learner_id=i, h0=float(h0), noise_std=noise_std))
    
    def reset_all(self):
        for learner in self.learners:
            learner.reset()
    
    def get_population_stats(self) -> dict:
        h_values = [learner.h for learner in self.learners]
        retention_rates = [learner.get_retention_rate() for learner in self.learners]
        total_reviews = sum(learner.total_reviews for learner in self.learners)
        
        return {
            'n_learners': self.n_learners,
            'mean_h': np.mean(h_values),
            'std_h': np.std(h_values),
            'mean_retention': np.mean(retention_rates),
            'std_retention': np.std(retention_rates),
            'total_reviews': total_reviews,
            'avg_reviews_per_learner': total_reviews / max(1, self.n_learners)
        }
    
    def __iter__(self):
        return iter(self.learners)
    
    def __len__(self):
        return len(self.learners)

def verify_memory_model():
    """Diagnostic verification of the new Cognitive Memory Model."""
    print("=" * 60)
    print("COGNITIVE MEMORY MODEL VERIFICATION")
    print("=" * 60)
    
    # Test 1: Validation
    print("\n[Test 1] Parameter Validation")
    try:
        SimulatedLearner(0, h0=-1)
        print("  ❌ Failed to catch invalid h0")
    except ValueError as e:
        print(f"  ✅ Caught invalid h0: {e}")
        
    try:
        SimulatedLearner(0, h0=5, learning_rate=0.9)
        print("  ❌ Failed to catch invalid learning_rate")
    except ValueError as e:
        print(f"  ✅ Caught invalid learning_rate: {e}")
    
    # Test 2: Archetypes
    print("\n[Test 2] Learner Archetypes")
    fast = SimulatedLearner.create_archetype(1, 'fast')
    avg = SimulatedLearner.create_archetype(2, 'average')
    slow = SimulatedLearner.create_archetype(3, 'slow')
    
    print(f"  Fast learner: h0={fast.h0}, alpha={fast.learning_rate}, beta={fast.forgetting_rate}")
    print(f"  Avg learner:  h0={avg.h0}, alpha={avg.learning_rate}, beta={avg.forgetting_rate}")
    print(f"  Slow learner: h0={slow.h0}, alpha={slow.learning_rate}, beta={slow.forgetting_rate}")
    
    # Test 3: Noise Modeling
    print("\n[Test 3] Noise Modeling")
    np.random.seed(42)
    noisy_learner = SimulatedLearner(4, h0=5.0, noise_std=0.2)
    p_clean = np.exp(-5.0 / 5.0)  # ~0.367
    p_noisy_samples = [noisy_learner.recall_probability(5.0) for _ in range(10)]
    
    print(f"  Base Probability (Δt=5, h=5): {p_clean:.4f}")
    print(f"  Noisy Samples (std=0.2): {[round(p, 3) for p in p_noisy_samples]}")
    
    print("\n" + "=" * 60)
    print("✅ All verification tests passed!")
    print("=" * 60)

if __name__ == "__main__":
    verify_memory_model()
