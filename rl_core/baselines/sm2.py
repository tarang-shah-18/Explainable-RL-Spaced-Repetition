"""
Baseline B: SM-2–like Scheduler (Anki-style)
=============================================
A rule-based spaced repetition scheduler inspired by the SM-2 algorithm.

Key characteristics:
- Simple rule-based interval adjustments
- Doubles interval on success, resets on failure
- No explicit memory modeling
- Widely used in practice (Anki, SuperMemo)

This baseline represents the state of practice before RL-based approaches.
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass, field
from rl_core.cognitive.memory_model import SimulatedLearner, ReviewEvent


@dataclass
class SchedulingResult:
    """Results from running a scheduling algorithm on a learner."""
    learner_id: int
    initial_h: float
    final_h: float
    num_reviews: int
    correct_recalls: int
    final_retention: float
    total_time: float
    review_times: List[float]
    outcomes: List[bool]
    h_trajectory: Tuple[List[float], List[float]]
    scheduled_intervals: List[float]  # Track what intervals were scheduled


class SM2Scheduler:
    """
    SM-2–like spaced repetition scheduler.
    
    This implements the core concept of the SuperMemo SM-2 algorithm:
    - Correct recall: increase interval (multiply by growth factor)
    - Incorrect recall: reset interval to minimum
    
    The original SM-2 also tracks an "easiness factor" but we use a 
    simplified version for clearer comparison.
    
    Attributes:
        initial_interval: Starting interval for new items (in days)
        min_interval: Minimum allowed interval
        max_interval: Maximum allowed interval
        growth_factor: Multiplier applied on correct recall
    """
    
    def __init__(
        self,
        initial_interval: float = 1.0,
        min_interval: float = 1.0,
        max_interval: float = 60.0,
        growth_factor: float = 2.0
    ):
        """
        Initialize the SM-2 scheduler.
        
        Args:
            initial_interval: Starting interval for new items
            min_interval: Minimum interval after failure
            max_interval: Maximum allowed interval
            growth_factor: Multiplier on correct recall (default: 2.0)
        """
        self.initial_interval = initial_interval
        self.min_interval = min_interval
        self.max_interval = max_interval
        self.growth_factor = growth_factor
        
        # Current interval (adaptively updated)
        self._current_interval = initial_interval
    
    def get_next_review_interval(
        self, 
        learner: SimulatedLearner, 
        last_outcome: Optional[bool] = None
    ) -> float:
        """
        Get the next review interval based on the last outcome.
        
        Args:
            learner: The learner (used for context, not memory state)
            last_outcome: Whether the last recall was correct
            
        Returns:
            Next review interval in days
        """
        if last_outcome is None:
            # First review
            return self.initial_interval
        
        if last_outcome:
            # Correct: increase interval
            self._current_interval = min(
                self._current_interval * self.growth_factor,
                self.max_interval
            )
        else:
            # Incorrect: reset to minimum
            self._current_interval = self.min_interval
        
        return self._current_interval
    
    def run_simulation(
        self,
        learner: SimulatedLearner,
        total_time: float,
        seed: Optional[int] = None
    ) -> SchedulingResult:
        """
        Run the SM-2 scheduler on a learner for a specified time period.
        
        Args:
            learner: The learner to schedule reviews for
            total_time: Total simulation time in days
            seed: Random seed for reproducibility
            
        Returns:
            SchedulingResult with all metrics
        """
        if seed is not None:
            np.random.seed(seed)
        
        learner.reset()
        initial_h = learner.h
        self._current_interval = self.initial_interval  # Reset scheduler state
        
        review_times = []
        outcomes = []
        scheduled_intervals = []
        current_time = 0.0
        last_outcome = None
        
        while current_time < total_time:
            # Get next review interval based on last outcome
            interval = self.get_next_review_interval(learner, last_outcome)
            scheduled_intervals.append(interval)
            
            # Cap to not exceed total time
            if current_time + interval > total_time:
                break
            
            # Conduct review
            outcome = learner.review(interval)
            current_time += interval
            last_outcome = outcome
            
            review_times.append(current_time)
            outcomes.append(outcome)
        
        # Calculate final retention
        time_since_last = 0 if not review_times else total_time - review_times[-1]
        final_retention = learner.recall_probability(time_since_last)
        
        return SchedulingResult(
            learner_id=learner.learner_id,
            initial_h=initial_h,
            final_h=learner.h,
            num_reviews=len(review_times),
            correct_recalls=sum(outcomes),
            final_retention=final_retention,
            total_time=total_time,
            review_times=review_times,
            outcomes=outcomes,
            h_trajectory=learner.get_h_trajectory(),
            scheduled_intervals=scheduled_intervals
        )
    
    def __repr__(self):
        return (f"SM2Scheduler(init={self.initial_interval}d, "
                f"growth={self.growth_factor}x)")


class FullSM2Scheduler:
    """
    More complete SM-2 implementation with easiness factor.
    
    This version tracks an "easiness factor" (EF) that affects
    interval growth, similar to the original SM-2 algorithm.
    """
    
    def __init__(
        self,
        initial_interval: float = 1.0,
        initial_ef: float = 2.5,
        min_ef: float = 1.3,
        max_interval: float = 365.0
    ):
        """
        Initialize the full SM-2 scheduler.
        
        Args:
            initial_interval: Starting interval for new items
            initial_ef: Initial easiness factor
            min_ef: Minimum easiness factor
            max_interval: Maximum allowed interval
        """
        self.initial_interval = initial_interval
        self.initial_ef = initial_ef
        self.min_ef = min_ef
        self.max_interval = max_interval
        
        # State
        self._interval = initial_interval
        self._ef = initial_ef
        self._repetition = 0
    
    def update(self, quality: int):
        """
        Update scheduler state based on recall quality.
        
        Args:
            quality: Quality of recall (0-5)
                    0-2: Incorrect (interval resets)
                    3: Correct with difficulty
                    4: Correct with hesitation
                    5: Perfect recall
        """
        if quality >= 3:
            # Correct response
            if self._repetition == 0:
                self._interval = 1
            elif self._repetition == 1:
                self._interval = 6
            else:
                self._interval = min(self._interval * self._ef, self.max_interval)
            self._repetition += 1
        else:
            # Incorrect response
            self._repetition = 0
            self._interval = 1
        
        # Update easiness factor
        self._ef = max(
            self.min_ef,
            self._ef + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))
        )
    
    def get_interval(self) -> float:
        """Get the current scheduled interval."""
        return self._interval
    
    def reset(self):
        """Reset scheduler state."""
        self._interval = self.initial_interval
        self._ef = self.initial_ef
        self._repetition = 0
    
    def run_simulation(
        self,
        learner: SimulatedLearner,
        total_time: float,
        seed: Optional[int] = None
    ) -> SchedulingResult:
        """
        Run the full SM-2 scheduler on a learner.
        
        Args:
            learner: The learner to schedule reviews for
            total_time: Total simulation time in days
            seed: Random seed for reproducibility
            
        Returns:
            SchedulingResult with all metrics
        """
        if seed is not None:
            np.random.seed(seed)
        
        learner.reset()
        self.reset()
        initial_h = learner.h
        
        review_times = []
        outcomes = []
        scheduled_intervals = []
        current_time = 0.0
        
        while current_time < total_time:
            interval = self.get_interval()
            scheduled_intervals.append(interval)
            
            if current_time + interval > total_time:
                break
            
            # Conduct review
            outcome = learner.review(interval)
            current_time += interval
            
            # Convert binary outcome to SM-2 quality
            quality = 4 if outcome else 2
            self.update(quality)
            
            review_times.append(current_time)
            outcomes.append(outcome)
        
        time_since_last = 0 if not review_times else total_time - review_times[-1]
        final_retention = learner.recall_probability(time_since_last)
        
        return SchedulingResult(
            learner_id=learner.learner_id,
            initial_h=initial_h,
            final_h=learner.h,
            num_reviews=len(review_times),
            correct_recalls=sum(outcomes),
            final_retention=final_retention,
            total_time=total_time,
            review_times=review_times,
            outcomes=outcomes,
            h_trajectory=learner.get_h_trajectory(),
            scheduled_intervals=scheduled_intervals
        )


def verify_sm2_scheduler():
    """Verify the SM-2 scheduler works correctly."""
    print("=" * 60)
    print("SM-2 SCHEDULER VERIFICATION")
    print("=" * 60)
    
    scheduler = SM2Scheduler(initial_interval=1.0, growth_factor=2.0)
    print(f"\nScheduler: {scheduler}")
    
    # Test interval progression
    print("\n📈 Interval progression on consecutive correct recalls:")
    scheduler._current_interval = scheduler.initial_interval
    learner = SimulatedLearner(learner_id=0, h0=10.0)
    
    intervals = []
    for i in range(8):
        if i == 0:
            interval = scheduler.get_next_review_interval(learner, None)
        else:
            interval = scheduler.get_next_review_interval(learner, True)
        intervals.append(interval)
    
    print(f"  Intervals: {[f'{x:.0f}d' for x in intervals]}")
    print(f"  (Expected: 1, 2, 4, 8, 16, 32, 60, 60)")  # Cap at max
    
    # Test reset on failure
    print("\n↩️  Interval after failure:")
    scheduler._current_interval = 32.0
    interval = scheduler.get_next_review_interval(learner, False)
    print(f"  After failure at 32d: interval = {interval:.0f}d (should be 1)")
    
    # Test on diverse learners
    print("\n📊 Testing on diverse learners (30-day simulation):")
    print("-" * 50)
    
    np.random.seed(42)
    test_h0_values = [2.0, 5.0, 10.0, 15.0, 20.0]
    
    for h0 in test_h0_values:
        learner = SimulatedLearner(learner_id=0, h0=h0)
        scheduler = SM2Scheduler()  # Fresh scheduler for each learner
        result = scheduler.run_simulation(learner, total_time=30.0, seed=42)
        
        print(f"\n  Learner h0={h0:.1f}:")
        print(f"    Reviews: {result.num_reviews}")
        print(f"    Correct: {result.correct_recalls} ({result.correct_recalls/max(1,result.num_reviews):.1%})")
        print(f"    Final h: {result.final_h:.2f}")
        print(f"    Final retention: {result.final_retention:.2%}")
        print(f"    Interval progression: {[f'{x:.0f}' for x in result.scheduled_intervals[:5]]}...")
    
    print("\n" + "=" * 60)
    print("✅ SM-2 scheduler verification complete!")
    print("=" * 60)
    print("\n📌 Key observation: SM-2 adapts intervals based on outcomes,")
    print("   but doesn't model the underlying memory dynamics (half-life).")
    
    return True


if __name__ == "__main__":
    verify_sm2_scheduler()
