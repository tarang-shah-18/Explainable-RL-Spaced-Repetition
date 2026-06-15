"""
Baseline A: Fixed Half-Life Scheduler
======================================
A naive scheduling approach that assumes all learners have the same memory.

Key characteristics:
- No personalization (everyone has h = 10)
- Fixed review intervals
- Serves as a lower bound for comparison

This baseline demonstrates what happens when we ignore individual differences
in memory strength.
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


class FixedHalfLifeScheduler:
    """
    Scheduler that assumes a fixed half-life for all learners.
    
    This is the simplest possible scheduler and serves as a baseline.
    It schedules reviews at fixed intervals based on an assumed universal
    half-life, ignoring individual learner differences.
    
    Attributes:
        assumed_h: The half-life assumed for all learners
        target_retention: Target recall probability for scheduling
    """
    
    def __init__(
        self,
        assumed_h: float = 10.0,
        target_retention: float = 0.7
    ):
        """
        Initialize the fixed scheduler.
        
        Args:
            assumed_h: Assumed half-life for all learners (default: 10 days)
            target_retention: Target recall probability when scheduling reviews
        """
        self.assumed_h = assumed_h
        self.target_retention = target_retention
        
        # Calculate fixed interval from target retention
        # P(recall) = exp(-Δt / h) => Δt = -h * ln(P)
        self.fixed_interval = -self.assumed_h * np.log(self.target_retention)
    
    def get_next_review_interval(self, learner: SimulatedLearner) -> float:
        """
        Get the next review interval (always returns the same fixed interval).
        
        Args:
            learner: The learner (ignored in this baseline)
            
        Returns:
            Fixed review interval in days
        """
        # Note: We intentionally ignore the learner's actual state
        return self.fixed_interval
    
    def run_simulation(
        self,
        learner: SimulatedLearner,
        total_time: float,
        seed: Optional[int] = None
    ) -> SchedulingResult:
        """
        Run the scheduler on a learner for a specified time period.
        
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
        
        review_times = []
        outcomes = []
        current_time = 0.0
        
        while current_time < total_time:
            # Get next review interval
            interval = self.get_next_review_interval(learner)
            
            # Cap to not exceed total time
            if current_time + interval > total_time:
                break
            
            # Conduct review
            outcome = learner.review(interval)
            current_time += interval
            
            review_times.append(current_time)
            outcomes.append(outcome)
        
        # Calculate final retention (probability of recall if tested now)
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
            h_trajectory=learner.get_h_trajectory()
        )
    
    def __repr__(self):
        return (f"FixedHalfLifeScheduler(assumed_h={self.assumed_h}, "
                f"interval={self.fixed_interval:.1f}d)")


def verify_fixed_scheduler():
    """Verify the fixed scheduler works correctly."""
    print("=" * 60)
    print("FIXED SCHEDULER VERIFICATION")
    print("=" * 60)
    
    scheduler = FixedHalfLifeScheduler(assumed_h=10.0, target_retention=0.7)
    print(f"\nScheduler: {scheduler}")
    print(f"Fixed interval: {scheduler.fixed_interval:.2f} days")
    
    # Test on learners with different actual half-lives
    print("\n📊 Testing on diverse learners (30-day simulation):")
    print("-" * 50)
    
    np.random.seed(42)
    test_h0_values = [2.0, 5.0, 10.0, 15.0, 20.0]
    
    for h0 in test_h0_values:
        learner = SimulatedLearner(learner_id=0, h0=h0)
        result = scheduler.run_simulation(learner, total_time=30.0, seed=42)
        
        print(f"\n  Learner h0={h0:.1f}:")
        print(f"    Reviews: {result.num_reviews}")
        print(f"    Correct: {result.correct_recalls} ({result.correct_recalls/result.num_reviews:.1%})")
        print(f"    Final h: {result.final_h:.2f}")
        print(f"    Final retention: {result.final_retention:.2%}")
    
    print("\n" + "=" * 60)
    print("✅ Fixed scheduler verification complete!")
    print("=" * 60)
    print("\n⚠️  Notice: The scheduler ignores learner differences!")
    print("    Learners with low h0 struggle, while high h0 learners are over-reviewed.")
    
    return True


if __name__ == "__main__":
    verify_fixed_scheduler()
