import pytest
import numpy as np
from rl_core.baselines.fixed import FixedHalfLifeScheduler
from rl_core.baselines.sm2 import SM2Scheduler as SM2SimScheduler
from rl_core.baselines.fixed_scheduler import FixedScheduler
from rl_core.baselines.sm2_scheduler import SM2Scheduler
from rl_core.baselines.random_scheduler import RandomScheduler
from rl_core.baselines.hlr_scheduler import HLRScheduler

def test_fixed_halflife_scheduler():
    scheduler = FixedHalfLifeScheduler(assumed_h=10.0, target_retention=0.7)
    # P = exp(-Δt/h) => Δt = -h * ln(P) = -10 * ln(0.7) ≈ 3.56 days
    assert pytest.approx(scheduler.fixed_interval, 0.01) == -10.0 * np.log(0.7)

def test_fixed_scheduler():
    action_space = [1, 3, 7, 14]
    scheduler = FixedScheduler(action_space=action_space, fixed_action_index=1)
    # Should always return fixed index 1
    state = np.array([0.5, 0.5, 0.8, 0.1, 0.0, 0.2])
    assert scheduler.select_action(state) == 1

def test_random_scheduler():
    action_space = [1, 3, 7, 14]
    scheduler = RandomScheduler(action_space=action_space)
    state = np.array([0.5, 0.5, 0.8, 0.1, 0.0, 0.2])
    actions = [scheduler.select_action(state) for _ in range(50)]
    assert all(0 <= a < len(action_space) for a in actions)
    assert len(set(actions)) > 1 # Random should pick multiple actions

def test_sm2_scheduler():
    action_space = [1, 3, 7, 14]
    scheduler = SM2Scheduler(action_space=action_space)
    # On first review, SM2 should pick default first interval
    state = np.array([0.5, 0.5, 0.8, 0.0, 0.0, 0.2])
    assert scheduler.select_action(state) == 0
