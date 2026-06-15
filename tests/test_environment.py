import pytest
import numpy as np
from rl_core.env.gym_env import SpacedRepetitionGymEnv
from rl_core.env.multi_item_env import MultiItemGymEnv

def test_gym_env_reset():
    env = SpacedRepetitionGymEnv(max_steps=10)
    state, info = env.reset()
    assert len(state) == 6  # 6 observation features
    assert env.steps == 0
    assert info['learner_id'] is not None

def test_gym_env_step():
    env = SpacedRepetitionGymEnv(max_steps=10)
    state, info = env.reset()
    
    # Step environment using an arbitrary action (e.g. action index 2 corresponding to 3 days interval)
    next_state, reward, terminated, truncated, info = env.step(2)
    assert len(next_state) == 6
    assert env.steps == 1
    assert not terminated
    assert not truncated

def test_multi_item_env_reset():
    env = MultiItemGymEnv(deck_size=5, max_days=10)
    state, info = env.reset()
    assert len(state) == 10  # 10 features for multi-item env state encoding
    assert env.current_day == 0
    assert info['deck_size'] == 5
