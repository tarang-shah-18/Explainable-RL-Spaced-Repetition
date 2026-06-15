import pytest
import os
import tempfile
import numpy as np
import torch
from rl_core.agents.double_dqn_agent import DoubleDQNAgent

def test_ddqn_agent_initialization():
    agent = DoubleDQNAgent(
        n_observations=6,
        n_actions=4,
        batch_size=8,
        gamma=0.99,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=100
    )
    assert agent.policy_net is not None
    assert agent.target_net is not None
    assert agent.batch_size == 8
    assert len(agent.memory) == 0

def test_select_action():
    agent = DoubleDQNAgent(n_observations=6, n_actions=4)
    state = np.array([0.5, 0.5, 0.8, 0.1, 0.0, 0.2], dtype=np.float32)
    action = agent.select_action(state, evaluate=True)
    assert 0 <= action < 4

def test_store_transition():
    agent = DoubleDQNAgent(n_observations=6, n_actions=4)
    state = np.array([0.5, 0.5, 0.8, 0.1, 0.0, 0.2], dtype=np.float32)
    next_state = np.array([0.6, 0.5, 0.9, 0.2, 1.0, 0.1], dtype=np.float32)
    agent.store_transition(state, 2, 1.0, next_state, False)
    assert len(agent.memory) == 1

def test_save_and_load():
    agent = DoubleDQNAgent(n_observations=6, n_actions=4)
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "model.pth")
        agent.save(model_path)
        assert os.path.exists(model_path)
        
        # Load weights into a new agent instance
        new_agent = DoubleDQNAgent(n_observations=6, n_actions=4)
        new_agent.load(model_path)
        assert new_agent.policy_net is not None
