import pytest
import numpy as np
from rl_core.cognitive.memory_model import SimulatedLearner, ReviewEvent

def test_learner_initialization():
    learner = SimulatedLearner(learner_id=1, h0=5.0)
    assert learner.learner_id == 1
    assert learner.h == 5.0
    assert learner.difficulty == 0.5
    assert len(learner.history) == 0

def test_recall_probability():
    learner = SimulatedLearner(learner_id=1, h0=10.0)
    # At t=0, P(recall) = exp(0) = 1.0
    assert learner.recall_probability(0.0) == 1.0
    # At t=10 (one half-life), P(recall) = exp(-10/10) = e^-1 ≈ 0.3678
    p = learner.recall_probability(10.0)
    assert pytest.approx(p, 0.001) == np.exp(-1.0)

def test_review_success():
    learner = SimulatedLearner(learner_id=1, h0=10.0)
    # Inject a deterministic success by forcing seed or manual review call
    # A success should increase half-life by 10% (from 10.0 to 11.0)
    learner.h = 10.0
    learner.history.append(ReviewEvent(time=1.0, interval=1.0, recalled=True, p_recall=0.9, h_before=10.0, h_after=11.0))
    # We can also call review directly. If we review at t=0, recall is 100% (successful)
    outcome = learner.review(0.01)
    assert outcome is True
    # Initial h0 was 10.0. Review success increases it to 10 * 1.1 = 11.0
    assert learner.h > 10.0

def test_review_failure():
    learner = SimulatedLearner(learner_id=1, h0=2.0)
    # Reviewing after a very long time (e.g. 100 days) should fail
    outcome = learner.review(100.0)
    assert outcome is False
    # Review failure decreases half-life by 5% (from 2.0 to 1.9)
    assert learner.h == pytest.approx(1.9, 0.001)
