import pytest
import os
import pandas as pd
import tempfile
from rl_core.population.population_generator import PopulationGenerator
from rl_core.cognitive.memory_model import SimulatedLearner

def test_population_generator_with_mock_data():
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a mock learner profiles CSV
        profiles_path = os.path.join(tmpdir, "learner_profiles.csv")
        data = {
            'h0': [2.0, 5.0, 10.0, 15.0, 8.0],
            'difficulty': [0.2, 0.4, 0.6, 0.8, 0.5]
        }
        pd.DataFrame(data).to_csv(profiles_path, index=False)
        
        gen = PopulationGenerator(profiles_path)
        population = gen.generate_population(n_learners=10)
        
        assert len(population) == 10
        assert isinstance(population, pd.DataFrame)
        assert 'memory_strength' in population.columns
        assert 'learning_speed' in population.columns

def test_archetype_creation():
    fast = SimulatedLearner.create_archetype(learner_id=1, archetype='fast')
    average = SimulatedLearner.create_archetype(learner_id=2, archetype='average')
    slow = SimulatedLearner.create_archetype(learner_id=3, archetype='slow')
    
    assert fast.h0 > average.h0
    assert average.h0 > slow.h0
    assert fast.difficulty < slow.difficulty
