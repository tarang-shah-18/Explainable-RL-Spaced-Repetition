import os
import sys
import yaml
import numpy as np
import pandas as pd
import torch

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

from rl_core.env.gym_env import SpacedRepetitionGymEnv
from rl_core.agents.double_dqn_agent import DoubleDQNAgent
from rl_core.cognitive.memory_model import SimulatedLearner
from rl_core.evaluator import Evaluator

RESULTS_DIR = os.path.join(project_root, 'results', 'ablation')
os.makedirs(RESULTS_DIR, exist_ok=True)

def train_ablated_agent(ablated_feature: str, num_episodes: int = 250) -> DoubleDQNAgent:
    """Trains a fresh DDQN agent with a specific feature ablated from the environment state."""
    env = SpacedRepetitionGymEnv(ablated_feature=ablated_feature, max_steps=50)
    agent = DoubleDQNAgent(n_observations=6, n_actions=9, batch_size=64, lr=1e-4)
    
    for episode in range(num_episodes):
        arch_choice = np.random.choice(['fast', 'average', 'slow'])
        env.learner = SimulatedLearner.create_archetype(learner_id=episode, archetype=arch_choice)
        state, _ = env.reset()
        
        done = False
        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.store_transition(state, action, reward, next_state, done)
            agent.optimize_model()
            state = next_state
            
    return agent

def evaluate_agent(agent: DoubleDQNAgent, ablated_feature: str, num_episodes: int = 50) -> dict:
    """Evaluates the trained agent using the exact same ablated environment."""
    env = SpacedRepetitionGymEnv(ablated_feature=ablated_feature, max_steps=50)
    evaluator = Evaluator(env)
    
    # We do a custom loop to enforce greedy action selection
    from rl_core.evaluator import MetricLogger
    logger = MetricLogger()
    
    for ep in range(num_episodes):
        arch_choice = ['fast', 'average', 'slow'][ep % 3]
        env.learner = SimulatedLearner.create_archetype(learner_id=ep, archetype=arch_choice)
        state, info = env.reset()
        
        done = False
        while not done:
            action = agent.select_action(state, evaluate=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            recall_prob = info.get('p_before', state[2] if len(state) > 2 else 0.5)
            correct = info.get('recalled', True)
            cost = -reward if reward < 0 else 0
            
            logger.log_step(recall_prob, correct, cost)
            state = next_state
            
    return logger.compute_metrics()

def main():
    print("=" * 60)
    print("COMPLETE ABLATION STUDY: FEATURE IMPORTANCE")
    print("=" * 60)
    
    ablation_targets = [
        (None, "Base DDQN (Full State)"),
        ('memory_strength', "Ablated Memory Strength (h)"),
        ('forgetting_rate', "Ablated Forgetting Rate (beta)"),
        ('review_count', "Ablated Review Count"),
        ('learner_type', "Ablated Learner Type")
    ]
    
    results = {}
    base_retention = 0.0
    
    for feature, name in ablation_targets:
        print(f"\n>> Training: {name}...")
        agent = train_ablated_agent(ablated_feature=feature, num_episodes=250)
        
        print(f">> Evaluating: {name}...")
        metrics = evaluate_agent(agent, ablated_feature=feature, num_episodes=50)
        
        retention = metrics['Retention Rate (%)']
        if feature is None:
            base_retention = retention
            degradation = 0.0
        else:
            degradation = base_retention - retention
            
        metrics['Performance Degradation (%)'] = round(degradation, 2)
        results[name] = metrics
        
        print(f"   Retention: {retention}% | Degradation: {degradation:.2f}%")
        
    # Generate tables
    df = pd.DataFrame.from_dict(results, orient='index')
    df.index.name = 'Model Variant'
    
    csv_path = os.path.join(RESULTS_DIR, 'ablation_results.csv')
    md_path = os.path.join(RESULTS_DIR, 'ablation_results.md')
    
    df.to_csv(csv_path)
    with open(md_path, 'w') as f:
        f.write("# Ablation Study Results\n\n")
        f.write(df.to_string())
        
    print("\n" + "=" * 60)
    print("ABLATION STUDY COMPLETE")
    print("=" * 60)
    print(df[['Retention Rate (%)', 'Performance Degradation (%)', 'Scheduling Cost', 'Learning Efficiency']])
    print(f"\nSaved results to {RESULTS_DIR}")

if __name__ == "__main__":
    main()
