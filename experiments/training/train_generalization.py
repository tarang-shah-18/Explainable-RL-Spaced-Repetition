import os
import sys
import yaml
import math
import numpy as np
import torch

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

from rl_core.env.gym_env import SpacedRepetitionGymEnv
from rl_core.agents.double_dqn_agent import DoubleDQNAgent
from rl_core.cognitive.memory_model import SimulatedLearner

RESULTS_DIR = os.path.join(project_root, 'results', 'generalization')
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_config(config_path: str) -> dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def main():
    print("=" * 60)
    print("GENERALIZATION TRAINING (OOD: Fast/Average -> Slow)")
    print("=" * 60)
    
    config_path = os.path.join(project_root, 'configs', 'ddqn.yaml')
    if not os.path.exists(config_path):
        # Create a default config if it doesn't exist
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        default_config = {
            'env': {'max_steps': 50},
            'agent': {'batch_size': 64, 'gamma': 0.99, 'eps_start': 0.9, 'eps_end': 0.05, 'eps_decay': 1000, 'target_update': 10, 'lr': 1e-4},
            'training': {'num_episodes': 1000, 'eval_freq': 50, 'eval_episodes': 10, 'patience': 10}
        }
        with open(config_path, 'w') as f:
            yaml.dump(default_config, f)
            
    config = load_config(config_path)
    env_cfg = config.get('env', {'max_steps': 50})
    agent_cfg = config.get('agent', {})
    
    env = SpacedRepetitionGymEnv(**env_cfg)
    agent = DoubleDQNAgent(n_observations=6, n_actions=9, **agent_cfg)
    
    # We will train for a quick 300 episodes for demonstration
    num_episodes = 300
    
    print(f"Training Double DQN exclusively on 'Fast' and 'Average' learners for {num_episodes} episodes...")
    
    for episode in range(num_episodes):
        # ONLY select fast or average
        arch_choice = np.random.choice(['fast', 'average'])
        env.learner = SimulatedLearner.create_archetype(learner_id=episode, archetype=arch_choice)
        
        state, _ = env.reset()
        episode_reward = 0.0
        
        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.store_transition(state, action, reward, next_state, done)
            agent.optimize_model()
                
            state = next_state
            episode_reward += reward
            
            if done:
                break
                
        if (episode + 1) % 50 == 0:
            print(f"Episode {episode+1:4d}/{num_episodes} | Archetype: {arch_choice:7s} | Reward: {episode_reward:.2f}")

    # Save OOD weights
    save_path = os.path.join(RESULTS_DIR, 'ood_ddqn_model.pth')
    agent.save(save_path)
    print(f"\n[SUCCESS] OOD Training Complete! Weights saved to: {save_path}")

if __name__ == "__main__":
    main()
