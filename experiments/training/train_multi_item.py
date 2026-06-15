import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

from rl_core.env.multi_item_env import MultiItemGymEnv
from rl_core.agents.double_dqn_agent import DoubleDQNAgent
from rl_core.population.population_generator import PopulationGenerator

def smooth(scalars, weight=0.9):
    last = scalars[0]
    smoothed = []
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed

def main():
    print("=" * 60)
    print("PHASE 2: MULTI-ITEM TRAINING (DYNAMIC DIFFICULTY & BUDGET)")
    print("=" * 60)
    
    # 1. Setup Empirical Data
    profiles_path = os.path.join(project_root, 'data', 'processed', 'learner_profiles.csv')
    population = None
    if os.path.exists(profiles_path):
        print("Loading empirical distributions...")
        gen = PopulationGenerator(profiles_path)
        population = gen.generate_population(n_learners=2000)
    else:
        print("Warning: Real dataset not found. Using default synthetic logic.")

    # 2. Setup Multi-Item Environment
    env = MultiItemGymEnv(
        deck_size=50,
        max_days=60,
        budget_per_day=10,
        use_empirical_data=(population is not None),
        empirical_population=population
    )
    
    # 3. Setup Agent (9 features)
    agent_cfg = {'batch_size': 64, 'lr': 3e-4, 'gamma': 0.99, 'epsilon_decay': 0.995, 'epsilon_min': 0.05}
    agent = DoubleDQNAgent(n_observations=10, n_actions=9, **agent_cfg)
    
    NUM_EPISODES = 200
    
    rewards_history = []
    global_retention_history = []
    
    print(f"Training Double DQN for {NUM_EPISODES} episodes on Multi-Item Env...")
    for ep in tqdm(range(NUM_EPISODES)):
        state, _ = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, truncated, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            
        rewards_history.append(total_reward)
        global_retention_history.append(env.get_global_retention())

    # 4. Save and Plot
    out_dir = os.path.join(project_root, 'results', 'multi_item')
    os.makedirs(out_dir, exist_ok=True)
    
    # Save weights
    model_path = os.path.join(project_root, 'results', 'models', 'multi_item_ddqn.pth')
    agent.save(model_path)
    print(f"\nModel saved to {model_path}")
    
    # Plotting
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(rewards_history, alpha=0.3, color='blue')
    plt.plot(smooth(rewards_history), color='blue', linewidth=2)
    plt.title('Training Rewards (Multi-Item Env)')
    plt.xlabel('Episode')
    plt.ylabel('Cumulative Reward')
    
    plt.subplot(1, 2, 2)
    plt.plot(global_retention_history, alpha=0.3, color='green')
    plt.plot(smooth(global_retention_history), color='green', linewidth=2)
    plt.title('Final Global Retention per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Average P(recall) across Deck')
    
    plt.tight_layout()
    plot_path = os.path.join(out_dir, 'training_curves.png')
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"Training plots saved to {plot_path}")
    print("\n[Phase 2 Training Complete]")

if __name__ == "__main__":
    main()
