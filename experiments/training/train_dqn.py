import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add project root to sys path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

from rl_core.env.gym_env import SpacedRepetitionGymEnv
from rl_core.agents.double_dqn_agent import DoubleDQNAgent
from rl_core.cognitive.memory_model import SimulatedLearner

RESULTS_DIR = os.path.join(project_root, 'results', 'dqn_training')
os.makedirs(RESULTS_DIR, exist_ok=True)

def plot_learning_curve(rewards: list, window: int = 50):
    """Plots a moving average of the episodic rewards."""
    plt.figure(figsize=(10, 5))
    
    # Calculate moving average
    moving_avg = [np.mean(rewards[max(0, i-window):i+1]) for i in range(len(rewards))]
    
    plt.plot(rewards, alpha=0.3, color='blue', label='Episode Reward')
    plt.plot(moving_avg, color='red', linewidth=2, label=f'{window}-Episode Moving Avg')
    
    plt.title('DQN Agent Learning Curve (Spaced Repetition)')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    save_path = os.path.join(RESULTS_DIR, 'dqn_learning_curve.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved learning curve to: {save_path}")
    plt.close()

def main():
    print("=" * 60)
    print("DOUBLE DEEP Q-NETWORK (DDQN) TRAINING PIPELINE")
    print("=" * 60)
    
    num_episodes = 500
    max_steps_per_episode = 30
    
    env = SpacedRepetitionGymEnv(max_steps=max_steps_per_episode)
    agent = DoubleDQNAgent(
        n_observations=6,
        n_actions=9,
        batch_size=64,
        gamma=0.99,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=2000,
        lr=5e-4
    )
    
    episode_rewards = []
    
    print(f"Starting training for {num_episodes} episodes...")
    for episode in range(num_episodes):
        
        # We can dynamically inject random archetypes to make it generalize
        arch_choice = np.random.choice(['fast', 'average', 'slow'])
        env.learner = SimulatedLearner.create_archetype(learner_id=episode, archetype=arch_choice)
        
        state, _ = env.reset()
        total_reward = 0
        
        while True:
            # 1. Select Action
            action = agent.select_action(state)
            
            # 2. Step Environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 3. Store Transition
            agent.store_transition(state, action, reward, next_state, done)
            
            # 4. Optimize Model
            loss = agent.optimize_model()
            
            state = next_state
            total_reward += reward
            
            if done:
                break
                
        episode_rewards.append(total_reward)
        
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            print(f"Episode {episode+1:4d} | Avg Reward (last 50): {avg_reward:7.2f} | Epsilon: {agent.eps_end + (agent.eps_start - agent.eps_end) * math.exp(-1. * agent.steps_done / agent.eps_decay):.3f}")

    print("\nTraining Complete!")
    
    # Save the model weights
    model_path = os.path.join(RESULTS_DIR, 'dqn_policy_net.pth')
    agent.save(model_path)
    print(f"Saved DQN weights to: {model_path}")
    
    # Plot performance
    plot_learning_curve(episode_rewards)

if __name__ == "__main__":
    import math # needed in the logging print loop
    main()
