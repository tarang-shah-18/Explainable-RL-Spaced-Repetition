import os
import sys
import yaml
import math
import numpy as np
import matplotlib.pyplot as plt

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None
    print("Warning: tensorboard not installed. To use TensorBoard logging, run 'pip install tensorboard'.")

# Add project root to sys path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

from rl_core.env.gym_env import SpacedRepetitionGymEnv
from rl_core.agents.double_dqn_agent import DoubleDQNAgent
from rl_core.cognitive.memory_model import SimulatedLearner

RESULTS_DIR = os.path.join(project_root, 'results', 'ddqn_pipeline')
LOGS_DIR = os.path.join(project_root, 'logs', 'tensorboard')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)


def load_config(config_path: str) -> dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def evaluate_agent(agent, env_config: dict, num_episodes: int = 15) -> float:
    """
    Evaluates the agent with greedy deterministic action selection (eps=0).
    It tests equally across fast, average, and slow archetypes.
    """
    eval_env = SpacedRepetitionGymEnv(**env_config)
    archetypes = ['fast', 'average', 'slow']
    total_rewards = []
    
    for episode in range(num_episodes):
        arch = archetypes[episode % len(archetypes)]
        eval_env.learner = SimulatedLearner.create_archetype(learner_id=episode, archetype=arch)
        state, _ = eval_env.reset()
        episode_reward = 0.0
        
        while True:
            # Evaluate=True forces greedy action selection
            action = agent.select_action(state, evaluate=True)
            next_state, reward, terminated, truncated, _ = eval_env.step(action)
            episode_reward += reward
            state = next_state
            
            if terminated or truncated:
                break
                
        total_rewards.append(episode_reward)
        
    return float(np.mean(total_rewards))


def plot_static_curves(rewards: list, losses: list, evals: list, eval_freq: int):
    """Generates and saves standard matplotlib static curves."""
    fig, axs = plt.subplots(3, 1, figsize=(10, 15))
    
    # 1. Training Reward Curve
    window = 50
    moving_avg = [np.mean(rewards[max(0, i-window):i+1]) for i in range(len(rewards))]
    axs[0].plot(rewards, alpha=0.3, color='blue', label='Train Reward')
    axs[0].plot(moving_avg, color='red', linewidth=2, label=f'Moving Avg ({window})')
    axs[0].set_title('Training Reward Curve')
    axs[0].set_xlabel('Episode')
    axs[0].set_ylabel('Reward')
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)
    
    # 2. Loss Curve
    loss_moving_avg = [np.mean(losses[max(0, i-window):i+1]) for i in range(len(losses))]
    axs[1].plot(losses, alpha=0.3, color='orange', label='Loss')
    axs[1].plot(loss_moving_avg, color='darkred', linewidth=2, label=f'Moving Avg ({window})')
    axs[1].set_title('Bellman Loss Curve')
    axs[1].set_xlabel('Episode')
    axs[1].set_ylabel('Huber Loss')
    axs[1].legend()
    axs[1].grid(True, alpha=0.3)
    
    # 3. Evaluation Curve
    eval_x = [i * eval_freq for i in range(len(evals))]
    axs[2].plot(eval_x, evals, color='green', marker='o', linestyle='-', linewidth=2, label='Eval Score')
    axs[2].set_title('Evaluation Curve (Greedy)')
    axs[2].set_xlabel('Episode')
    axs[2].set_ylabel('Mean Reward')
    axs[2].legend()
    axs[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, 'ddqn_training_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved static performance curves to: {save_path}")
    plt.close()


def main():
    print("=" * 60)
    print("DOUBLE DQN (DDQN) RESEARCH PIPELINE")
    print("=" * 60)
    
    config_path = os.path.join(project_root, 'configs', 'ddqn.yaml')
    config = load_config(config_path)
    
    env_cfg = config['env']
    agent_cfg = config['agent']
    train_cfg = config['training']
    
    env = SpacedRepetitionGymEnv(**env_cfg)
    agent = DoubleDQNAgent(n_observations=6, n_actions=9, **agent_cfg)
    
    # TensorBoard
    tb_writer = SummaryWriter(LOGS_DIR) if SummaryWriter else None
    
    # Trackers
    train_rewards = []
    train_losses = []
    eval_scores = []
    
    # Early Stopping Variables
    best_eval_score = -float('inf')
    epochs_without_improvement = 0
    patience = train_cfg['patience']
    best_model_path = os.path.join(project_root, 'results', 'models', 'best_ddqn_model.pth')
    
    print(f"Starting pipeline. Max Episodes: {train_cfg['num_episodes']} | Patience: {patience}")
    
    for episode in range(train_cfg['num_episodes']):
        # Randomize Archetype
        arch_choice = np.random.choice(['fast', 'average', 'slow'])
        env.learner = SimulatedLearner.create_archetype(learner_id=episode, archetype=arch_choice)
        
        state, _ = env.reset()
        episode_reward = 0.0
        episode_losses = []
        
        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.store_transition(state, action, reward, next_state, done)
            loss = agent.optimize_model()
            
            if loss > 0:
                episode_losses.append(loss)
                
            state = next_state
            episode_reward += reward
            
            if done:
                break
                
        # Logging Train Stats
        train_rewards.append(episode_reward)
        mean_loss = float(np.mean(episode_losses)) if episode_losses else 0.0
        train_losses.append(mean_loss)
        
        if tb_writer:
            tb_writer.add_scalar('Train/Reward', episode_reward, episode)
            tb_writer.add_scalar('Train/Loss', mean_loss, episode)
            tb_writer.add_scalar('Train/Epsilon', agent.eps_end + (agent.eps_start - agent.eps_end) * math.exp(-1. * agent.steps_done / agent.eps_decay), episode)
            
        # Evaluation & Checkpointing Loop
        if (episode + 1) % train_cfg['eval_freq'] == 0:
            eval_score = evaluate_agent(agent, env_cfg, num_episodes=train_cfg['eval_episodes'])
            eval_scores.append(eval_score)
            
            if tb_writer:
                tb_writer.add_scalar('Eval/Mean_Reward', eval_score, episode)
                
            print(f"Episode {(episode+1):5d} | Train Reward (Moving Avg 50): {np.mean(train_rewards[-50:]):7.2f} | Eval Score: {eval_score:7.2f}")
            
            # Early Stopping Check
            if eval_score > best_eval_score:
                best_eval_score = eval_score
                epochs_without_improvement = 0
                agent.save(best_model_path)
                print(f"  [CHECKPOINT] New best eval score! Saved model weights.")
            else:
                epochs_without_improvement += 1
                print(f"  [EARLY STOPPING] No improvement for {epochs_without_improvement}/{patience} evals.")
                
                if epochs_without_improvement >= patience:
                    print(f"\n[!] EARLY STOPPING TRIGGERED at episode {episode+1}. Best Eval: {best_eval_score:.2f}")
                    break

    # Cleanup
    if tb_writer:
        tb_writer.close()
        
    print("\nTraining Pipeline Complete.")
    
    # Generate final plots
    plot_static_curves(train_rewards, train_losses, eval_scores, train_cfg['eval_freq'])

if __name__ == "__main__":
    main()
