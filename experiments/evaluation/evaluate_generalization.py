import os
import sys
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

from rl_core.env.gym_env import SpacedRepetitionGymEnv
from rl_core.agents.double_dqn_agent import DoubleDQNAgent
from rl_core.baselines.sm2_scheduler import SM2Scheduler
from rl_core.baselines.fixed_scheduler import FixedScheduler
from rl_core.cognitive.memory_model import SimulatedLearner
from rl_core.evaluator import Evaluator

RESULTS_DIR = os.path.join(project_root, 'results', 'generalization')
os.makedirs(RESULTS_DIR, exist_ok=True)

class OODEvaluator(Evaluator):
    """Custom Evaluator that forces the environment to spawn 'slow' learners."""
    def evaluate_scheduler(self, name: str, scheduler, num_episodes: int = 50):
        logger = super().evaluate_scheduler(name, scheduler, num_episodes=0) # dummy call to setup structure if needed
        # We rewrite the loop to inject the learner
        from rl_core.evaluator import MetricLogger
        logger = MetricLogger()
        
        for ep in range(num_episodes):
            self.env.learner = SimulatedLearner.create_archetype(learner_id=ep, archetype='slow')
            state, info = self.env.reset()
            if hasattr(scheduler, 'reset'):
                scheduler.reset()
                
            done = False
            truncated = False
            
            while not done and not truncated:
                # If DoubleDQN, we evaluate
                if hasattr(scheduler, 'select_action') and 'evaluate' in scheduler.select_action.__code__.co_varnames:
                    action = scheduler.select_action(state, evaluate=True)
                else:
                    action = scheduler.select_action(state)
                    
                next_state, reward, done, truncated, info = self.env.step(action)
                
                recall_prob = info.get('p_before', state[2] if len(state) > 2 else 0.5)
                correct = info.get('recalled', True)
                cost = -reward if reward < 0 else 0
                
                logger.log_step(recall_prob, correct, cost)
                
                if hasattr(scheduler, 'update'):
                    scheduler.update(reward, correct)
                    
                state = next_state
                
        self.results[name] = logger.compute_metrics()

def main():
    print("=" * 60)
    print("OOD GENERALIZATION EVALUATION (Tested on 'Slow' Learners)")
    print("=" * 60)
    
    config_path = os.path.join(project_root, 'configs', 'ddqn.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
        
    env_cfg = config.get('env', {'max_steps': 50})
    agent_cfg = config.get('agent', {})
    action_space = [1, 2, 3, 5, 7, 10, 15, 21, 30]
    
    env = SpacedRepetitionGymEnv(**env_cfg)
    evaluator = OODEvaluator(env)
    
    # 1. Load trained DDQN
    print("Evaluating Trained Double DQN (OOD)...")
    ddqn = DoubleDQNAgent(n_observations=6, n_actions=9, **agent_cfg)
    model_path = os.path.join(RESULTS_DIR, 'ood_ddqn_model.pth')
    if os.path.exists(model_path):
        try:
            ddqn.load(model_path)
        except Exception as e:
            print(f"Warning: Failed to load trained weights from {model_path} ({e}). Using untrained DDQN.")
    else:
        print(f"Warning: Could not find trained weights at {model_path}. Using untrained DDQN.")
        
    evaluator.evaluate_scheduler("Double DQN", ddqn, num_episodes=50)
    
    # 2. SM-2
    print("Evaluating SM-2...")
    sm2 = SM2Scheduler(action_space)
    evaluator.evaluate_scheduler("SM-2 Algorithm", sm2, num_episodes=50)
    
    # 3. Fixed
    print("Evaluating Fixed Scheduler (3 Days)...")
    fixed = FixedScheduler(action_space, fixed_action_index=2)
    evaluator.evaluate_scheduler("Fixed (3 Days)", fixed, num_episodes=50)
    
    # Generate tables
    df = evaluator.generate_experiment_table(output_dir=RESULTS_DIR)
    
    # ---------------------------------------------------------
    # GENERATE IEEE-QUALITY PUBLICATION PLOTS
    # ---------------------------------------------------------
    print("Generating IEEE publication plots...")
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
    
    # Melt dataframe for seaborn barplot
    df_reset = df.reset_index()
    df_reset.columns = ['Model'] + list(df.columns)
    
    # Plot 1: Retention Rate & Average Recall
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    sns.barplot(data=df_reset, x='Model', y='Retention Rate (%)', hue='Model', palette='viridis', legend=False, ax=axes[0])
    axes[0].set_title("Retention Rate on 'Slow' Learners")
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Retention (%)")
    
    # Plot 2: Scheduling Cost (Lower is better)
    sns.barplot(data=df_reset, x='Model', y='Scheduling Cost', hue='Model', palette='magma', legend=False, ax=axes[1])
    axes[1].set_title("Scheduling Penalty Cost (Lower is Better)")
    axes[1].set_ylabel("Accumulated Cost")
    
    # Plot 3: Learning Efficiency
    sns.barplot(data=df_reset, x='Model', y='Learning Efficiency', hue='Model', palette='crest', legend=False, ax=axes[2])
    axes[2].set_title("Learning Efficiency")
    axes[2].set_ylabel("Efficiency Ratio")
    
    for ax in axes:
        ax.set_xlabel("")
        ax.tick_params(axis='x', rotation=15)
        
    plt.suptitle("Zero-Shot Generalization Performance on Unseen 'Slow' Demographics", y=1.05, fontsize=18, fontweight='bold')
    plt.tight_layout()
    
    plot_path = os.path.join(RESULTS_DIR, 'generalization_metrics.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved IEEE plots to: {plot_path}")
    print("\nExperiment Complete!")

if __name__ == "__main__":
    main()
