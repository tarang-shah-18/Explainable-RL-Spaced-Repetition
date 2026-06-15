import os
import sys
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

from rl_core.env.gym_env import SpacedRepetitionGymEnv
from rl_core.agents.double_dqn_agent import DoubleDQNAgent
from rl_core.evaluation.explainability import ExplainabilityModule

RESULTS_DIR = os.path.join(project_root, 'results', 'explainability')
os.makedirs(RESULTS_DIR, exist_ok=True)

def main():
    print("=" * 60)
    print("EXPLAINABILITY & NEURAL NETWORK PROBING")
    print("=" * 60)
    
    # 1. Setup Environment and Agent
    env = SpacedRepetitionGymEnv(max_steps=50)
    
    agent_cfg = {'batch_size': 64, 'lr': 1e-4}
    ddqn = DoubleDQNAgent(n_observations=6, n_actions=9, **agent_cfg)
    
    # We load the weights from the generalization experiment as our prime model
    model_path = os.path.join(project_root, 'results', 'generalization', 'ood_ddqn_model.pth')
    if os.path.exists(model_path):
        try:
            ddqn.load(model_path)
            print(f">> Loaded trained DDQN from: {model_path}")
        except Exception as e:
            print(f">> Warning: Failed to load weights from {model_path} ({e}). Using random initialization!")
    else:
        print(f">> Warning: Could not find weights at {model_path}. Using random initialization!")
        
    explainer = ExplainabilityModule(ddqn, env)
    
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
    
    # -----------------------------------------------------------------
    # 1. Feature Importance (Saliency)
    # -----------------------------------------------------------------
    print("\n>> Computing Feature Importance (Gradient Saliency)...")
    df_saliency = explainer.compute_feature_importance_gradients(num_samples=5000)
    print(df_saliency.to_string(index=False))
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_saliency, x='Relative Importance (%)', y='Feature', hue='Feature', palette='Reds_r', legend=False)
    plt.title("Neural Network Feature Saliency (Gradient Sensitivity)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'feature_importance.png'), dpi=300)
    plt.close()
    
    # -----------------------------------------------------------------
    # 2. Policy Heatmap
    # -----------------------------------------------------------------
    print("\n>> Computing Policy Heatmap (Memory Strength vs Recall Probability)...")
    df_heatmap = explainer.compute_policy_heatmap(resolution=100)
    
    # Pivot for seaborn heatmap
    heatmap_data = df_heatmap.pivot(index='Recall Probability', columns='Memory Strength (Norm)', values='Chosen Interval')
    heatmap_data = heatmap_data.sort_index(ascending=False) # y-axis highest at top
    
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(heatmap_data, cmap='viridis', cbar_kws={'label': 'Scheduled Interval (Days)'})
    
    # Clean up ticks to avoid clutter (100x100 resolution is dense)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xticklabels([f"{x/100:.1f}" for x in range(0, 101, 20)])
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{1.0 - (y/100):.1f}" for y in range(0, 101, 20)])
    
    plt.title("DDQN Scheduling Policy Map")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'policy_heatmap.png'), dpi=300)
    plt.close()
    
    # -----------------------------------------------------------------
    # 3. Action Distributions & Review Intervals
    # -----------------------------------------------------------------
    print("\n>> Extracting Action Distributions and Interval Preferences...")
    stats = explainer.extract_episode_statistics(num_episodes=200)
    
    df_intervals = stats['interval_vs_review']
    
    # Action Distribution Plot
    dist_data = pd.DataFrame(list(stats['action_distribution'].items()), columns=['Interval (Days)', 'Count'])
    dist_data = dist_data.sort_values('Interval (Days)')
    
    plt.figure(figsize=(10, 5))
    sns.barplot(data=dist_data, x='Interval (Days)', y='Count', color='royalblue')
    plt.title("Overall Scheduling Action Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'action_distribution.png'), dpi=300)
    plt.close()
    
    # Interval Preference vs Review Count
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df_intervals, x='Review Count', y='Chosen Interval', hue='Learner Type', marker='o', errorbar=None)
    plt.title("Review Interval Progression over Time")
    plt.ylabel("Scheduled Interval (Days)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'interval_progression.png'), dpi=300)
    plt.close()
    
    print(f"\n[Success] Explainability figures saved to: {RESULTS_DIR}/")

if __name__ == "__main__":
    main()
