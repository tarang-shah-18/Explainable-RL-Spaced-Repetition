"""
Experiment Runner & Evaluation
=================================
Runs all scheduling methods on the same learners for fair comparison.
Generates all IEEE-required plots and tables.

Output:
- h(t) trajectories for 3-5 learners
- Retention vs. reviews comparison
- Action distribution per memory bucket
- Summary statistics table
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Dict, Any, Tuple
import json
import os
import sys
from datetime import datetime

# Add project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

from rl_core.cognitive.memory_model import SimulatedLearner, LearnerPopulation
from rl_core.baselines.fixed import FixedHalfLifeScheduler
from rl_core.baselines.sm2 import SM2Scheduler
from rl_core.env.spaced_repetition_env import SpacedRepetitionEnv, MultiLearnerEnv, Action, ACTION_TO_INTERVAL
from rl_core.agents.tabular_q import TabularQLearningScheduler
from rl_core.utils.config import load_config
from rl_core.utils.reproducibility import ExperimentTracker


# Ensure results directories exist
os.makedirs(os.path.join(project_root, 'results', 'paper_figures'), exist_ok=True)
os.makedirs(os.path.join(project_root, 'results', 'paper_figures'), exist_ok=True)


def create_learner_cohort(n_learners: int = 5, seed: int = 42) -> List[SimulatedLearner]:
    """
    Create a fixed cohort of learners for reproducible comparison.
    
    Args:
        n_learners: Number of learners
        seed: Random seed
        
    Returns:
        List of learners with diverse initial half-lives
    """
    np.random.seed(seed)
    
    # Create diverse learners
    h0_values = [2.0, 4.0, 6.0, 10.0, 15.0][:n_learners]
    
    learners = []
    for i, h0 in enumerate(h0_values):
        learners.append(SimulatedLearner(learner_id=i, h0=h0))
    
    return learners


def run_fixed_scheduler(
    learners: List[SimulatedLearner],
    total_time: float = 30.0,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """Run fixed scheduler on all learners."""
    scheduler = FixedHalfLifeScheduler(assumed_h=10.0, target_retention=0.7)
    results = []
    
    for learner in learners:
        result = scheduler.run_simulation(learner, total_time, seed=seed)
        results.append({
            'method': 'Fixed',
            'learner_id': result.learner_id,
            'initial_h': result.initial_h,
            'final_h': result.final_h,
            'num_reviews': result.num_reviews,
            'correct_recalls': result.correct_recalls,
            'retention_rate': result.correct_recalls / max(1, result.num_reviews),
            'final_retention': result.final_retention,
            'h_trajectory': result.h_trajectory
        })
    
    return results


def run_sm2_scheduler(
    learners: List[SimulatedLearner],
    total_time: float = 30.0,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """Run SM-2 scheduler on all learners."""
    results = []
    
    for learner in learners:
        scheduler = SM2Scheduler()  # Fresh instance for each learner
        result = scheduler.run_simulation(learner, total_time, seed=seed)
        results.append({
            'method': 'SM2',
            'learner_id': result.learner_id,
            'initial_h': result.initial_h,
            'final_h': result.final_h,
            'num_reviews': result.num_reviews,
            'correct_recalls': result.correct_recalls,
            'retention_rate': result.correct_recalls / max(1, result.num_reviews),
            'final_retention': result.final_retention,
            'h_trajectory': result.h_trajectory
        })
    
    return results


def train_rl_scheduler(
    config: dict,
) -> TabularQLearningScheduler:
    """Train RL scheduler on diverse population."""
    seed = config.get("global", {}).get("seed", 42)
    n_episodes = config.get("agent", {}).get("n_episodes", 2000)
    review_cost = config.get("environment", {}).get("review_cost", 0.05)
    
    np.random.seed(seed)
    
    # Train on a population of learners
    h0_mean = config.get("environment", {}).get("h0_mean", 6.0)
    h0_std = config.get("environment", {}).get("h0_std", 3.0)
    population = LearnerPopulation(n_learners=20, h0_mean=h0_mean, h0_std=h0_std, seed=seed)
    multi_env = MultiLearnerEnv(population, max_time=config.get("global", {}).get("total_time", 30.0), review_cost=review_cost)
    
    agent_cfg = config.get("agent", {})
    agent = TabularQLearningScheduler(
        n_states=multi_env.n_states,
        n_actions=multi_env.n_actions,
        alpha=agent_cfg.get("alpha", 0.15),
        gamma=agent_cfg.get("gamma", 0.95),
        epsilon=agent_cfg.get("epsilon_initial", 1.0),
        epsilon_decay=agent_cfg.get("epsilon_decay", 0.998),
        epsilon_min=agent_cfg.get("epsilon_min", 0.01)
    )
    
    print("  Training RL agent...")
    # Use agent.train() to properly capture metrics
    for ep in range(n_episodes):
        state = multi_env.reset()
        total_reward = 0
        steps = 0
        
        while not multi_env.env.done:
            action = agent.get_action(state, explore=True)
            next_state, reward, done, info = multi_env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            steps += 1
        
        # Record metrics for learning curve
        summary = multi_env.get_episode_summary()
        agent.training_metrics.episode_rewards.append(total_reward)
        agent.training_metrics.episode_lengths.append(steps)
        agent.training_metrics.episode_retentions.append(summary['retention_rate'])
        agent.training_metrics.epsilon_values.append(agent.epsilon)
        
        agent.decay_epsilon()
        agent.total_episodes += 1
        
        if (ep + 1) % 500 == 0:
            recent_ret = np.mean(agent.training_metrics.episode_retentions[-100:])
            recent_rew = np.mean(agent.training_metrics.episode_rewards[-100:])
            print(f"    Episode {ep+1}: ε={agent.epsilon:.3f}, "
                  f"avg_ret={recent_ret:.1%}, avg_reward={recent_rew:.2f}")
    
    return agent


def run_rl_scheduler(
    agent: TabularQLearningScheduler,
    learners: List[SimulatedLearner],
    total_time: float = 30.0,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """Run trained RL scheduler on all learners."""
    np.random.seed(seed)
    results = []
    
    for learner in learners:
        result = agent.run_simulation(learner, total_time, seed=seed)
        results.append({
            'method': 'RL',
            'learner_id': result['learner_id'],
            'initial_h': result['initial_h'],
            'final_h': result['final_h'],
            'num_reviews': result['num_reviews'],
            'correct_recalls': result['correct_recalls'],
            'retention_rate': result['correct_recalls'] / max(1, result['num_reviews']),
            'final_retention': result['final_retention'],
            'h_trajectory': result['h_trajectory']
        })
    
    return results


def plot_forgetting_curves(
    save_path: str = 'results/plots/forgetting_curves.png'
):
    """
    Plot the theoretical forgetting curves for learners with different half-lives.
    
    This demonstrates the exponential decay model: P(recall) = exp(-Δt / h)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Subplot 1: Forgetting curves for different h values
    ax1 = axes[0]
    h_values = [2.0, 4.0, 6.0, 10.0, 15.0]
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(h_values)))
    time = np.linspace(0, 30, 100)
    
    for h0, color in zip(h_values, colors):
        p_recall = np.exp(-time / h0)
        ax1.plot(time, p_recall, linewidth=2.5, label=f'h = {h0} days', color=color)
        
        # Mark the half-life point (P = 0.5 approx at t = 0.693*h)
        t_half = h0 * np.log(2)  # Exact half-life point where P = 0.5
        if t_half <= 30:
            ax1.scatter([t_half], [0.5], color=color, s=80, zorder=5, edgecolor='black')
    
    ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='P = 0.5 (50% recall)')
    ax1.set_xlabel('Time Since Last Review (days)', fontsize=12)
    ax1.set_ylabel('Recall Probability P(recall)', fontsize=12)
    ax1.set_title('Ebbinghaus Forgetting Curve\n$P(recall) = e^{-\\Delta t / h}$', fontsize=13)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 30)
    ax1.set_ylim(0, 1.05)
    
    # Subplot 2: How half-life evolves with learning/forgetting
    ax2 = axes[1]
    
    # Simulate half-life evolution
    h0 = 5.0
    learning_rate = 1.1
    forgetting_rate = 0.95
    
    # Scenario 1: All correct recalls
    h_correct = [h0]
    for i in range(10):
        h_correct.append(h_correct[-1] * learning_rate)
    
    # Scenario 2: All incorrect recalls
    h_incorrect = [h0]
    for i in range(10):
        h_incorrect.append(h_incorrect[-1] * forgetting_rate)
    
    # Scenario 3: Mixed (realistic)
    np.random.seed(42)
    h_mixed = [h0]
    outcomes_mixed = [True, True, False, True, True, True, False, True, True, True]
    for outcome in outcomes_mixed:
        if outcome:
            h_mixed.append(h_mixed[-1] * learning_rate)
        else:
            h_mixed.append(h_mixed[-1] * forgetting_rate)
    
    reviews = range(11)
    ax2.plot(reviews, h_correct, 'g-o', linewidth=2, markersize=8, label='All Correct')
    ax2.plot(reviews, h_incorrect, 'r-s', linewidth=2, markersize=8, label='All Incorrect')
    ax2.plot(reviews, h_mixed, 'b-^', linewidth=2, markersize=8, label='Mixed (Realistic)')
    
    ax2.axhline(y=h0, color='gray', linestyle='--', alpha=0.5, label=f'Initial h₀ = {h0}')
    ax2.set_xlabel('Number of Reviews', fontsize=12)
    ax2.set_ylabel('Half-life h (days)', fontsize=12)
    ax2.set_title('Half-life Evolution\nCorrect: h×1.1 | Incorrect: h×0.95', fontsize=13)
    ax2.legend(loc='upper left', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def plot_pareto_frontier(
    fixed_results: List[Dict],
    sm2_results: List[Dict],
    rl_results: List[Dict],
    save_path: str = 'results/plots/pareto_frontier.png'
):
    """
    Plot the Pareto frontier showing retention-efficiency trade-off.
    
    This visualization is crucial for explaining why RL has lower "efficiency"
    but achieves better retention - it operates on a different part of the trade-off curve.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    methods = ['Fixed', 'SM2', 'RL']
    results_by_method = [fixed_results, sm2_results, rl_results]
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    markers = ['s', '^', 'o']
    
    # Plot all individual points
    all_reviews = []
    all_retentions = []
    
    for method, results, color, marker in zip(methods, results_by_method, colors, markers):
        reviews = [r['num_reviews'] for r in results]
        retentions = [r['retention_rate'] for r in results]
        
        for rev, ret in zip(reviews, retentions):
            all_reviews.append(rev)
            all_retentions.append(ret)
            ax.scatter(rev, ret, c=color, s=100, marker=marker, alpha=0.6)
        
        # Plot method average with label
        avg_rev = np.mean(reviews)
        avg_ret = np.mean(retentions)
        ax.scatter(avg_rev, avg_ret, c=color, s=300, marker=marker, 
                  edgecolor='black', linewidth=2, label=f'{method}\n(ret={avg_ret:.0%}, rev={avg_rev:.0f})')
    
    # Draw Pareto frontier approximation
    # The ideal is top-left corner (high retention, low reviews)
    ax.annotate('IDEAL\n(High Retention,\nFew Reviews)', 
                xy=(2, 0.95), fontsize=10, ha='center',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    # Draw trade-off arrow
    ax.annotate('', xy=(25, 0.9), xytext=(5, 0.5),
                arrowprops=dict(arrowstyle='->', color='gray', lw=2))
    ax.text(15, 0.65, 'Trade-off:\nMore reviews →\nHigher retention', 
            fontsize=10, ha='center', color='gray')
    
    ax.set_xlabel('Number of Reviews (Cost)', fontsize=12)
    ax.set_ylabel('Retention Rate (Benefit)', fontsize=12)
    ax.set_title('Retention-Efficiency Trade-off (Pareto Frontier)\n'
                 'RL achieves higher retention by investing more reviews', fontsize=13)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(all_reviews) * 1.1)
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def plot_h_trajectories(
    fixed_results: List[Dict],
    sm2_results: List[Dict],
    rl_results: List[Dict],
    save_path: str = 'results/plots/h_trajectories.png'
):
    """
    Plot h(t) trajectories for all methods and learners.
    
    This is the KEY novelty visualization showing personalization.
    """
    n_learners = len(fixed_results)
    
    fig, axes = plt.subplots(n_learners, 3, figsize=(15, 3*n_learners))
    if n_learners == 1:
        axes = axes.reshape(1, -1)
    
    methods = ['Fixed', 'SM2', 'RL']
    results_by_method = [fixed_results, sm2_results, rl_results]
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    
    for i in range(n_learners):
        h0 = fixed_results[i]['initial_h']
        
        for j, (method, results, color) in enumerate(zip(methods, results_by_method, colors)):
            ax = axes[i, j]
            times, h_values = results[i]['h_trajectory']
            
            ax.plot(times, h_values, color=color, linewidth=2, marker='o', markersize=4)
            ax.axhline(y=h0, color='gray', linestyle='--', alpha=0.5, label=f'Initial h₀={h0}')
            
            ax.set_xlabel('Time (days)')
            ax.set_ylabel('Half-life h (days)')
            ax.set_title(f'{method} | Learner h₀={h0}')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='upper left', fontsize=8)
            ax.set_xlim(0, 30)
            ax.set_ylim(0, max(h_values) * 1.2)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def plot_retention_vs_reviews(
    fixed_results: List[Dict],
    sm2_results: List[Dict],
    rl_results: List[Dict],
    save_path: str = 'results/plots/retention_vs_reviews.png'
):
    """
    Plot retention rate vs. number of reviews for each method.
    
    This shows efficiency: higher up and to the left is better.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    methods = ['Fixed', 'SM2', 'RL']
    results_by_method = [fixed_results, sm2_results, rl_results]
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    markers = ['s', '^', 'o']
    
    for method, results, color, marker in zip(methods, results_by_method, colors, markers):
        reviews = [r['num_reviews'] for r in results]
        retentions = [r['retention_rate'] for r in results]
        h0_values = [r['initial_h'] for r in results]
        
        for rev, ret, h0 in zip(reviews, retentions, h0_values):
            ax.scatter(rev, ret, c=color, s=150, marker=marker, alpha=0.7)
            ax.annotate(f'h₀={h0}', (rev, ret), textcoords="offset points", 
                       xytext=(5, 5), fontsize=8)
        
        # Plot method average
        avg_rev = np.mean(reviews)
        avg_ret = np.mean(retentions)
        ax.scatter(avg_rev, avg_ret, c=color, s=300, marker=marker, 
                  edgecolor='black', linewidth=2, label=f'{method} (avg)')
    
    ax.set_xlabel('Number of Reviews', fontsize=12)
    ax.set_ylabel('Retention Rate', fontsize=12)
    ax.set_title('Efficiency Comparison: Retention vs. Review Cost', fontsize=14)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, None)
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def plot_action_distribution(
    agent: TabularQLearningScheduler,
    save_path: str = 'results/plots/action_distribution.png'
):
    """
    Plot action distribution per memory bucket.
    
    Shows what the RL agent learned: which intervals for which memory states.
    """
    h_labels = ['Weak\n(h<3)', 'Medium\n(3≤h<7)', 'Strong\n(7≤h<15)', 'Very Strong\n(h≥15)']
    action_labels = ['1 day', '3 days', '7 days', '14 days']
    colors = ['#e74c3c', '#f39c12', '#3498db', '#9b59b6']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for outcome_idx, outcome_label in enumerate(['After Forgot', 'After Recalled']):
        ax = axes[outcome_idx]
        
        # Get best action for each h_bucket (using average over time buckets)
        action_counts = np.zeros((4, 4))  # h_bucket x action
        
        for h_bucket in range(4):
            for time_bucket in range(4):
                state_idx = h_bucket * 4 * 2 + time_bucket * 2 + outcome_idx
                action_counts[h_bucket] = agent.Q[state_idx]
        
        # Normalize to show as percentages
        action_probs = np.exp(action_counts) / np.exp(action_counts).sum(axis=1, keepdims=True)
        
        x = np.arange(4)
        width = 0.2
        
        for i in range(4):
            ax.bar(x + i*width, action_probs[:, i], width, label=action_labels[i], 
                   color=colors[i], alpha=0.8)
        
        ax.set_xlabel('Memory Strength (Half-life Bucket)', fontsize=11)
        ax.set_ylabel('Action Preference (softmax of Q-values)', fontsize=11)
        ax.set_title(f'Learned Policy: {outcome_label}', fontsize=12)
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(h_labels)
        ax.legend(title='Review Interval', loc='upper right')
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def plot_comparison_summary(
    fixed_results: List[Dict],
    sm2_results: List[Dict],
    rl_results: List[Dict],
    save_path: str = 'results/plots/comparison_summary.png'
):
    """
    Create a comprehensive comparison bar chart.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    
    methods = ['Fixed', 'SM2', 'RL']
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    results_by_method = [fixed_results, sm2_results, rl_results]
    
    # Metric 1: Average Retention Rate
    ax1 = axes[0]
    retentions = [np.mean([r['retention_rate'] for r in results]) for results in results_by_method]
    bars1 = ax1.bar(methods, retentions, color=colors)
    ax1.set_ylabel('Average Retention Rate')
    ax1.set_title('Retention Performance')
    ax1.set_ylim(0, 1)
    for bar, val in zip(bars1, retentions):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{val:.1%}', ha='center', fontsize=11)
    
    # Metric 2: Average Number of Reviews
    ax2 = axes[1]
    reviews = [np.mean([r['num_reviews'] for r in results]) for results in results_by_method]
    bars2 = ax2.bar(methods, reviews, color=colors)
    ax2.set_ylabel('Average # Reviews')
    ax2.set_title('Review Efficiency')
    for bar, val in zip(bars2, reviews):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, 
                f'{val:.1f}', ha='center', fontsize=11)
    
    # Metric 3: Efficiency (Retention / Reviews)
    ax3 = axes[2]
    efficiencies = [ret / rev for ret, rev in zip(retentions, reviews)]
    bars3 = ax3.bar(methods, efficiencies, color=colors)
    ax3.set_ylabel('Efficiency (Retention/Review)')
    ax3.set_title('Overall Efficiency')
    for bar, val in zip(bars3, efficiencies):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002, 
                f'{val:.3f}', ha='center', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def plot_learning_curve(
    agent: TabularQLearningScheduler,
    save_path: str = 'results/plots/learning_curve.png'
):
    """Plot the RL agent's learning curve."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    metrics = agent.training_metrics
    episodes = range(1, len(metrics.episode_rewards) + 1)
    
    # Smooth with moving average
    window = 50
    
    def smooth(data, w):
        return np.convolve(data, np.ones(w)/w, mode='valid')
    
    # Reward
    ax1 = axes[0]
    ax1.plot(episodes, metrics.episode_rewards, alpha=0.3, color='blue')
    if len(metrics.episode_rewards) >= window:
        ax1.plot(range(window, len(metrics.episode_rewards)+1), 
                smooth(metrics.episode_rewards, window), color='blue', linewidth=2)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward')
    ax1.set_title('Training Reward')
    ax1.grid(True, alpha=0.3)
    
    # Retention
    ax2 = axes[1]
    ax2.plot(episodes, metrics.episode_retentions, alpha=0.3, color='green')
    if len(metrics.episode_retentions) >= window:
        ax2.plot(range(window, len(metrics.episode_retentions)+1), 
                smooth(metrics.episode_retentions, window), color='green', linewidth=2)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Retention Rate')
    ax2.set_title('Training Retention')
    ax2.grid(True, alpha=0.3)
    
    # Epsilon
    ax3 = axes[2]
    ax3.plot(episodes, metrics.epsilon_values, color='orange', linewidth=2)
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Epsilon')
    ax3.set_title('Exploration Rate')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def generate_results_table(
    fixed_results: List[Dict],
    sm2_results: List[Dict],
    rl_results: List[Dict],
    save_path: str = 'results/tables/comparison_table.txt'
):
    """Generate a summary table for the paper."""
    results_by_method = {
        'Fixed': fixed_results,
        'SM2': sm2_results,
        'RL': rl_results
    }
    
    lines = []
    lines.append("=" * 80)
    lines.append("EXPERIMENTAL RESULTS SUMMARY")
    lines.append("=" * 80)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Simulation: 30 days, {len(fixed_results)} learners")
    lines.append("-" * 80)
    lines.append("")
    
    # Per-learner results
    lines.append("Per-Learner Results:")
    lines.append("-" * 80)
    lines.append(f"{'Method':<8} {'h₀':>6} {'Final h':>8} {'Reviews':>8} {'Correct':>8} {'Ret Rate':>10}")
    lines.append("-" * 80)
    
    for method, results in results_by_method.items():
        for r in results:
            lines.append(f"{method:<8} {r['initial_h']:>6.1f} {r['final_h']:>8.2f} "
                        f"{r['num_reviews']:>8} {r['correct_recalls']:>8} "
                        f"{r['retention_rate']:>10.1%}")
        lines.append("")
    
    # Summary statistics
    lines.append("-" * 80)
    lines.append("Aggregate Statistics:")
    lines.append("-" * 80)
    lines.append(f"{'Method':<10} {'Avg Ret':>10} {'Avg Reviews':>12} {'Efficiency':>12}")
    lines.append("-" * 80)
    
    for method, results in results_by_method.items():
        avg_ret = np.mean([r['retention_rate'] for r in results])
        avg_rev = np.mean([r['num_reviews'] for r in results])
        efficiency = avg_ret / avg_rev
        lines.append(f"{method:<10} {avg_ret:>10.1%} {avg_rev:>12.1f} {efficiency:>12.4f}")
    
    lines.append("-" * 80)
    lines.append("")
    lines.append("Key Findings:")
    
    # Calculate improvements
    rl_ret = np.mean([r['retention_rate'] for r in rl_results])
    fixed_ret = np.mean([r['retention_rate'] for r in fixed_results])
    sm2_ret = np.mean([r['retention_rate'] for r in sm2_results])
    
    rl_rev = np.mean([r['num_reviews'] for r in rl_results])
    fixed_rev = np.mean([r['num_reviews'] for r in fixed_results])
    sm2_rev = np.mean([r['num_reviews'] for r in sm2_results])
    
    lines.append(f"  • RL vs Fixed: {((rl_ret/fixed_ret)-1)*100:+.1f}% retention, "
                f"{((rl_rev/fixed_rev)-1)*100:+.1f}% reviews")
    lines.append(f"  • RL vs SM2:   {((rl_ret/sm2_ret)-1)*100:+.1f}% retention, "
                f"{((rl_rev/sm2_rev)-1)*100:+.1f}% reviews")
    
    lines.append("")
    lines.append("=" * 80)
    
    # Write to file
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    # Also print
    print('\n'.join(lines))
    print(f"\n  ✅ Saved: {save_path}")


def main():
    """Main experiment runner."""
    # 1. Load Configuration
    config = load_config()
    
    # 2. Initialize Reproducibility Tracker
    tracker = ExperimentTracker(config, exp_name="ieee_baseline")
    
    print("=" * 70)
    print("  SPACED REPETITION SCHEDULING EXPERIMENT")
    print("  RL-Based Personalized Memory Model for IEEE Research")
    print("=" * 70)
    
    TOTAL_TIME = config["global"]["total_time"]
    N_LEARNERS = config["global"]["n_learners"]
    SEED = config["global"]["seed"]
    
    # Step 1: Create learner cohort
    print("\n📋 Step 1: Creating learner cohort...")
    learners = create_learner_cohort(N_LEARNERS, seed=SEED)
    print(f"  Created {len(learners)} learners with h₀ = {[l.h0 for l in learners]}")
    
    # Step 2: Run Fixed Scheduler
    print("\n📊 Step 2: Running Fixed Scheduler...")
    learners_fixed = create_learner_cohort(N_LEARNERS, seed=SEED)
    fixed_results = run_fixed_scheduler(learners_fixed, TOTAL_TIME, seed=SEED)
    print(f"  Average retention: {np.mean([r['retention_rate'] for r in fixed_results]):.1%}")
    
    # Step 3: Run SM-2 Scheduler
    print("\n📊 Step 3: Running SM-2 Scheduler...")
    learners_sm2 = create_learner_cohort(N_LEARNERS, seed=SEED)
    sm2_results = run_sm2_scheduler(learners_sm2, TOTAL_TIME, seed=SEED)
    print(f"  Average retention: {np.mean([r['retention_rate'] for r in sm2_results]):.1%}")
    
    # Step 4: Train and Run RL Scheduler
    print("\n🤖 Step 4: Training RL Scheduler...")
    rl_agent = train_rl_scheduler(config=config)
    
    print("\n📊 Step 5: Running RL Scheduler...")
    learners_rl = create_learner_cohort(N_LEARNERS, seed=SEED)
    rl_results = run_rl_scheduler(rl_agent, learners_rl, TOTAL_TIME, seed=SEED)
    print(f"  Average retention: {np.mean([r['retention_rate'] for r in rl_results]):.1%}")
    
    # Step 6: Generate Plots
    print("\n📈 Step 6: Generating plots...")
    plot_forgetting_curves(save_path=tracker.get_plot_path('forgetting_curves.png'))
    plot_h_trajectories(fixed_results, sm2_results, rl_results, save_path=tracker.get_plot_path('h_trajectories.png'))
    plot_retention_vs_reviews(fixed_results, sm2_results, rl_results, save_path=tracker.get_plot_path('retention_vs_reviews.png'))
    plot_pareto_frontier(fixed_results, sm2_results, rl_results, save_path=tracker.get_plot_path('pareto_frontier.png'))
    plot_action_distribution(rl_agent, save_path=tracker.get_plot_path('action_distribution.png'))
    plot_comparison_summary(fixed_results, sm2_results, rl_results, save_path=tracker.get_plot_path('comparison_summary.png'))
    plot_learning_curve(rl_agent, save_path=tracker.get_plot_path('learning_curve.png'))
    
    # Step 7: Generate Results Table
    print("\n📋 Step 7: Generating results table...")
    generate_results_table(fixed_results, sm2_results, rl_results, save_path=tracker.get_table_path('comparison_table.txt'))
    
    # Step 8: Save Q-table
    print("\n💾 Step 8: Saving trained model...")
    rl_agent.save(tracker.get_model_path('q_table.json'))
    
    # Print learned policy
    rl_agent.print_policy()
    
    print("\n" + "=" * 70)
    print("  ✅ EXPERIMENT COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Generated files saved to: {tracker.results_dir}")
    
    return {
        'fixed': fixed_results,
        'sm2': sm2_results,
        'rl': rl_results,
        'agent': rl_agent
    }


if __name__ == "__main__":
    results = main()
