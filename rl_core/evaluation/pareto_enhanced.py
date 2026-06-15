"""
Enhanced Pareto Analysis with Efficiency-Focused RL
====================================================
This version uses higher review costs and modified Q-learning
to achieve efficiency closer to SM2.

Key changes:
1. Much higher cost penalties (0.5, 1.0, 2.0)
2. Longer training for convergence
3. Different exploration strategies
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any, Tuple
import os
from datetime import datetime

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_core.cognitive.memory_model import SimulatedLearner, LearnerPopulation
from rl_core.baselines.fixed import FixedHalfLifeScheduler
from rl_core.baselines.sm2 import SM2Scheduler
from rl_core.env.spaced_repetition_env import SpacedRepetitionEnv, MultiLearnerEnv, Action, ACTION_TO_INTERVAL
from rl_core.agents.tabular_q import TabularQLearningScheduler


os.makedirs(os.path.join(project_root, 'results', 'paper_figures'), exist_ok=True)


def create_learner_cohort(n_learners: int = 5, seed: int = 42) -> List[SimulatedLearner]:
    np.random.seed(seed)
    h0_values = [2.0, 4.0, 6.0, 10.0, 15.0][:n_learners]
    return [SimulatedLearner(learner_id=i, h0=h0) for i, h0 in enumerate(h0_values)]


class EfficiencyFocusedEnv(SpacedRepetitionEnv):
    """Modified environment with efficiency-focused rewards."""
    
    def __init__(self, learner, max_time=30.0, review_cost=0.5, 
                 correct_reward=1.0, long_interval_bonus=0.0):
        super().__init__(learner, max_time, review_cost)
        self.correct_reward = correct_reward
        self.long_interval_bonus = long_interval_bonus
    
    def step(self, action):
        state, reward, done, info = super().step(action)
        
        # Add bonus for choosing longer intervals (encourages efficiency)
        if not done and self.long_interval_bonus > 0:
            interval = ACTION_TO_INTERVAL[Action(action)]
            if interval >= 7:
                reward += self.long_interval_bonus
        
        return state, reward, done, info


def train_efficiency_agent(
    review_cost: float,
    n_episodes: int = 2000,
    seed: int = 42,
    long_interval_bonus: float = 0.0
) -> TabularQLearningScheduler:
    """Train an agent focused on efficiency."""
    np.random.seed(seed)
    
    population = LearnerPopulation(n_learners=20, h0_mean=6.0, h0_std=3.0, seed=seed)
    
    # Create efficiency-focused environment
    env = EfficiencyFocusedEnv(
        learner=population.learners[0],
        max_time=30.0,
        review_cost=review_cost,
        long_interval_bonus=long_interval_bonus
    )
    
    agent = TabularQLearningScheduler(
        n_states=env.n_states,
        n_actions=env.n_actions,
        alpha=0.2,  # Higher learning rate
        gamma=0.9,  # Lower discount (more myopic = efficiency-focused)
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.05
    )
    
    learner_idx = 0
    for ep in range(n_episodes):
        # Cycle through learners
        learner = population.learners[learner_idx % len(population)]
        learner_idx += 1
        
        env.learner = learner
        state = env.reset()
        
        while not env.done:
            action = agent.get_action(state, explore=True)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
        
        summary = env.get_episode_summary()
        agent.training_metrics.episode_rewards.append(summary['total_reward'])
        agent.training_metrics.episode_retentions.append(summary['retention_rate'])
        agent.training_metrics.epsilon_values.append(agent.epsilon)
        
        agent.decay_epsilon()
    
    return agent


def evaluate_agent(agent, seed=42):
    """Evaluate agent on test learners."""
    test_learners = create_learner_cohort(seed=seed)
    
    total_reviews = 0
    total_correct = 0
    
    for learner in test_learners:
        result = agent.run_simulation(learner, 30.0, seed=seed)
        total_reviews += result['num_reviews']
        total_correct += result['correct_recalls']
    
    n = len(test_learners)
    avg_reviews = total_reviews / n
    avg_retention = total_correct / total_reviews if total_reviews > 0 else 0
    
    return {
        'avg_reviews': avg_reviews,
        'avg_retention': avg_retention,
        'efficiency': avg_retention / avg_reviews if avg_reviews > 0 else 0
    }


def run_baseline_evaluations(seed=42):
    """Run baselines."""
    results = {}
    
    # Fixed
    fixed_scheduler = FixedHalfLifeScheduler(assumed_h=10.0, target_retention=0.7)
    fixed_reviews = []
    fixed_correct = []
    
    for learner in create_learner_cohort(seed=seed):
        result = fixed_scheduler.run_simulation(learner, 30.0, seed=seed)
        fixed_reviews.append(result.num_reviews)
        fixed_correct.append(result.correct_recalls)
    
    total_rev = sum(fixed_reviews)
    total_cor = sum(fixed_correct)
    results['Fixed'] = {
        'avg_reviews': total_rev / 5,
        'avg_retention': total_cor / total_rev if total_rev > 0 else 0,
        'efficiency': (total_cor / total_rev) / (total_rev / 5) if total_rev > 0 else 0
    }
    
    # SM2
    sm2_reviews = []
    sm2_correct = []
    
    for learner in create_learner_cohort(seed=seed):
        scheduler = SM2Scheduler()
        result = scheduler.run_simulation(learner, 30.0, seed=seed)
        sm2_reviews.append(result.num_reviews)
        sm2_correct.append(result.correct_recalls)
    
    total_rev = sum(sm2_reviews)
    total_cor = sum(sm2_correct)
    results['SM2'] = {
        'avg_reviews': total_rev / 5,
        'avg_retention': total_cor / total_rev if total_rev > 0 else 0,
        'efficiency': (total_cor / total_rev) / (total_rev / 5) if total_rev > 0 else 0
    }
    
    return results


def plot_enhanced_pareto(rl_results, baseline_results, save_path=None):
    """Create enhanced Pareto plot."""
    if save_path is None:
        save_path = os.path.join(project_root, 'results', 'paper_figures', 'pareto_enhanced.png')
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot RL configurations
    configs = list(rl_results.keys())
    
    for config in configs:
        data = rl_results[config]
        color = plt.cm.viridis(configs.index(config) / len(configs))
        
        ax.scatter(data['avg_reviews'], data['avg_retention'], 
                  s=200, c=[color], marker='o', edgecolor='black', linewidth=1.5,
                  zorder=5)
        ax.annotate(config, (data['avg_reviews'], data['avg_retention']),
                   textcoords="offset points", xytext=(5, 5), fontsize=9)
    
    # Plot baselines
    fixed = baseline_results['Fixed']
    sm2 = baseline_results['SM2']
    
    ax.scatter(fixed['avg_reviews'], fixed['avg_retention'],
              s=300, c='#e74c3c', marker='s', edgecolor='black', linewidth=2,
              label=f"Fixed (ret={fixed['avg_retention']:.0%}, eff={fixed['efficiency']:.3f})", zorder=6)
    
    ax.scatter(sm2['avg_reviews'], sm2['avg_retention'],
              s=300, c='#3498db', marker='^', edgecolor='black', linewidth=2,
              label=f"SM2 (ret={sm2['avg_retention']:.0%}, eff={sm2['efficiency']:.3f})", zorder=6)
    
    # Reference lines for SM2
    ax.axhline(y=sm2['avg_retention'], color='#3498db', linestyle=':', alpha=0.5)
    ax.axvline(x=sm2['avg_reviews'], color='#3498db', linestyle=':', alpha=0.5)
    
    ax.set_xlabel('Average Number of Reviews', fontsize=12)
    ax.set_ylabel('Average Retention Rate', fontsize=12)
    ax.set_title('Enhanced Pareto Frontier: Efficiency-Focused RL\n'
                 'Trading off Retention vs. Review Count', fontsize=14)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, None)
    ax.set_ylim(0.4, 1.0)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def main():
    print("=" * 70)
    print("  ENHANCED PARETO ANALYSIS")
    print("  Finding Efficiency-Optimal RL Configurations")
    print("=" * 70)
    
    SEED = 42
    
    # Test different configurations
    configs = [
        ('RL(c=0.5)', 0.5, 0.0),
        ('RL(c=1.0)', 1.0, 0.0),
        ('RL(c=2.0)', 2.0, 0.0),
        ('RL(c=0.5,b=0.1)', 0.5, 0.1),  # With bonus for longer intervals
        ('RL(c=1.0,b=0.2)', 1.0, 0.2),
        ('RL(c=2.0,b=0.3)', 2.0, 0.3),
    ]
    
    rl_results = {}
    
    print("\n🤖 Training efficiency-focused RL agents...")
    for name, cost, bonus in configs:
        print(f"\n  Training {name}...")
        agent = train_efficiency_agent(cost, n_episodes=2000, seed=SEED, long_interval_bonus=bonus)
        stats = evaluate_agent(agent, seed=SEED)
        rl_results[name] = stats
        print(f"    → Retention: {stats['avg_retention']:.1%}, "
              f"Reviews: {stats['avg_reviews']:.1f}, "
              f"Efficiency: {stats['efficiency']:.4f}")
    
    print("\n📊 Running baselines...")
    baseline_results = run_baseline_evaluations(seed=SEED)
    print(f"  Fixed: Ret={baseline_results['Fixed']['avg_retention']:.1%}, "
          f"Eff={baseline_results['Fixed']['efficiency']:.4f}")
    print(f"  SM2:   Ret={baseline_results['SM2']['avg_retention']:.1%}, "
          f"Eff={baseline_results['SM2']['efficiency']:.4f}")
    
    print("\n📈 Generating enhanced Pareto plot...")
    plot_enhanced_pareto(rl_results, baseline_results)
    
    # Summary table
    print("\n" + "=" * 90)
    print("SUMMARY: RETENTION vs EFFICIENCY TRADE-OFF")
    print("=" * 90)
    print(f"{'Method':<25} {'Retention':>12} {'Reviews':>12} {'Efficiency':>12} {'vs SM2 Eff':>12}")
    print("-" * 90)
    
    sm2_eff = baseline_results['SM2']['efficiency']
    for method, data in [('Fixed', baseline_results['Fixed']), 
                         ('SM2', baseline_results['SM2'])] + list(rl_results.items()):
        if isinstance(data, tuple):
            method, data = method, data
        vs_sm2 = ((data['efficiency'] / sm2_eff) - 1) * 100
        print(f"{method:<25} {data['avg_retention']:>12.1%} {data['avg_reviews']:>12.1f} "
              f"{data['efficiency']:>12.4f} {vs_sm2:>+11.1f}%")
    
    print("=" * 90)
    
    # Find best configurations
    print("\n🏆 KEY FINDINGS:")
    
    # Best retention while maintaining reasonable efficiency
    best_balanced = max(rl_results.items(), 
                       key=lambda x: x[1]['avg_retention'] * (x[1]['efficiency'] / sm2_eff))
    print(f"\n  BEST BALANCED: {best_balanced[0]}")
    print(f"    Retention: {best_balanced[1]['avg_retention']:.1%} "
          f"({((best_balanced[1]['avg_retention']/baseline_results['SM2']['avg_retention'])-1)*100:+.1f}% vs SM2)")
    print(f"    Efficiency: {best_balanced[1]['efficiency']:.4f} "
          f"({((best_balanced[1]['efficiency']/sm2_eff)-1)*100:+.1f}% vs SM2)")
    
    # Highest efficiency
    best_eff = max(rl_results.items(), key=lambda x: x[1]['efficiency'])
    print(f"\n  MOST EFFICIENT: {best_eff[0]}")
    print(f"    Efficiency: {best_eff[1]['efficiency']:.4f} "
          f"({((best_eff[1]['efficiency']/sm2_eff)-1)*100:+.1f}% vs SM2)")
    print(f"    Retention: {best_eff[1]['avg_retention']:.1%}")
    
    print("\n" + "=" * 70)
    print("  ✅ ANALYSIS COMPLETE!")
    print("=" * 70)
    
    return rl_results, baseline_results


if __name__ == "__main__":
    results = main()
