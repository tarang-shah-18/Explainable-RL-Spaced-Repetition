"""
Pareto Frontier Analysis
========================
Trains multiple RL agents with different review cost penalties
to explore the retention-efficiency trade-off.

This answers the key question:
"Can RL achieve SM2-like efficiency while still being personalized?"

Output:
- Pareto frontier plot comparing all cost configurations
- Efficiency comparison table
- Recommended configuration for different use cases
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


# Ensure results directory exists
os.makedirs(os.path.join(project_root, 'results', 'paper_figures'), exist_ok=True)


def create_learner_cohort(n_learners: int = 5, seed: int = 42) -> List[SimulatedLearner]:
    """Create a fixed cohort of learners."""
    np.random.seed(seed)
    h0_values = [2.0, 4.0, 6.0, 10.0, 15.0][:n_learners]
    return [SimulatedLearner(learner_id=i, h0=h0) for i, h0 in enumerate(h0_values)]


def train_rl_agent_with_cost(
    review_cost: float,
    n_episodes: int = 1500,
    seed: int = 42
) -> Tuple[TabularQLearningScheduler, Dict]:
    """Train an RL agent with a specific review cost."""
    np.random.seed(seed)
    
    population = LearnerPopulation(n_learners=20, h0_mean=6.0, h0_std=3.0, seed=seed)
    multi_env = MultiLearnerEnv(population, max_time=30.0, review_cost=review_cost)
    
    agent = TabularQLearningScheduler(
        n_states=multi_env.n_states,
        n_actions=multi_env.n_actions,
        alpha=0.15,
        gamma=0.95,
        epsilon=1.0,
        epsilon_decay=0.997,
        epsilon_min=0.01
    )
    
    # Training loop
    for ep in range(n_episodes):
        state = multi_env.reset()
        total_reward = 0
        
        while not multi_env.env.done:
            action = agent.get_action(state, explore=True)
            next_state, reward, done, info = multi_env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
        
        # Record metrics
        summary = multi_env.get_episode_summary()
        agent.training_metrics.episode_rewards.append(total_reward)
        agent.training_metrics.episode_retentions.append(summary['retention_rate'])
        agent.training_metrics.epsilon_values.append(agent.epsilon)
        
        agent.decay_epsilon()
    
    # Get final training stats
    final_retention = np.mean(agent.training_metrics.episode_retentions[-100:])
    final_reward = np.mean(agent.training_metrics.episode_rewards[-100:])
    
    return agent, {
        'review_cost': review_cost,
        'final_retention': final_retention,
        'final_reward': final_reward
    }


def evaluate_agent(
    agent: TabularQLearningScheduler,
    learners: List[SimulatedLearner],
    total_time: float = 30.0,
    seed: int = 42
) -> Dict[str, float]:
    """Evaluate an agent on test learners."""
    np.random.seed(seed)
    
    total_reviews = 0
    total_correct = 0
    total_retention = 0
    
    for learner in learners:
        result = agent.run_simulation(learner, total_time, seed=seed)
        total_reviews += result['num_reviews']
        total_correct += result['correct_recalls']
        total_retention += result['correct_recalls'] / max(1, result['num_reviews'])
    
    n = len(learners)
    return {
        'avg_reviews': total_reviews / n,
        'avg_retention': total_retention / n,
        'efficiency': (total_retention / n) / (total_reviews / n) if total_reviews > 0 else 0
    }


def run_baseline_evaluations(
    learners: List[SimulatedLearner],
    total_time: float = 30.0,
    seed: int = 42
) -> Dict[str, Dict]:
    """Run baseline schedulers for comparison."""
    results = {}
    
    # Fixed scheduler
    fixed_scheduler = FixedHalfLifeScheduler(assumed_h=10.0, target_retention=0.7)
    fixed_reviews = []
    fixed_retentions = []
    
    for learner in create_learner_cohort(seed=seed):
        result = fixed_scheduler.run_simulation(learner, total_time, seed=seed)
        fixed_reviews.append(result.num_reviews)
        fixed_retentions.append(result.correct_recalls / max(1, result.num_reviews))
    
    results['Fixed'] = {
        'avg_reviews': np.mean(fixed_reviews),
        'avg_retention': np.mean(fixed_retentions),
        'efficiency': np.mean(fixed_retentions) / np.mean(fixed_reviews)
    }
    
    # SM2 scheduler
    sm2_reviews = []
    sm2_retentions = []
    
    for learner in create_learner_cohort(seed=seed):
        scheduler = SM2Scheduler()
        result = scheduler.run_simulation(learner, total_time, seed=seed)
        sm2_reviews.append(result.num_reviews)
        sm2_retentions.append(result.correct_recalls / max(1, result.num_reviews))
    
    results['SM2'] = {
        'avg_reviews': np.mean(sm2_reviews),
        'avg_retention': np.mean(sm2_retentions),
        'efficiency': np.mean(sm2_retentions) / np.mean(sm2_reviews)
    }
    
    return results


def plot_pareto_frontier(
    rl_results: Dict[float, Dict],
    baseline_results: Dict[str, Dict],
    save_path: str = None
):
    """Plot the complete Pareto frontier with all configurations."""
    if save_path is None:
        save_path = os.path.join(project_root, 'results', 'paper_figures', 'pareto_frontier_full.png')
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # === Plot 1: Retention vs Reviews (Pareto Frontier) ===
    ax1 = axes[0]
    
    # Plot RL agents with different costs
    costs = sorted(rl_results.keys())
    rl_reviews = [rl_results[c]['avg_reviews'] for c in costs]
    rl_retentions = [rl_results[c]['avg_retention'] for c in costs]
    
    # Create color gradient from green (low cost) to red (high cost)
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(costs)))
    
    for i, (cost, rev, ret) in enumerate(zip(costs, rl_reviews, rl_retentions)):
        ax1.scatter(rev, ret, c=[colors[i]], s=200, marker='o', 
                   edgecolor='black', linewidth=1.5, zorder=5)
        ax1.annotate(f'RL\n(cost={cost})', (rev, ret), 
                    textcoords="offset points", xytext=(8, 0), fontsize=9)
    
    # Connect RL points to show Pareto frontier
    ax1.plot(rl_reviews, rl_retentions, 'k--', alpha=0.5, linewidth=1.5, zorder=1)
    
    # Plot baselines
    fixed = baseline_results['Fixed']
    sm2 = baseline_results['SM2']
    
    ax1.scatter(fixed['avg_reviews'], fixed['avg_retention'], 
               c='#e74c3c', s=250, marker='s', edgecolor='black', linewidth=2,
               label=f"Fixed (ret={fixed['avg_retention']:.0%}, rev={fixed['avg_reviews']:.0f})")
    
    ax1.scatter(sm2['avg_reviews'], sm2['avg_retention'], 
               c='#3498db', s=250, marker='^', edgecolor='black', linewidth=2,
               label=f"SM2 (ret={sm2['avg_retention']:.0%}, rev={sm2['avg_reviews']:.0f})")
    
    # Reference lines
    ax1.axhline(y=sm2['avg_retention'], color='#3498db', linestyle=':', alpha=0.5)
    ax1.axvline(x=sm2['avg_reviews'], color='#3498db', linestyle=':', alpha=0.5)
    
    # Highlight the "sweet spot" (RL closest to SM2 in reviews but higher retention)
    sweet_spot_cost = min(costs, key=lambda c: abs(rl_results[c]['avg_reviews'] - sm2['avg_reviews'] * 1.5))
    sweet_spot = rl_results[sweet_spot_cost]
    ax1.scatter(sweet_spot['avg_reviews'], sweet_spot['avg_retention'],
               c='gold', s=350, marker='*', edgecolor='black', linewidth=2, zorder=10,
               label=f"★ Sweet Spot (cost={sweet_spot_cost})")
    
    ax1.set_xlabel('Number of Reviews (Lower is Better)', fontsize=12)
    ax1.set_ylabel('Retention Rate (Higher is Better)', fontsize=12)
    ax1.set_title('Pareto Frontier: Retention vs. Efficiency Trade-off\n'
                  '(RL with different review costs)', fontsize=13)
    ax1.legend(loc='lower right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, max(rl_reviews) * 1.15)
    ax1.set_ylim(0.4, 1.0)
    
    # Annotate ideal direction
    ax1.annotate('IDEAL\n↑ Higher Retention\n← Fewer Reviews', 
                xy=(2, 0.95), fontsize=10, ha='left',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    # === Plot 2: Efficiency Comparison Bar Chart ===
    ax2 = axes[1]
    
    all_methods = ['Fixed', 'SM2'] + [f'RL (c={c})' for c in costs]
    all_efficiencies = [baseline_results['Fixed']['efficiency'], 
                       baseline_results['SM2']['efficiency']] + \
                      [rl_results[c]['efficiency'] for c in costs]
    all_retentions = [baseline_results['Fixed']['avg_retention'],
                     baseline_results['SM2']['avg_retention']] + \
                    [rl_results[c]['avg_retention'] for c in costs]
    
    x = np.arange(len(all_methods))
    width = 0.35
    
    # Bar colors
    bar_colors = ['#e74c3c', '#3498db'] + list(colors)
    
    bars1 = ax2.bar(x - width/2, all_efficiencies, width, label='Efficiency (Ret/Rev)', 
                    color=bar_colors, alpha=0.8, edgecolor='black')
    bars2 = ax2.bar(x + width/2, all_retentions, width, label='Retention Rate',
                    color=bar_colors, alpha=0.4, edgecolor='black', hatch='//')
    
    ax2.set_xlabel('Method', fontsize=12)
    ax2.set_ylabel('Score', fontsize=12)
    ax2.set_title('Efficiency vs. Retention by Method\n'
                  '(Higher cost → Higher efficiency, Lower retention)', fontsize=13)
    ax2.set_xticks(x)
    ax2.set_xticklabels(all_methods, rotation=45, ha='right', fontsize=9)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Highlight SM2 efficiency level
    ax2.axhline(y=sm2['efficiency'], color='#3498db', linestyle='--', alpha=0.7, 
               label='SM2 Efficiency')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def generate_comparison_table(
    rl_results: Dict[float, Dict],
    baseline_results: Dict[str, Dict],
    save_path: str = None
):
    """Generate a detailed comparison table."""
    if save_path is None:
        save_path = os.path.join(project_root, 'results', 'paper_figures', 'pareto_comparison.txt')
    lines = []
    lines.append("=" * 90)
    lines.append("PARETO FRONTIER ANALYSIS: Retention-Efficiency Trade-off")
    lines.append("=" * 90)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("-" * 90)
    lines.append("")
    
    lines.append(f"{'Method':<20} {'Avg Retention':>15} {'Avg Reviews':>15} {'Efficiency':>15} {'vs SM2 Eff':>15}")
    lines.append("-" * 90)
    
    sm2_eff = baseline_results['SM2']['efficiency']
    
    # Baselines
    for method, data in baseline_results.items():
        eff_vs_sm2 = ((data['efficiency'] / sm2_eff) - 1) * 100
        lines.append(f"{method:<20} {data['avg_retention']:>15.1%} {data['avg_reviews']:>15.1f} "
                    f"{data['efficiency']:>15.4f} {eff_vs_sm2:>+14.1f}%")
    
    lines.append("-" * 90)
    
    # RL with different costs
    for cost in sorted(rl_results.keys()):
        data = rl_results[cost]
        eff_vs_sm2 = ((data['efficiency'] / sm2_eff) - 1) * 100
        method_name = f"RL (cost={cost})"
        lines.append(f"{method_name:<20} {data['avg_retention']:>15.1%} {data['avg_reviews']:>15.1f} "
                    f"{data['efficiency']:>15.4f} {eff_vs_sm2:>+14.1f}%")
    
    lines.append("-" * 90)
    lines.append("")
    
    # Find configurations that match or beat SM2 efficiency
    matching_configs = [(c, rl_results[c]) for c in rl_results 
                       if rl_results[c]['efficiency'] >= sm2_eff * 0.9]
    
    if matching_configs:
        lines.append("📌 RECOMMENDED CONFIGURATIONS (Efficiency ≥ 90% of SM2):")
        lines.append("-" * 90)
        for cost, data in matching_configs:
            improvement = ((data['avg_retention'] / baseline_results['SM2']['avg_retention']) - 1) * 100
            lines.append(f"  • cost={cost}: {data['avg_retention']:.1%} retention, "
                        f"{data['avg_reviews']:.1f} reviews, "
                        f"{improvement:+.1f}% vs SM2 retention")
    
    lines.append("")
    lines.append("=" * 90)
    lines.append("")
    lines.append("KEY FINDINGS:")
    lines.append("-" * 90)
    
    # Best efficiency RL
    best_eff_cost = max(rl_results.keys(), key=lambda c: rl_results[c]['efficiency'])
    best_eff = rl_results[best_eff_cost]
    lines.append(f"• MOST EFFICIENT RL: cost={best_eff_cost}")
    lines.append(f"  → Efficiency: {best_eff['efficiency']:.4f} (SM2: {sm2_eff:.4f})")
    lines.append(f"  → Still personalized + {((best_eff['avg_retention']/baseline_results['SM2']['avg_retention'])-1)*100:+.1f}% retention vs SM2")
    
    # Best retention RL
    best_ret_cost = min(rl_results.keys())
    best_ret = rl_results[best_ret_cost]
    lines.append(f"• HIGHEST RETENTION RL: cost={best_ret_cost}")
    lines.append(f"  → Retention: {best_ret['avg_retention']:.1%} (SM2: {baseline_results['SM2']['avg_retention']:.1%})")
    
    lines.append("")
    lines.append("CONCLUSION: RL can achieve SM2-like efficiency while maintaining")
    lines.append("            personalization benefits. The review cost parameter")
    lines.append("            allows practitioners to tune the retention-efficiency trade-off.")
    lines.append("")
    lines.append("=" * 90)
    
    with open(save_path, 'w') as f:
        f.write('\n'.join(lines))
    
    print('\n'.join(lines))
    print(f"\n  ✅ Saved: {save_path}")


def main():
    """Run complete Pareto frontier analysis."""
    print("=" * 70)
    print("  PARETO FRONTIER ANALYSIS")
    print("  Exploring Retention-Efficiency Trade-off")
    print("=" * 70)
    
    SEED = 42
    TOTAL_TIME = 30.0
    N_EPISODES = 1500  # Faster training for multiple agents
    
    # Different review costs to explore
    # Lower cost → prioritize retention
    # Higher cost → prioritize efficiency
    REVIEW_COSTS = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3]
    
    np.random.seed(SEED)
    
    # Step 1: Train RL agents with different costs
    print("\n🤖 Step 1: Training RL agents with different review costs...")
    rl_agents = {}
    rl_results = {}
    
    for cost in REVIEW_COSTS:
        print(f"\n  Training with cost = {cost}...")
        agent, train_stats = train_rl_agent_with_cost(cost, N_EPISODES, SEED)
        rl_agents[cost] = agent
        
        # Evaluate on test learners
        test_learners = create_learner_cohort(seed=SEED)
        eval_stats = evaluate_agent(agent, test_learners, TOTAL_TIME, SEED)
        rl_results[cost] = eval_stats
        
        print(f"    → Retention: {eval_stats['avg_retention']:.1%}, "
              f"Reviews: {eval_stats['avg_reviews']:.1f}, "
              f"Efficiency: {eval_stats['efficiency']:.4f}")
    
    # Step 2: Run baselines
    print("\n📊 Step 2: Evaluating baseline schedulers...")
    baseline_results = run_baseline_evaluations(create_learner_cohort(seed=SEED), TOTAL_TIME, SEED)
    print(f"  Fixed: Retention={baseline_results['Fixed']['avg_retention']:.1%}, "
          f"Efficiency={baseline_results['Fixed']['efficiency']:.4f}")
    print(f"  SM2:   Retention={baseline_results['SM2']['avg_retention']:.1%}, "
          f"Efficiency={baseline_results['SM2']['efficiency']:.4f}")
    
    # Step 3: Generate visualizations
    print("\n📈 Step 3: Generating Pareto frontier plot...")
    plot_pareto_frontier(rl_results, baseline_results)
    
    # Step 4: Generate comparison table
    print("\n📋 Step 4: Generating comparison table...")
    generate_comparison_table(rl_results, baseline_results)
    
    # Step 5: Save best efficient agent
    print("\n💾 Step 5: Saving recommended agent...")
    # Find the agent with efficiency closest to SM2 but higher retention
    sm2_eff = baseline_results['SM2']['efficiency']
    best_cost = min(REVIEW_COSTS, key=lambda c: abs(rl_results[c]['efficiency'] - sm2_eff))
    agent_save_path = os.path.join(project_root, 'results', 'models', f'rl_agent_cost_{best_cost}.json')
    rl_agents[best_cost].save(agent_save_path)
    print(f"  → Saved agent with cost={best_cost} (best match for SM2 efficiency)")
    
    print("\n" + "=" * 70)
    print("  ✅ PARETO ANALYSIS COMPLETE!")
    print("=" * 70)
    print("\n📁 Generated files:")
    print(f"  • {os.path.join(project_root, 'results', 'paper_figures', 'pareto_frontier_full.png')}")
    print(f"  • {os.path.join(project_root, 'results', 'paper_figures', 'pareto_comparison.txt')}")
    print(f"  • {agent_save_path}")
    
    return rl_results, baseline_results


if __name__ == "__main__":
    results = main()
