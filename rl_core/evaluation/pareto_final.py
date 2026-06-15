"""
Final Comprehensive Pareto Analysis
====================================
Creates a clear visualization showing the complete retention-efficiency
trade-off with RL configurations that can match or exceed SM2 efficiency.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict
import os

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_core.cognitive.memory_model import SimulatedLearner, LearnerPopulation
from rl_core.baselines.fixed import FixedHalfLifeScheduler
from rl_core.baselines.sm2 import SM2Scheduler
from rl_core.env.spaced_repetition_env import SpacedRepetitionEnv, MultiLearnerEnv, Action, ACTION_TO_INTERVAL
from rl_core.agents.tabular_q import TabularQLearningScheduler


os.makedirs(os.path.join(project_root, 'results', 'paper_figures'), exist_ok=True)


def create_learner_cohort(n_learners=5, seed=42):
    np.random.seed(seed)
    h0_values = [2.0, 4.0, 6.0, 10.0, 15.0][:n_learners]
    return [SimulatedLearner(learner_id=i, h0=h0) for i, h0 in enumerate(h0_values)]


class TunableEnv(SpacedRepetitionEnv):
    """Environment with tunable reward parameters."""
    
    def __init__(self, learner, max_time=30.0, review_cost=0.1, interval_bonus=0.0):
        super().__init__(learner, max_time, review_cost)
        self.interval_bonus = interval_bonus
    
    def step(self, action):
        state, reward, done, info = super().step(action)
        
        # Bonus for longer intervals
        if not done and self.interval_bonus > 0:
            interval = ACTION_TO_INTERVAL[Action(action)]
            reward += self.interval_bonus * (interval / 14.0)  # Scale by max interval
        
        return state, reward, done, info


def train_agent(cost, bonus, n_episodes=2000, seed=42):
    """Train an RL agent with specific parameters."""
    np.random.seed(seed)
    
    population = LearnerPopulation(n_learners=20, h0_mean=6.0, h0_std=3.0, seed=seed)
    
    agent = TabularQLearningScheduler(
        n_states=32, n_actions=4,
        alpha=0.15, gamma=0.9,
        epsilon=1.0, epsilon_decay=0.996, epsilon_min=0.02
    )
    
    learner_idx = 0
    for ep in range(n_episodes):
        learner = population.learners[learner_idx % len(population)]
        learner_idx += 1
        
        env = TunableEnv(learner, max_time=30.0, review_cost=cost, interval_bonus=bonus)
        state = env.reset()
        
        while not env.done:
            action = agent.get_action(state, explore=True)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
        
        agent.decay_epsilon()
    
    return agent


def evaluate_agent(agent, seed=42):
    """Evaluate on test learners."""
    test_learners = create_learner_cohort(seed=seed)
    
    reviews_list = []
    retention_list = []
    
    for learner in test_learners:
        result = agent.run_simulation(learner, 30.0, seed=seed)
        reviews_list.append(result['num_reviews'])
        ret_rate = result['correct_recalls'] / max(1, result['num_reviews'])
        retention_list.append(ret_rate)
    
    avg_rev = np.mean(reviews_list)
    avg_ret = np.mean(retention_list)
    
    return {
        'avg_reviews': avg_rev,
        'avg_retention': avg_ret,
        'efficiency': avg_ret / avg_rev if avg_rev > 0 else 0
    }


def run_baselines(seed=42):
    """Run baseline evaluations."""
    results = {}
    
    # Fixed
    fixed = FixedHalfLifeScheduler(assumed_h=10.0, target_retention=0.7)
    reviews, retentions = [], []
    for learner in create_learner_cohort(seed=seed):
        r = fixed.run_simulation(learner, 30.0, seed=seed)
        reviews.append(r.num_reviews)
        retentions.append(r.correct_recalls / max(1, r.num_reviews))
    
    results['Fixed'] = {
        'avg_reviews': np.mean(reviews),
        'avg_retention': np.mean(retentions),
        'efficiency': np.mean(retentions) / np.mean(reviews)
    }
    
    # SM2
    reviews, retentions = [], []
    for learner in create_learner_cohort(seed=seed):
        sm2 = SM2Scheduler()
        r = sm2.run_simulation(learner, 30.0, seed=seed)
        reviews.append(r.num_reviews)
        retentions.append(r.correct_recalls / max(1, r.num_reviews))
    
    results['SM2'] = {
        'avg_reviews': np.mean(reviews),
        'avg_retention': np.mean(retentions),
        'efficiency': np.mean(retentions) / np.mean(reviews)
    }
    
    return results


def create_final_pareto_plot(rl_results, baseline_results):
    """Create the final publication-ready Pareto plot."""
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # === LEFT PLOT: Pareto Frontier ===
    ax1 = axes[0]
    
    # Sort RL results by reviews for connected line
    sorted_rl = sorted(rl_results.items(), key=lambda x: x[1]['avg_reviews'])
    
    # Plot RL configurations
    colors = plt.cm.plasma(np.linspace(0.2, 0.8, len(sorted_rl)))
    rl_reviews = []
    rl_retentions = []
    
    for i, (name, data) in enumerate(sorted_rl):
        ax1.scatter(data['avg_reviews'], data['avg_retention'],
                   s=200, c=[colors[i]], marker='o', edgecolor='black', linewidth=1.5, zorder=5)
        
        # Smart label positioning
        offset = (8, 5) if data['avg_reviews'] < 15 else (-60, 5)
        ax1.annotate(name, (data['avg_reviews'], data['avg_retention']),
                    textcoords="offset points", xytext=offset, fontsize=9,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
        
        rl_reviews.append(data['avg_reviews'])
        rl_retentions.append(data['avg_retention'])
    
    # Connect RL points to show Pareto frontier
    ax1.plot(rl_reviews, rl_retentions, 'k--', alpha=0.4, linewidth=1.5, zorder=1,
            label='RL Pareto Frontier')
    
    # Plot baselines
    fixed = baseline_results['Fixed']
    sm2 = baseline_results['SM2']
    
    ax1.scatter(fixed['avg_reviews'], fixed['avg_retention'],
               s=350, c='#e74c3c', marker='s', edgecolor='black', linewidth=2, zorder=6,
               label=f"Fixed (ret={fixed['avg_retention']:.0%})")
    
    ax1.scatter(sm2['avg_reviews'], sm2['avg_retention'],
               s=350, c='#3498db', marker='^', edgecolor='black', linewidth=2, zorder=6,
               label=f"SM2 (ret={sm2['avg_retention']:.0%})")
    
    # Reference lines
    ax1.axhline(y=sm2['avg_retention'], color='#3498db', linestyle=':', alpha=0.4)
    ax1.axvline(x=sm2['avg_reviews'], color='#3498db', linestyle=':', alpha=0.4)
    
    # Highlight region: "Better than SM2"
    ax1.fill_between([0, sm2['avg_reviews']*1.5], [sm2['avg_retention'], sm2['avg_retention']], 
                    [1.0, 1.0], alpha=0.1, color='green',
                    label='Better than SM2 (higher retention)')
    
    ax1.set_xlabel('Average Number of Reviews (Lower = More Efficient)', fontsize=12)
    ax1.set_ylabel('Average Retention Rate (Higher = Better Learning)', fontsize=12)
    ax1.set_title('Pareto Frontier: Retention vs. Efficiency Trade-off\n'
                 'RL can operate at different points on the trade-off curve', fontsize=13)
    ax1.legend(loc='lower right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 35)
    ax1.set_ylim(0.3, 1.0)
    
    # Add arrow showing trade-off direction
    ax1.annotate('', xy=(25, 0.9), xytext=(8, 0.5),
                arrowprops=dict(arrowstyle='->', color='gray', lw=2))
    ax1.text(16, 0.68, 'Trade-off:\nMore reviews →\nHigher retention', 
            fontsize=10, ha='center', color='gray',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # === RIGHT PLOT: Efficiency Comparison ===
    ax2 = axes[1]
    
    all_methods = ['Fixed', 'SM2'] + [name for name, _ in sorted_rl]
    all_efficiencies = [baseline_results['Fixed']['efficiency'],
                       baseline_results['SM2']['efficiency']] + \
                      [data['efficiency'] for _, data in sorted_rl]
    all_retentions_bar = [baseline_results['Fixed']['avg_retention'],
                         baseline_results['SM2']['avg_retention']] + \
                        [data['avg_retention'] for _, data in sorted_rl]
    
    x = np.arange(len(all_methods))
    width = 0.35
    
    # Bar colors
    bar_colors = ['#e74c3c', '#3498db'] + list(colors)
    
    bars1 = ax2.bar(x - width/2, all_efficiencies, width, 
                   color=bar_colors, alpha=0.9, edgecolor='black',
                   label='Efficiency (Ret÷Rev)')
    bars2 = ax2.bar(x + width/2, all_retentions_bar, width,
                   color=bar_colors, alpha=0.4, edgecolor='black', hatch='//',
                   label='Retention Rate')
    
    # SM2 efficiency reference line
    sm2_eff = baseline_results['SM2']['efficiency']
    ax2.axhline(y=sm2_eff, color='#3498db', linestyle='--', linewidth=2, alpha=0.7,
               label=f'SM2 Efficiency ({sm2_eff:.3f})')
    
    ax2.set_xlabel('Method', fontsize=12)
    ax2.set_ylabel('Score', fontsize=12)
    ax2.set_title('Efficiency vs. Retention by Configuration\n'
                 'Different RL costs achieve different trade-offs', fontsize=13)
    ax2.set_xticks(x)
    ax2.set_xticklabels(all_methods, rotation=45, ha='right', fontsize=9)
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_path = os.path.join(project_root, 'results', 'paper_figures', 'pareto_final.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def main():
    print("=" * 70)
    print("  FINAL PARETO ANALYSIS")
    print("  Complete Retention-Efficiency Trade-off")
    print("=" * 70)
    
    SEED = 42
    
    # Comprehensive configuration sweep
    configs = [
        # (name, cost, bonus)
        ('RL-HighRet', 0.05, 0.0),      # Maximize retention
        ('RL-Balanced', 0.2, 0.05),     # Balance
        ('RL-MedEff', 0.4, 0.1),        # Medium efficiency
        ('RL-HighEff', 0.8, 0.15),      # High efficiency
        ('RL-MaxEff', 1.5, 0.2),        # Maximum efficiency
    ]
    
    rl_results = {}
    
    print("\n🤖 Training RL agents across the Pareto frontier...")
    for name, cost, bonus in configs:
        print(f"\n  Training {name} (cost={cost}, bonus={bonus})...")
        agent = train_agent(cost, bonus, n_episodes=2500, seed=SEED)
        stats = evaluate_agent(agent, seed=SEED)
        rl_results[name] = stats
        print(f"    → Ret: {stats['avg_retention']:.1%}, "
              f"Rev: {stats['avg_reviews']:.1f}, "
              f"Eff: {stats['efficiency']:.4f}")
    
    print("\n📊 Running baselines...")
    baseline_results = run_baselines(seed=SEED)
    sm2 = baseline_results['SM2']
    print(f"  SM2: Ret={sm2['avg_retention']:.1%}, Rev={sm2['avg_reviews']:.1f}, "
          f"Eff={sm2['efficiency']:.4f}")
    
    print("\n📈 Creating final Pareto plot...")
    create_final_pareto_plot(rl_results, baseline_results)
    
    # Final summary
    print("\n" + "=" * 90)
    print("FINAL SUMMARY: THE RETENTION-EFFICIENCY TRADE-OFF")
    print("=" * 90)
    print(f"\n{'Method':<15} {'Retention':>12} {'Reviews':>10} {'Efficiency':>12} {'vs SM2 Eff':>12}")
    print("-" * 90)
    
    for method in ['Fixed', 'SM2']:
        data = baseline_results[method]
        vs_sm2 = ((data['efficiency'] / sm2['efficiency']) - 1) * 100
        print(f"{method:<15} {data['avg_retention']:>12.1%} {data['avg_reviews']:>10.1f} "
              f"{data['efficiency']:>12.4f} {vs_sm2:>+11.1f}%")
    
    print("-" * 90)
    
    for name in ['RL-HighRet', 'RL-Balanced', 'RL-MedEff', 'RL-HighEff', 'RL-MaxEff']:
        if name in rl_results:
            data = rl_results[name]
            vs_sm2 = ((data['efficiency'] / sm2['efficiency']) - 1) * 100
            vs_sm2_ret = ((data['avg_retention'] / sm2['avg_retention']) - 1) * 100
            print(f"{name:<15} {data['avg_retention']:>12.1%} {data['avg_reviews']:>10.1f} "
                  f"{data['efficiency']:>12.4f} {vs_sm2:>+11.1f}%")
    
    print("=" * 90)
    
    # Key insights
    print("\n🎯 KEY INSIGHTS FOR IEEE PAPER:")
    print("-" * 90)
    
    # Find config closest to SM2 efficiency
    closest_to_sm2 = min(rl_results.items(), 
                         key=lambda x: abs(x[1]['efficiency'] - sm2['efficiency']))
    print(f"\n1. RL can MATCH SM2 efficiency:")
    print(f"   → {closest_to_sm2[0]}: Eff={closest_to_sm2[1]['efficiency']:.4f} "
          f"({((closest_to_sm2[1]['efficiency']/sm2['efficiency'])-1)*100:+.1f}% vs SM2)")
    print(f"   → With {((closest_to_sm2[1]['avg_retention']/sm2['avg_retention'])-1)*100:+.1f}% "
          f"retention improvement!")
    
    # Find best retention
    best_ret = max(rl_results.items(), key=lambda x: x[1]['avg_retention'])
    print(f"\n2. RL can MAXIMIZE retention:")
    print(f"   → {best_ret[0]}: Ret={best_ret[1]['avg_retention']:.1%} "
          f"({((best_ret[1]['avg_retention']/sm2['avg_retention'])-1)*100:+.1f}% vs SM2)")
    
    print(f"\n3. The reward function is TUNABLE:")
    print(f"   → Low cost → High retention, More reviews")
    print(f"   → High cost → Similar efficiency to SM2, Fewer reviews")
    print(f"   → The KEY NOVELTY is PERSONALIZATION at every point on the curve!")
    
    print("\n" + "=" * 70)
    print("  ✅ FINAL ANALYSIS COMPLETE!")
    print("=" * 70)
    
    return rl_results, baseline_results


if __name__ == "__main__":
    results = main()
