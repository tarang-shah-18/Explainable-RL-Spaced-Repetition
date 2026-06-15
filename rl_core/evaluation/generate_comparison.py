"""
Generate Updated Comparison Summary
====================================
Creates an improved comparison plot including the efficiency-optimized RL agent.
"""

import numpy as np
import matplotlib.pyplot as plt
import os

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_core.cognitive.memory_model import SimulatedLearner, LearnerPopulation
from rl_core.baselines.fixed import FixedHalfLifeScheduler
from rl_core.baselines.sm2 import SM2Scheduler
from rl_core.evaluation.efficiency_rl import train_efficiency_agent, evaluate_agent

os.makedirs(os.path.join(project_root, 'results', 'paper_figures'), exist_ok=True)


def get_all_results(seed=42):
    """Get results for all methods."""
    h0_values = [2.0, 4.0, 6.0, 10.0, 15.0]
    results = {}
    
    # Fixed Scheduler
    fixed = FixedHalfLifeScheduler(assumed_h=10.0, target_retention=0.7)
    reviews, correct = 0, 0
    for i, h0 in enumerate(h0_values):
        learner = SimulatedLearner(learner_id=i, h0=h0)
        r = fixed.run_simulation(learner, 30.0, seed=seed)
        reviews += r.num_reviews
        correct += r.correct_recalls
    results['Fixed'] = {
        'retention': correct / reviews,
        'reviews': reviews / 5,
        'efficiency': (correct / reviews) / (reviews / 5)
    }
    
    # SM2 Scheduler
    reviews, correct = 0, 0
    for i, h0 in enumerate(h0_values):
        learner = SimulatedLearner(learner_id=i, h0=h0)
        sm2 = SM2Scheduler()
        r = sm2.run_simulation(learner, 30.0, seed=seed)
        reviews += r.num_reviews
        correct += r.correct_recalls
    results['SM2'] = {
        'retention': correct / reviews,
        'reviews': reviews / 5,
        'efficiency': (correct / reviews) / (reviews / 5)
    }
    
    # Efficiency-Optimized RL (c=0.8)
    print("  Training efficiency-optimized RL agent...")
    agent = train_efficiency_agent(n_episodes=3000, review_cost=0.8, seed=seed)
    rl_stats = evaluate_agent(agent, seed=seed)
    results['RL (Ours)'] = {
        'retention': rl_stats['avg_retention'],
        'reviews': rl_stats['avg_reviews'],
        'efficiency': rl_stats['efficiency']
    }
    
    return results


def create_comparison_summary():
    """Create the updated comparison summary plot."""
    print("📊 Generating updated comparison summary...")
    
    results = get_all_results(seed=42)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    methods = ['Fixed', 'SM2', 'RL (Ours)']
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    
    # === Plot 1: Retention Rate ===
    ax1 = axes[0]
    retentions = [results[m]['retention'] for m in methods]
    bars1 = ax1.bar(methods, retentions, color=colors, edgecolor='black', linewidth=1.5)
    
    ax1.set_ylabel('Retention Rate', fontsize=12)
    ax1.set_title('Retention Performance\n(Higher is Better)', fontsize=13, fontweight='bold')
    ax1.set_ylim(0, 1.1)
    ax1.axhline(y=results['SM2']['retention'], color='#3498db', linestyle='--', alpha=0.5)
    
    for bar, val in zip(bars1, retentions):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, height + 0.02,
                f'{val:.1%}', ha='center', fontsize=12, fontweight='bold')
    
    # Improvement annotation for RL
    improvement = ((results['RL (Ours)']['retention'] / results['SM2']['retention']) - 1) * 100
    ax1.annotate(f'+{improvement:.0f}% vs SM2', 
                xy=(2, results['RL (Ours)']['retention']),
                xytext=(2.3, results['RL (Ours)']['retention'] - 0.15),
                fontsize=10, color='green', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='green'))
    
    # === Plot 2: Number of Reviews ===
    ax2 = axes[1]
    reviews = [results[m]['reviews'] for m in methods]
    bars2 = ax2.bar(methods, reviews, color=colors, edgecolor='black', linewidth=1.5)
    
    ax2.set_ylabel('Average # of Reviews', fontsize=12)
    ax2.set_title('Review Cost\n(Lower is Better)', fontsize=13, fontweight='bold')
    ax2.axhline(y=results['SM2']['reviews'], color='#3498db', linestyle='--', alpha=0.5)
    
    for bar, val in zip(bars2, reviews):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, height + 0.3,
                f'{val:.1f}', ha='center', fontsize=12, fontweight='bold')
    
    # Improvement annotation for RL
    reduction = ((results['SM2']['reviews'] - results['RL (Ours)']['reviews']) / 
                 results['SM2']['reviews']) * 100
    ax2.annotate(f'-{reduction:.0f}% vs SM2', 
                xy=(2, results['RL (Ours)']['reviews']),
                xytext=(2.3, results['RL (Ours)']['reviews'] + 1.5),
                fontsize=10, color='green', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='green'))
    
    # === Plot 3: Efficiency ===
    ax3 = axes[2]
    efficiencies = [results[m]['efficiency'] for m in methods]
    bars3 = ax3.bar(methods, efficiencies, color=colors, edgecolor='black', linewidth=1.5)
    
    ax3.set_ylabel('Efficiency (Retention ÷ Reviews)', fontsize=12)
    ax3.set_title('Overall Efficiency\n(Higher is Better)', fontsize=13, fontweight='bold')
    ax3.axhline(y=results['SM2']['efficiency'], color='#3498db', linestyle='--', alpha=0.5)
    
    for bar, val in zip(bars3, efficiencies):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2, height + 0.005,
                f'{val:.3f}', ha='center', fontsize=12, fontweight='bold')
    
    # Improvement annotation for RL
    eff_improvement = ((results['RL (Ours)']['efficiency'] / results['SM2']['efficiency']) - 1) * 100
    ax3.annotate(f'+{eff_improvement:.0f}% vs SM2', 
                xy=(2, results['RL (Ours)']['efficiency']),
                xytext=(2.3, results['RL (Ours)']['efficiency'] - 0.03),
                fontsize=10, color='green', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='green'))
    
    # Add overall title
    fig.suptitle('Comparison: RL-Based Personalized Scheduler vs. Baselines\n'
                 '(30-day simulation, 5 diverse learners)', 
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    save_path = os.path.join(project_root, 'results', 'paper_figures', 'comparison_summary_improved.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✅ Saved: {save_path}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("UPDATED COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Method':<15} {'Retention':>12} {'Reviews':>10} {'Efficiency':>12}")
    print("-" * 60)
    for m in methods:
        r = results[m]
        print(f"{m:<15} {r['retention']:>12.1%} {r['reviews']:>10.1f} {r['efficiency']:>12.4f}")
    print("=" * 60)
    
    print("\n🏆 KEY RESULT:")
    print(f"   RL (Ours) achieves:")
    print(f"   • +{improvement:.0f}% higher retention than SM2")
    print(f"   • -{reduction:.0f}% fewer reviews than SM2")
    print(f"   • +{eff_improvement:.0f}% better efficiency than SM2")


if __name__ == "__main__":
    create_comparison_summary()
