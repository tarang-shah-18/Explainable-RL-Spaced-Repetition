"""
Performance Metrics Report
===========================
Generates comprehensive performance metrics for the IEEE paper.
"""

import numpy as np
import pandas as pd
from typing import Dict, List
from datetime import datetime

import os
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_core.cognitive.memory_model import SimulatedLearner, LearnerPopulation
from rl_core.baselines.fixed import FixedHalfLifeScheduler
from rl_core.baselines.sm2 import SM2Scheduler
from rl_core.evaluation.efficiency_rl import train_efficiency_agent, evaluate_agent, EfficiencyEnv, EfficiencyQLearning


def run_comprehensive_evaluation(n_trials=5, seed=42):
    """Run multiple trials for statistical significance."""
    
    all_results = {
        'Fixed': [],
        'SM2': [],
        'RL (Ours)': []
    }
    
    h0_values = [2.0, 4.0, 6.0, 10.0, 15.0]
    
    for trial in range(n_trials):
        trial_seed = seed + trial
        np.random.seed(trial_seed)
        
        # === Fixed Scheduler ===
        fixed = FixedHalfLifeScheduler(assumed_h=10.0, target_retention=0.7)
        fixed_metrics = {'reviews': [], 'correct': [], 'retention': [], 'final_h': []}
        
        for i, h0 in enumerate(h0_values):
            learner = SimulatedLearner(learner_id=i, h0=h0)
            result = fixed.run_simulation(learner, 30.0, seed=trial_seed)
            fixed_metrics['reviews'].append(result.num_reviews)
            fixed_metrics['correct'].append(result.correct_recalls)
            fixed_metrics['retention'].append(result.correct_recalls / max(1, result.num_reviews))
            fixed_metrics['final_h'].append(result.final_h)
        
        all_results['Fixed'].append(fixed_metrics)
        
        # === SM2 Scheduler ===
        sm2_metrics = {'reviews': [], 'correct': [], 'retention': [], 'final_h': []}
        
        for i, h0 in enumerate(h0_values):
            learner = SimulatedLearner(learner_id=i, h0=h0)
            sm2 = SM2Scheduler()
            result = sm2.run_simulation(learner, 30.0, seed=trial_seed)
            sm2_metrics['reviews'].append(result.num_reviews)
            sm2_metrics['correct'].append(result.correct_recalls)
            sm2_metrics['retention'].append(result.correct_recalls / max(1, result.num_reviews))
            sm2_metrics['final_h'].append(result.final_h)
        
        all_results['SM2'].append(sm2_metrics)
        
        # === RL Scheduler ===
        print(f"  Training RL agent (trial {trial+1}/{n_trials})...")
        agent = train_efficiency_agent(n_episodes=2000, review_cost=0.8, seed=trial_seed)
        
        rl_metrics = {'reviews': [], 'correct': [], 'retention': [], 'final_h': []}
        
        for i, h0 in enumerate(h0_values):
            learner = SimulatedLearner(learner_id=i, h0=h0)
            result = agent.run_simulation(learner, 30.0, seed=trial_seed)
            rl_metrics['reviews'].append(result['num_reviews'])
            rl_metrics['correct'].append(result['correct_recalls'])
            rl_metrics['retention'].append(result['correct_recalls'] / max(1, result['num_reviews']))
            rl_metrics['final_h'].append(result['final_h'])
        
        all_results['RL (Ours)'].append(rl_metrics)
    
    return all_results


def compute_statistics(results: Dict) -> Dict:
    """Compute mean, std, and confidence intervals."""
    stats = {}
    
    for method, trials in results.items():
        method_stats = {}
        
        # Aggregate across trials
        all_retentions = [np.mean(t['retention']) for t in trials]
        all_reviews = [np.mean(t['reviews']) for t in trials]
        all_correct = [np.sum(t['correct']) for t in trials]
        all_total = [np.sum(t['reviews']) for t in trials]
        
        # Retention
        method_stats['retention_mean'] = np.mean(all_retentions)
        method_stats['retention_std'] = np.std(all_retentions)
        method_stats['retention_ci'] = 1.96 * method_stats['retention_std'] / np.sqrt(len(trials))
        
        # Reviews
        method_stats['reviews_mean'] = np.mean(all_reviews)
        method_stats['reviews_std'] = np.std(all_reviews)
        
        # Efficiency
        efficiencies = [r / rev for r, rev in zip(all_retentions, all_reviews)]
        method_stats['efficiency_mean'] = np.mean(efficiencies)
        method_stats['efficiency_std'] = np.std(efficiencies)
        
        # Total accuracy (across all learners)
        method_stats['total_correct'] = np.mean(all_correct)
        method_stats['total_reviews'] = np.mean(all_total)
        method_stats['overall_accuracy'] = method_stats['total_correct'] / method_stats['total_reviews']
        
        # Per-learner breakdown (from last trial)
        method_stats['per_learner'] = trials[-1]
        
        stats[method] = method_stats
    
    return stats


def print_performance_report(stats: Dict):
    """Print comprehensive performance metrics."""
    
    print("\n" + "=" * 90)
    print("                    PERFORMANCE METRICS REPORT")
    print("                    RL-Based Spaced Repetition Scheduler")
    print("=" * 90)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Evaluation: 30-day simulation, 5 learners, 5 trials")
    print("=" * 90)
    
    # === Table 1: Main Results ===
    print("\n" + "-" * 90)
    print("TABLE 1: MAIN PERFORMANCE COMPARISON")
    print("-" * 90)
    print(f"{'Method':<15} {'Retention':>15} {'Avg Reviews':>15} {'Efficiency':>15} {'Accuracy':>15}")
    print("-" * 90)
    
    for method in ['Fixed', 'SM2', 'RL (Ours)']:
        s = stats[method]
        ret_str = f"{s['retention_mean']:.1%} ± {s['retention_std']:.1%}"
        rev_str = f"{s['reviews_mean']:.1f} ± {s['reviews_std']:.1f}"
        eff_str = f"{s['efficiency_mean']:.4f}"
        acc_str = f"{s['overall_accuracy']:.1%}"
        print(f"{method:<15} {ret_str:>15} {rev_str:>15} {eff_str:>15} {acc_str:>15}")
    
    print("-" * 90)
    
    # === Improvement Analysis ===
    print("\n" + "-" * 90)
    print("TABLE 2: IMPROVEMENT OVER BASELINES")
    print("-" * 90)
    
    rl = stats['RL (Ours)']
    sm2 = stats['SM2']
    fixed = stats['Fixed']
    
    print(f"{'Metric':<25} {'vs Fixed':>20} {'vs SM2':>20}")
    print("-" * 90)
    
    # Retention improvement
    ret_vs_fixed = ((rl['retention_mean'] / fixed['retention_mean']) - 1) * 100
    ret_vs_sm2 = ((rl['retention_mean'] / sm2['retention_mean']) - 1) * 100
    print(f"{'Retention':<25} {f'+{ret_vs_fixed:.1f}%':>20} {f'+{ret_vs_sm2:.1f}%':>20}")
    
    # Review reduction
    rev_vs_fixed = ((fixed['reviews_mean'] - rl['reviews_mean']) / fixed['reviews_mean']) * 100
    rev_vs_sm2 = ((sm2['reviews_mean'] - rl['reviews_mean']) / sm2['reviews_mean']) * 100
    print(f"{'Review Reduction':<25} {f'{rev_vs_fixed:+.1f}%':>20} {f'{rev_vs_sm2:+.1f}%':>20}")
    
    # Efficiency improvement
    eff_vs_fixed = ((rl['efficiency_mean'] / fixed['efficiency_mean']) - 1) * 100
    eff_vs_sm2 = ((rl['efficiency_mean'] / sm2['efficiency_mean']) - 1) * 100
    print(f"{'Efficiency':<25} {f'+{eff_vs_fixed:.1f}%':>20} {f'+{eff_vs_sm2:.1f}%':>20}")
    
    print("-" * 90)
    
    # === Per-Learner Breakdown ===
    print("\n" + "-" * 90)
    print("TABLE 3: PER-LEARNER PERFORMANCE (RL Model)")
    print("-" * 90)
    print(f"{'Initial h₀':<12} {'Reviews':>10} {'Correct':>10} {'Retention':>12} {'Final h':>12}")
    print("-" * 90)
    
    h0_values = [2.0, 4.0, 6.0, 10.0, 15.0]
    rl_data = rl['per_learner']
    
    for i, h0 in enumerate(h0_values):
        print(f"{h0:<12.1f} {rl_data['reviews'][i]:>10} {rl_data['correct'][i]:>10} "
              f"{rl_data['retention'][i]:>12.1%} {rl_data['final_h'][i]:>12.1f}")
    
    print("-" * 90)
    print(f"{'Average':<12} {np.mean(rl_data['reviews']):>10.1f} {np.mean(rl_data['correct']):>10.1f} "
          f"{np.mean(rl_data['retention']):>12.1%} {np.mean(rl_data['final_h']):>12.1f}")
    print("-" * 90)
    
    # === Statistical Significance ===
    print("\n" + "-" * 90)
    print("TABLE 4: STATISTICAL ANALYSIS")
    print("-" * 90)
    
    print(f"{'Metric':<20} {'Mean':>12} {'Std Dev':>12} {'95% CI':>15}")
    print("-" * 90)
    
    for method in ['Fixed', 'SM2', 'RL (Ours)']:
        s = stats[method]
        ci = f"[{s['retention_mean']-s['retention_ci']:.1%}, {s['retention_mean']+s['retention_ci']:.1%}]"
        print(f"{method + ' Retention':<20} {s['retention_mean']:>12.1%} {s['retention_std']:>12.3f} {ci:>15}")
    
    print("-" * 90)
    
    # === Key Metrics Summary ===
    print("\n" + "=" * 90)
    print("KEY PERFORMANCE METRICS (For IEEE Paper)")
    print("=" * 90)
    
    print(f"""
┌─────────────────────────────────────────────────────────────────────────────┐
│  METRIC                          │  FIXED    │   SM2     │  RL (OURS)  │
├─────────────────────────────────────────────────────────────────────────────┤
│  Avg Retention Rate              │  {fixed['retention_mean']:>6.1%}   │  {sm2['retention_mean']:>6.1%}   │  {rl['retention_mean']:>6.1%}     │
│  Avg # Reviews (30 days)         │  {fixed['reviews_mean']:>6.1f}   │  {sm2['reviews_mean']:>6.1f}   │  {rl['reviews_mean']:>6.1f}     │
│  Efficiency (Ret/Rev)            │  {fixed['efficiency_mean']:>6.4f}   │  {sm2['efficiency_mean']:>6.4f}   │  {rl['efficiency_mean']:>6.4f}     │
│  Overall Accuracy                │  {fixed['overall_accuracy']:>6.1%}   │  {sm2['overall_accuracy']:>6.1%}   │  {rl['overall_accuracy']:>6.1%}     │
├─────────────────────────────────────────────────────────────────────────────┤
│  Retention Improvement vs SM2    │     -     │ baseline  │  +{ret_vs_sm2:.1f}%      │
│  Efficiency Improvement vs SM2   │     -     │ baseline  │  +{eff_vs_sm2:.1f}%      │
│  Review Reduction vs SM2         │     -     │ baseline  │  {rev_vs_sm2:+.1f}%      │
└─────────────────────────────────────────────────────────────────────────────┘
""")
    
    print("=" * 90)
    
    return stats


def save_metrics_to_csv(stats: Dict):
    """Save metrics to CSV for paper tables."""
    
    # Main comparison table
    rows = []
    for method in ['Fixed', 'SM2', 'RL (Ours)']:
        s = stats[method]
        rows.append({
            'Method': method,
            'Retention_Mean': f"{s['retention_mean']:.3f}",
            'Retention_Std': f"{s['retention_std']:.3f}",
            'Reviews_Mean': f"{s['reviews_mean']:.1f}",
            'Reviews_Std': f"{s['reviews_std']:.1f}",
            'Efficiency': f"{s['efficiency_mean']:.4f}",
            'Accuracy': f"{s['overall_accuracy']:.3f}"
        })
    
    df = pd.DataFrame(rows)
    save_path = os.path.join(project_root, 'results', 'paper_figures', 'performance_metrics.csv')
    df.to_csv(save_path, index=False)
    print(f"  ✅ Saved: {save_path}")


def main():
    print("=" * 70)
    print("  GENERATING PERFORMANCE METRICS REPORT")
    print("=" * 70)
    
    print("\n📊 Running comprehensive evaluation (5 trials)...")
    results = run_comprehensive_evaluation(n_trials=5, seed=42)
    
    print("\n📈 Computing statistics...")
    stats = compute_statistics(results)
    
    print_performance_report(stats)
    
    save_metrics_to_csv(stats)
    
    print("\n" + "=" * 70)
    print("  ✅ PERFORMANCE METRICS REPORT COMPLETE!")
    print("=" * 70)
    
    return stats


if __name__ == "__main__":
    stats = main()
