"""
Synthetic Learner Population Simulator
======================================
Generates large-scale synthetic learner datasets using Gaussian distributions
to model human cognitive diversity.

Archetypes Modeled:
- Fast Learners: High initial memory, rapid learning, slow decay, high consistency.
- Average Learners: Baseline parameters.
- Slow Learners: Low initial memory, slow learning, rapid decay, erratic behavior.

Outputs:
- CSV dataset of simulated learners
- Statistical summaries
- Density plots (KDE)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List

# Ensure output directories exist
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'results', 'population')
os.makedirs(RESULTS_DIR, exist_ok=True)

class PopulationSimulator:
    def __init__(self, n_learners: int = 1000, seed: int = 42):
        self.n_learners = n_learners
        self.seed = seed
        np.random.seed(seed)
        
        # Define proportions
        self.p_fast = 0.20
        self.p_slow = 0.20
        self.p_avg = 1.0 - (self.p_fast + self.p_slow)
        
    def _sample_gaussian(self, mean: float, std: float, n: int, min_val: float, max_val: float) -> np.ndarray:
        """Helper to sample clipped Gaussian distributions."""
        samples = np.random.normal(mean, std, n)
        return np.clip(samples, min_val, max_val)

    def generate(self) -> pd.DataFrame:
        """Generates the full population dataframe."""
        n_fast = int(self.n_learners * self.p_fast)
        n_slow = int(self.n_learners * self.p_slow)
        n_avg = self.n_learners - n_fast - n_slow
        
        learners = []
        
        # --- Fast Learners ---
        fast_h0 = self._sample_gaussian(8.0, 1.5, n_fast, 5.0, 15.0)
        fast_alpha = self._sample_gaussian(1.25, 0.05, n_fast, 1.10, 1.50)
        fast_beta = self._sample_gaussian(0.90, 0.03, n_fast, 0.80, 0.99)
        fast_compliance = self._sample_gaussian(0.95, 0.05, n_fast, 0.50, 1.0)
        
        for i in range(n_fast):
            learners.append({
                'archetype': 'Fast',
                'memory_strength': fast_h0[i],
                'learning_speed': fast_alpha[i],
                'forgetting_rate': fast_beta[i],
                'review_behavior': fast_compliance[i]
            })
            
        # --- Average Learners ---
        avg_h0 = self._sample_gaussian(5.0, 1.0, n_avg, 2.0, 8.0)
        avg_alpha = self._sample_gaussian(1.10, 0.04, n_avg, 1.01, 1.20)
        avg_beta = self._sample_gaussian(0.80, 0.04, n_avg, 0.60, 0.90)
        avg_compliance = self._sample_gaussian(0.75, 0.10, n_avg, 0.30, 0.95)
        
        for i in range(n_avg):
            learners.append({
                'archetype': 'Average',
                'memory_strength': avg_h0[i],
                'learning_speed': avg_alpha[i],
                'forgetting_rate': avg_beta[i],
                'review_behavior': avg_compliance[i]
            })
            
        # --- Slow Learners ---
        slow_h0 = self._sample_gaussian(2.0, 0.8, n_slow, 0.5, 4.0)
        slow_alpha = self._sample_gaussian(1.05, 0.02, n_slow, 1.01, 1.10)
        slow_beta = self._sample_gaussian(0.60, 0.05, n_slow, 0.30, 0.75)
        slow_compliance = self._sample_gaussian(0.40, 0.15, n_slow, 0.10, 0.80)
        
        for i in range(n_slow):
            learners.append({
                'archetype': 'Slow',
                'memory_strength': slow_h0[i],
                'learning_speed': slow_alpha[i],
                'forgetting_rate': slow_beta[i],
                'review_behavior': slow_compliance[i]
            })
            
        # Create DataFrame
        df = pd.DataFrame(learners)
        
        # Shuffle and add ID
        df = df.sample(frac=1, random_state=self.seed).reset_index(drop=True)
        df.insert(0, 'learner_id', df.index)
        
        return df

def generate_visualizations(df: pd.DataFrame):
    """Generates and saves KDE plots for the learner features."""
    sns.set_theme(style="whitegrid")
    
    features = {
        'memory_strength': ('Initial Memory Strength ($h_0$)', 'Days'),
        'learning_speed': ('Learning Speed ($\\alpha$)', 'Multiplier'),
        'forgetting_rate': ('Forgetting Rate ($\\beta$)', 'Multiplier'),
        'review_behavior': ('Review Compliance Score', 'Probability [0,1]')
    }
    
    # 1. Density Plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    palette = {'Fast': '#2ecc71', 'Average': '#3498db', 'Slow': '#e74c3c'}
    
    for idx, (col, (title, xlabel)) in enumerate(features.items()):
        ax = axes[idx]
        sns.kdeplot(data=df, x=col, hue='archetype', fill=True, 
                    palette=palette, alpha=0.5, ax=ax, common_norm=False)
        ax.set_title(title, fontsize=14, pad=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Density')
        
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, 'population_distributions.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved distributions plot to: {plot_path}")
    plt.close()
    
    # 2. Pairplot
    pairplot = sns.pairplot(df.drop(columns=['learner_id']), hue='archetype', 
                            palette=palette, corner=True, plot_kws={'alpha': 0.6})
    pairplot.fig.suptitle("Learner Population Feature Correlations", y=1.02, fontsize=16)
    pair_path = os.path.join(RESULTS_DIR, 'population_pairplot.png')
    pairplot.savefig(pair_path, dpi=300)
    print(f"Saved pairplot to: {pair_path}")
    plt.close()

def generate_statistics(df: pd.DataFrame) -> str:
    """Generates a formatted statistical summary."""
    summary = df.groupby('archetype').agg(['mean', 'std']).round(3)
    # Drop learner_id from summary
    if 'learner_id' in summary.columns.levels[0]:
        summary = summary.drop(columns=['learner_id'], level=0)
        
    stats_path = os.path.join(RESULTS_DIR, 'population_summary.txt')
    
    output_lines = [
        "=" * 80,
        "SYNTHETIC LEARNER POPULATION SUMMARY",
        "=" * 80,
        f"Total Learners: {len(df)}",
        "",
        "Distribution by Archetype:",
        str(df['archetype'].value_counts()),
        "",
        "-" * 80,
        "Statistical Summary (Mean ± Std):",
        "-" * 80
    ]
    
    # Format nicely
    for arch in ['Fast', 'Average', 'Slow']:
        output_lines.append(f"[{arch} Learners]")
        for feature in ['memory_strength', 'learning_speed', 'forgetting_rate', 'review_behavior']:
            mean = summary.loc[arch, (feature, 'mean')]
            std = summary.loc[arch, (feature, 'std')]
            output_lines.append(f"  {feature:<17}: {mean:.3f} ± {std:.3f}")
        output_lines.append("")
        
    final_output = '\n'.join(output_lines)
    
    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write(final_output)
        
    print(f"Saved statistical summary to: {stats_path}")
    return final_output

if __name__ == "__main__":
    print("Initializing Population Simulator...")
    sim = PopulationSimulator(n_learners=1500)
    
    print("Generating 1500 synthetic learners...")
    df = sim.generate()
    
    csv_path = os.path.join(RESULTS_DIR, 'synthetic_population.csv')
    df.to_csv(csv_path, index=False)
    print(f"Saved dataset to: {csv_path}")
    
    print("\nGenerating visualizations (this may take a moment)...")
    generate_visualizations(df)
    
    print("\nGenerating statistical summaries...")
    stats = generate_statistics(df)
    print("\n" + stats)
    
    print("✅ Simulation complete!")
