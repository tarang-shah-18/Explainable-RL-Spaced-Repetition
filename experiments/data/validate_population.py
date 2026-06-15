import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Add project root to sys path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

from rl_core.population.population_generator import PopulationGenerator

DATA_DIR = os.path.join(project_root, 'data', 'processed')
RESULTS_DIR = os.path.join(project_root, 'results', 'population_validation')
os.makedirs(RESULTS_DIR, exist_ok=True)

def calculate_overlap(empirical: np.ndarray, synthetic: np.ndarray, bins: int = 100) -> float:
    """Calculates histogram intersection overlap between two distributions."""
    min_val = min(np.min(empirical), np.min(synthetic))
    max_val = max(np.max(empirical), np.max(synthetic))
    
    emp_hist, _ = np.histogram(empirical, bins=bins, range=(min_val, max_val), density=True)
    syn_hist, _ = np.histogram(synthetic, bins=bins, range=(min_val, max_val), density=True)
    
    # Normalize
    emp_hist = emp_hist / np.sum(emp_hist)
    syn_hist = syn_hist / np.sum(syn_hist)
    
    overlap = np.sum(np.minimum(emp_hist, syn_hist))
    return overlap

def main():
    print("=" * 60)
    print("SYNTHETIC POPULATION VALIDATION")
    print("=" * 60)
    
    profiles_path = os.path.join(DATA_DIR, 'learner_profiles.csv')
    if not os.path.exists(profiles_path):
        print(f"ERROR: Could not find extracted profiles at {profiles_path}. Run estimate_parameters.py first.")
        return
        
    print("1. Fitting Multivariate KDE to Empirical Data...")
    generator = PopulationGenerator(profiles_path)
    empirical_df = generator.valid_data
    
    N_SAMPLES = len(empirical_df)
    print(f"2. Generating {N_SAMPLES} Synthetic Learners...")
    synthetic_df = generator.generate_population(n_learners=N_SAMPLES)
    
    print("\n--- STATISTICAL VALIDATION ---\n")
    
    features = ['memory_strength', 'learning_speed']
    
    for feat in features:
        emp_vals = empirical_df[feat].values
        syn_vals = synthetic_df[feat].values
        
        # 1. Mean / Std Analysis
        emp_mean, emp_std = np.mean(emp_vals), np.std(emp_vals)
        syn_mean, syn_std = np.mean(syn_vals), np.std(syn_vals)
        
        print(f"[{feat.upper()}]")
        print(f"  Empirical Mean: {emp_mean:.3f} | Std: {emp_std:.3f}")
        print(f"  Synthetic Mean: {syn_mean:.3f} | Std: {syn_std:.3f}")
        
        # 2. Distribution Overlap
        overlap = calculate_overlap(emp_vals, syn_vals)
        print(f"  Histogram Overlap: {overlap*100:.2f}%")
        
        # 3. Kolmogorov-Smirnov (KS) Test
        stat, p_val = stats.ks_2samp(emp_vals, syn_vals)
        print(f"  KS-Test Statistic: {stat:.4f} | p-value: {p_val:.4e}")
        if p_val > 0.05:
            print("  -> RESULT: Statistically Indistinguishable (Null hypothesis accepted)\n")
        else:
            print("  -> RESULT: Statistically Distinct (Expected with very large N, rely on Overlap %)\n")
            
    print("3. Generating Publication-Ready Plots...")
    
    # Set seaborn style for publication quality
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.5)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    for i, feat in enumerate(features):
        ax = axes[i]
        sns.kdeplot(data=empirical_df, x=feat, fill=True, alpha=0.4, label="Empirical (Duolingo)", color='blue', ax=ax)
        sns.kdeplot(data=synthetic_df, x=feat, fill=True, alpha=0.4, label="Synthetic (KDE)", color='orange', ax=ax)
        
        ax.set_title(f'Density Overlay: {feat.replace("_", " ").title()}')
        ax.set_xlabel('Parameter Value')
        ax.set_ylabel('Density')
        ax.legend()
        
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, 'population_validation_overlay.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save the synthetic population
    out_path = os.path.join(DATA_DIR, 'synthetic_population.csv')
    synthetic_df.to_csv(out_path, index=False)
    
    print(f"Saved publication plot to: {plot_path}")
    print(f"Saved synthetic population data to: {out_path}")
    print("\nValidation Complete!")

if __name__ == "__main__":
    main()
