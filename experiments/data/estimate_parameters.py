import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

# Add project root to sys path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

from rl_core.cognitive.parameter_estimator import ParameterEstimator

DATA_DIR = os.path.join(project_root, 'data', 'processed')
RESULTS_DIR = os.path.join(project_root, 'results', 'parameter_estimation')
os.makedirs(RESULTS_DIR, exist_ok=True)

def _fit_single_learner(learner_id, group):
    delta_t = group['delta_t'].values
    review_count = group['review_count'].values
    response_correct = group['response_correct'].values
    
    s0, L = ParameterEstimator.estimate_learner_parameters(delta_t, review_count, response_correct)
    
    return {
        'learner_id': learner_id,
        'memory_strength': s0,
        'forgetting_rate': 1.0 / s0 if s0 > 0 and not np.isnan(s0) else np.nan,
        'learning_speed': L,
        'total_interactions': len(group)
    }

def main():
    print("=" * 60)
    print("LEARNER PARAMETER ESTIMATION (MLE)")
    print("=" * 60)
    
    input_path = os.path.join(DATA_DIR, 'duolingo_processed.csv')
    if not os.path.exists(input_path):
        print(f"ERROR: Could not find {input_path}")
        return
        
    print("Loading processed dataset...")
    df = pd.read_csv(input_path)
    
    print("Computing delta_t and review_count...")
    # Make sure it's sorted chronologically
    df = df.sort_values(by=['learner_id', 'item_id', 'timestamp'])
    
    # delta_t is time since LAST review of the SAME item
    # In Duolingo absolute timestamp is usually in seconds or milliseconds.
    # We will compute delta_t in Days to keep math stable.
    df['delta_t'] = df.groupby(['learner_id', 'item_id'])['timestamp'].diff().fillna(0)
    # Convert seconds to days if needed (Assuming timestamps are in seconds for this dataset)
    df['delta_t'] = df['delta_t'] / (60 * 60 * 24) 
    
    df['review_count'] = df.groupby(['learner_id', 'item_id']).cumcount()
    
    # To save compute and bypass sandbox limits, extract Top 1,000 most active learners
    print("Extracting Top 1,000 active learners...")
    top_learners = df['learner_id'].value_counts().head(1000).index
    df_subset = df[df['learner_id'].isin(top_learners)]
    
    # Group by learner
    grouped = df_subset.groupby('learner_id')
    
    print(f"Starting sequential Curve Fitting on {len(grouped)} learners...")
    # Parallel processing fails in the Windows Sandbox due to named pipe permissions.
    # We use a sequential loop instead.
    results = []
    for learner_id, group in grouped:
        results.append(_fit_single_learner(learner_id, group))
    
    # Filter out NaNs (users who couldn't be fit)
    results_df = pd.DataFrame(results).dropna()
    print(f"\nSuccessfully fit {len(results_df)} learners out of {len(top_learners)}")
    
    # Save profiles
    output_path = os.path.join(DATA_DIR, 'learner_profiles.csv')
    results_df.to_csv(output_path, index=False)
    print(f"Saved Learner Profiles to: {output_path}")
    
    # Generate Diagnostics
    print("Generating Visualizations...")
    
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    
    # Filter extreme outliers for cleaner plots
    mem_str = results_df[results_df['memory_strength'] < 200]['memory_strength']
    learn_spd = results_df[results_df['learning_speed'] < 100]['learning_speed']
    
    axs[0].hist(mem_str, bins=50, color='skyblue', edgecolor='black')
    axs[0].set_title('Distribution of Base Memory Strength')
    axs[0].set_xlabel('Memory Strength (Days)')
    axs[0].set_ylabel('Frequency')
    
    axs[1].hist(learn_spd, bins=50, color='lightgreen', edgecolor='black')
    axs[1].set_title('Distribution of Learning Speed')
    axs[1].set_xlabel('Learning Speed (Strength delta per review)')
    axs[1].set_ylabel('Frequency')
    
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, 'parameter_distributions.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved diagnostic distributions to: {plot_path}")
    print("\nExtraction Complete!")

if __name__ == "__main__":
    main()
