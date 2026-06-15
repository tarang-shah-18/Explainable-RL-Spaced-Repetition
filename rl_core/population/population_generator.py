import os
import numpy as np
import pandas as pd
from scipy import stats

class PopulationGenerator:
    """
    Learns empirical distributions from extracted learner profiles and 
    generates statistically equivalent synthetic populations.
    """
    def __init__(self, profiles_path: str):
        if not os.path.exists(profiles_path):
            raise FileNotFoundError(f"Cannot find extracted profiles at: {profiles_path}")
            
        self.empirical_df = pd.read_csv(profiles_path)
        
        # Standardize column names for backwards compatibility with older schemas
        rename_dict = {}
        if 'h0' in self.empirical_df.columns:
            rename_dict['h0'] = 'memory_strength'
        if 'difficulty' in self.empirical_df.columns:
            rename_dict['difficulty'] = 'learning_speed'
        if rename_dict:
            self.empirical_df = self.empirical_df.rename(columns=rename_dict)
            
        # Filter extreme outliers to prevent KDE skew
        self.valid_data = self.empirical_df[
            (self.empirical_df['memory_strength'] > 0) &
            (self.empirical_df['memory_strength'] < 500) &
            (self.empirical_df['learning_speed'] >= 0) &
            (self.empirical_df['learning_speed'] < 200)
        ].copy()
        
        # We will fit a Multivariate Gaussian KDE on the joint distribution
        # of (Memory Strength, Learning Speed) to preserve their mathematical correlation.
        self.kde = None
        self._fit_distribution()
        
    def _fit_distribution(self):
        """Fits the Multivariate Kernel Density Estimate."""
        values = np.vstack([
            self.valid_data['memory_strength'].values,
            self.valid_data['learning_speed'].values
        ])
        
        # Scott's Rule for bandwidth selection
        self.kde = stats.gaussian_kde(values, bw_method='scott')
        
    def generate_population(self, n_learners: int = 1000) -> pd.DataFrame:
        """
        Samples N realistic synthetic learners from the fitted distribution.
        """
        if self.kde is None:
            raise ValueError("KDE Model has not been fitted.")
            
        # Sample from the joint distribution
        samples = self.kde.resample(n_learners)
        
        # Ensure biological constraints (no negative memory/speed)
        memory_strength = np.clip(samples[0], 0.1, 500)
        learning_speed = np.clip(samples[1], 0.0, 200)
        
        # Re-derive forgetting rate
        forgetting_rate = 1.0 / memory_strength
        
        synthetic_df = pd.DataFrame({
            'learner_id': [f"syn_{i}" for i in range(n_learners)],
            'memory_strength': memory_strength,
            'forgetting_rate': forgetting_rate,
            'learning_speed': learning_speed,
            'is_synthetic': True
        })
        
        return synthetic_df
