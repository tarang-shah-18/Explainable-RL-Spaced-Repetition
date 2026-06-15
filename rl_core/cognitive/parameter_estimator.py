import numpy as np
from scipy.optimize import curve_fit
import warnings

def recall_probability_curve(X, s0, L):
    """
    Mathematical model for Spaced Repetition recall probability.
    X: tuple of (delta_t, review_count)
    s0: Base memory strength (initial)
    L: Learning speed (how much strength increases per review)
    
    Formula: P = exp(-delta_t / (s0 + L * review_count))
    """
    delta_t, review_count = X
    
    # Prevent division by zero or negative strength
    strength = s0 + L * review_count
    strength = np.clip(strength, 1e-5, np.inf)
    
    return np.exp(-delta_t / strength)

class ParameterEstimator:
    """
    Estimates Cognitive Parameters for learners using 
    Non-Linear Least Squares Curve Fitting on historical data.
    """
    
    @staticmethod
    def estimate_learner_parameters(delta_t: np.ndarray, review_count: np.ndarray, response_correct: np.ndarray):
        """
        Fits the recall_probability_curve to the learner's data.
        Returns: (base_memory_strength, learning_speed)
        """
        if len(delta_t) < 5:
            # Not enough data to fit a curve
            return np.nan, np.nan
            
        X = (delta_t, review_count)
        y = response_correct
        
        # Initial guesses: s0=10.0, L=5.0
        p0 = [10.0, 5.0]
        # Bounds: s0 in [0.1, 1000], L in [0.0, 500]
        bounds = ([0.1, 0.0], [1000.0, 500.0])
        
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, _ = curve_fit(recall_probability_curve, X, y, p0=p0, bounds=bounds, maxfev=1000)
            return popt[0], popt[1]
        except RuntimeError:
            # Optimal parameters not found
            return np.nan, np.nan
        except Exception:
            return np.nan, np.nan
