import os
import numpy as np
import pandas as pd
from scipy import stats
from collections import defaultdict
from rl_core.evaluator import MetricLogger

class StatisticalEvaluator:
    """
    Evaluates schedulers by tracking granular per-episode metrics 
    to build a distribution for statistical significance testing.
    """
    def __init__(self, env):
        self.env = env
        # Dictionary of lists, e.g. self.distributions['DDQN'] = [retention_ep1, retention_ep2, ...]
        self.distributions = defaultdict(list)
        
    def evaluate_scheduler(self, name: str, scheduler, num_episodes: int = 100):
        """
        Runs the scheduler and logs the retention rate achieved for EACH episode independently.
        """
        for _ in range(num_episodes):
            logger = MetricLogger()
            state, info = self.env.reset()
            
            if hasattr(scheduler, 'reset'):
                scheduler.reset()
                
            done = False
            truncated = False
            
            while not done and not truncated:
                action = scheduler.select_action(state)
                next_state, reward, done, truncated, info = self.env.step(action)
                
                recall_prob = info.get('p_before', state[2] if len(state) > 2 else 0.5)
                correct = info.get('recalled', True)
                cost = -reward if reward < 0 else 0
                
                logger.log_step(recall_prob, correct, cost)
                
                if hasattr(scheduler, 'update'):
                    scheduler.update(reward, correct)
                    
                state = next_state
                
            ep_metrics = logger.compute_metrics()
            # Store the full ep_metrics dictionary instead of just the retention rate
            self.distributions[name].append(ep_metrics)
            
    def compute_cohens_d(self, dist_a: list, dist_b: list) -> float:
        """
        Computes Cohen's d effect size between two distributions.
        d = (Mean_A - Mean_B) / Pooled_Std_Dev
        """
        n1, n2 = len(dist_a), len(dist_b)
        var1, var2 = np.var(dist_a, ddof=1), np.var(dist_b, ddof=1)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        
        # Prevent division by zero
        if pooled_std == 0:
            return 0.0
            
        return (np.mean(dist_a) - np.mean(dist_b)) / pooled_std

    def run_tests_vs_baseline(self, target_model: str) -> pd.DataFrame:
        if target_model not in self.distributions:
            raise ValueError(f"Target model '{target_model}' not found in evaluated distributions.")
            
        target_retentions = [ep['Retention Rate (%)'] for ep in self.distributions[target_model]]
        target_mean = np.mean(target_retentions)
        
        results = []
        
        for baseline_name, baseline_dist in self.distributions.items():
            if baseline_name == target_model:
                continue
                
            baseline_retentions = [ep['Retention Rate (%)'] for ep in baseline_dist]
            baseline_mean = np.mean(baseline_retentions)
            
            t_stat, p_val_t = stats.ttest_ind(target_retentions, baseline_retentions, equal_var=False)
            u_stat, p_val_u = stats.mannwhitneyu(target_retentions, baseline_retentions, alternative='two-sided')
            effect_size = self.compute_cohens_d(target_retentions, baseline_retentions)
            
            def get_sig_stars(p):
                if p < 0.001: return "***"
                if p < 0.01: return "**"
                if p < 0.05: return "*"
                return "ns"
                
            results.append({
                "Baseline Model": baseline_name,
                "Target Mean (%)": round(target_mean, 2),
                "Baseline Mean (%)": round(baseline_mean, 2),
                "Cohen's d": round(effect_size, 3),
                "T-Test p-val": f"{p_val_t:.2e}",
                "M-W U p-val": f"{p_val_u:.2e}",
                "Significance": get_sig_stars(p_val_u)
            })
            
        return pd.DataFrame(results)

    def generate_experiment_table(self) -> pd.DataFrame:
        """Computes mean metrics across all episodes for each model."""
        summary = {}
        for name, metrics_list in self.distributions.items():
            # Aggregate keys across all episode dicts
            aggregated = defaultdict(list)
            for m in metrics_list:
                for k, v in m.items():
                    aggregated[k].append(v)
            
            # Compute mean for each metric
            summary[name] = {k: np.mean(v) for k, v in aggregated.items()}
            
        df = pd.DataFrame.from_dict(summary, orient='index')
        return df
