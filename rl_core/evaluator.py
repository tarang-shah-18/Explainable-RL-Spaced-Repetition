import pandas as pd
import numpy as np
import os
from collections import defaultdict

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class MetricLogger:
    def __init__(self):
        self.total_correct = 0
        self.total_reviews = 0
        self.total_cost = 0.0
        self.sum_recall_prob = 0.0
        self.episode_count = 0

    def log_step(self, recall_prob: float, correct: bool, cost: float):
        self.total_reviews += 1
        if correct:
            self.total_correct += 1
        self.total_cost += cost
        self.sum_recall_prob += recall_prob

    def compute_metrics(self) -> dict:
        retention_rate = (self.total_correct / self.total_reviews) * 100 if self.total_reviews > 0 else 0
        review_burden = self.total_reviews
        average_recall = (self.sum_recall_prob / self.total_reviews) * 100 if self.total_reviews > 0 else 0
        
        # Learning Efficiency: Retention Rate per unit of Review Burden (or just retention / reviews)
        # Higher is better. If you achieve 90% retention with 10 reviews vs 100 reviews.
        learning_efficiency = retention_rate / review_burden if review_burden > 0 else 0
        
        return {
            "Retention Rate (%)": round(retention_rate, 2),
            "Review Burden": review_burden,
            "Learning Efficiency": round(learning_efficiency, 4),
            "Average Recall (%)": round(average_recall, 2),
            "Scheduling Cost": round(self.total_cost, 2)
        }

class Evaluator:
    """
    Evaluates Agents or Baselines across the Gymnasium Environment.
    """
    def __init__(self, env):
        self.env = env
        self.results = {}

    def evaluate_scheduler(self, name: str, scheduler, num_episodes: int = 100):
        """
        Runs the scheduler/agent through the environment and tracks metrics.
        """
        logger = MetricLogger()
        
        for _ in range(num_episodes):
            state, info = self.env.reset()
            if hasattr(scheduler, 'reset'):
                scheduler.reset()
                
            done = False
            truncated = False
            
            while not done and not truncated:
                # Some agents might need state tensor, others just need numpy
                action = scheduler.select_action(state)
                
                next_state, reward, done, truncated, info = self.env.step(action)
                
                # The environment needs to provide recall probability and correctness in `info`
                # If they aren't provided directly, we can infer from the reward or state,
                # but let's assume `info` contains them based on our env design.
                recall_prob = info.get('p_before', state[2] if len(state) > 2 else 0.5)
                correct = info.get('recalled', True) # fallback
                
                # Invert reward to get "Cost" if the environment gives positive rewards.
                # Actually, standard is negative penalty for overreview, positive for retention.
                # Scheduling Cost can just be the accumulated absolute negative penalties, or we 
                # can just log the total negative reward components.
                cost = -reward if reward < 0 else 0
                
                logger.log_step(recall_prob, correct, cost)
                
                # Update baselines if applicable
                if hasattr(scheduler, 'update'):
                    scheduler.update(reward, correct)
                    
                state = next_state
                
        self.results[name] = logger.compute_metrics()

    def generate_experiment_table(self, output_dir: str = os.path.join(project_root, 'results', 'experiments', 'ddqn', 'evaluation')):
        """
        Exports the metrics to Pandas DataFrame, CSV, and Markdown.
        """
        os.makedirs(output_dir, exist_ok=True)
        
        df = pd.DataFrame.from_dict(self.results, orient='index')
        df.index.name = "Scheduler Model"
        
        # Save to CSV
        csv_path = os.path.join(output_dir, "evaluation_metrics.csv")
        df.to_csv(csv_path)
        
        # Save to Markdown
        md_path = os.path.join(output_dir, "evaluation_metrics.md")
        with open(md_path, "w") as f:
            f.write("# Spaced Repetition Evaluation Metrics\n\n")
            f.write(df.to_string())
            
        print(f"\n[Experiment Results Generated]")
        print(df.to_string())
        print(f"\nSaved tables to: {output_dir}/")
        return df
