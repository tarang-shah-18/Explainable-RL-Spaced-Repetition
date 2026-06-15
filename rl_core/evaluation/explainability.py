import numpy as np
import torch
import pandas as pd
from collections import defaultdict
from rl_core.agents.double_dqn_agent import DoubleDQNAgent

class ExplainabilityModule:
    """
    Probes a trained Double DQN agent to extract interpretable 
    metrics like policy heatmaps, action distributions, and gradients.
    """
    def __init__(self, agent: DoubleDQNAgent, env):
        self.agent = agent
        self.env = env
        
    def compute_policy_heatmap(self, resolution=50) -> pd.DataFrame:
        """
        Generates a 2D meshgrid over Memory Strength (h_norm) and Recall Prob (p_recall).
        Fixes Forgetting Rate, Review Count, and Learner Type to average values.
        Returns a DataFrame mapping [h_norm, p_recall] -> action_interval.
        """
        h_vals = np.linspace(0.0, 1.0, resolution)
        p_vals = np.linspace(0.0, 1.0, resolution)
        
        # Default fixed values for other state dimensions
        beta_norm = 0.5    # average forgetting rate
        reviews_norm = 0.1 # mature card
        type_feat = 0.5    # average learner
        uncert_norm = 0.2  # average uncertainty
        
        results = []
        for h in h_vals:
            for p in p_vals:
                state = np.array([h, beta_norm, p, reviews_norm, type_feat, uncert_norm], dtype=np.float32)
                # Compute best action
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.agent.device)
                    q_values = self.agent.online_net(state_tensor)
                    action_idx = q_values.argmax(dim=1).item()
                    interval = self.env.ACTION_TO_INTERVAL[action_idx]
                
                results.append({
                    'Memory Strength (Norm)': h,
                    'Recall Probability': p,
                    'Chosen Interval': interval
                })
                
        return pd.DataFrame(results)

    def extract_episode_statistics(self, num_episodes=100) -> dict:
        """
        Runs the agent through the environment to track the distribution
        of chosen actions and how intervals correlate with review counts.
        """
        action_counts = defaultdict(int)
        interval_vs_review = []
        
        from rl_core.cognitive.memory_model import SimulatedLearner
        
        for ep in range(num_episodes):
            # Rotate learner types
            arch_choice = ['fast', 'average', 'slow'][ep % 3]
            self.env.learner = SimulatedLearner.create_archetype(learner_id=ep, archetype=arch_choice)
            state, _ = self.env.reset()
            
            done = False
            truncated = False
            
            while not done and not truncated:
                action_idx = self.agent.select_action(state, evaluate=True)
                interval = self.env.ACTION_TO_INTERVAL[action_idx]
                
                action_counts[interval] += 1
                
                # State[3] is normalized review count. Multiply by max_reviews to get raw count.
                # Assuming max_reviews = 50.0 based on state_encoder defaults
                raw_reviews = int(state[3] * 50.0)
                interval_vs_review.append({
                    'Review Count': raw_reviews,
                    'Chosen Interval': interval,
                    'Learner Type': arch_choice.capitalize()
                })
                
                state, _, done, truncated, _ = self.env.step(action_idx)
                
        return {
            'action_distribution': action_counts,
            'interval_vs_review': pd.DataFrame(interval_vs_review)
        }

    def compute_feature_importance_gradients(self, num_samples=1000) -> pd.DataFrame:
        """
        Uses PyTorch autograd to compute the gradient of the max Q-value
        with respect to the input state features.
        Higher average absolute gradient = Higher Feature Saliency.
        """
        # We sample random valid states
        states = np.random.uniform(low=0.0, high=1.0, size=(num_samples, 6)).astype(np.float32)
        state_tensors = torch.FloatTensor(states).to(self.agent.device)
        state_tensors.requires_grad = True
        
        # Forward pass
        q_values = self.agent.online_net(state_tensors)
        max_q_values, _ = q_values.max(dim=1)
        
        # Backward pass: compute gradients of max_q_values w.r.t input states
        # We sum the max_q_values to get a scalar to call backward on, 
        # since each input only affects its corresponding output.
        loss = max_q_values.sum()
        loss.backward()
        
        # Gradients
        grads = state_tensors.grad.cpu().numpy()
        abs_grads = np.abs(grads)
        
        mean_abs_grads = np.mean(abs_grads, axis=0)
        
        feature_names = [
            'Memory Strength (h)', 
            'Forgetting Rate (beta)', 
            'Recall Probability', 
            'Review Count', 
            'Learner Type',
            'Uncertainty'
        ]
        
        df = pd.DataFrame({
            'Feature': feature_names,
            'Mean Absolute Gradient (Saliency)': mean_abs_grads
        })
        # Normalize to percentage
        total_grad = df['Mean Absolute Gradient (Saliency)'].sum()
        df['Relative Importance (%)'] = (df['Mean Absolute Gradient (Saliency)'] / total_grad) * 100
        
        return df.sort_values('Relative Importance (%)', ascending=False)
