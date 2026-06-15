"""
RL-Based Scheduler: Tabular Q-Learning
========================================
The main contribution: an RL agent that learns optimal review scheduling.

Key design decisions:
- Tabular Q-learning (simple, interpretable, stable)
- ε-greedy exploration
- Small state space for IEEE-friendly analysis
- Actions: {1, 3, 7, 14} days (discrete choices)

The RL agent learns to:
1. Recognize learner memory state
2. Choose optimal review intervals
3. Balance retention vs. efficiency
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field
import json
import pickle
import os
import sys

# Add project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

from rl_core.cognitive.memory_model import SimulatedLearner, LearnerPopulation
from rl_core.env.spaced_repetition_env import (
    SpacedRepetitionEnv, MultiLearnerEnv, 
    State, Action, ACTION_TO_INTERVAL
)


@dataclass
class TrainingMetrics:
    """Metrics tracked during training."""
    episode_rewards: List[float] = field(default_factory=list)
    episode_lengths: List[int] = field(default_factory=list)
    episode_retentions: List[float] = field(default_factory=list)
    epsilon_values: List[float] = field(default_factory=list)


class TabularQLearningScheduler:
    """
    Tabular Q-Learning scheduler for spaced repetition.
    
    This is the main contribution of the research - an RL-based
    scheduler that learns optimal review timing from experience.
    
    Algorithm: Q-Learning with ε-greedy exploration
        Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') - Q(s,a)]
    
    Attributes:
        n_states: Number of discrete states
        n_actions: Number of actions
        alpha: Learning rate
        gamma: Discount factor
        epsilon: Exploration rate
        epsilon_decay: Decay rate for epsilon
        epsilon_min: Minimum epsilon value
        Q: Q-table (state × action)
    """
    
    def __init__(
        self,
        n_states: int = 64,
        n_actions: int = 4,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.01
    ):
        """
        Initialize the Q-learning scheduler.
        
        Args:
            n_states: Number of discrete states
            n_actions: Number of actions
            alpha: Learning rate
            gamma: Discount factor
            epsilon: Initial exploration rate
            epsilon_decay: Epsilon decay per episode
            epsilon_min: Minimum epsilon
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Initialize Q-table with small random values
        self.Q = np.random.uniform(0, 0.1, (n_states, n_actions))
        
        # Training metrics
        self.training_metrics = TrainingMetrics()
        self.total_episodes = 0
    
    def get_action(self, state: State, explore: bool = True) -> int:
        """
        Select action using ε-greedy policy.
        
        Args:
            state: Current state
            explore: Whether to use exploration (False for evaluation)
            
        Returns:
            Selected action index
        """
        state_idx = state.to_index()
        
        if explore and np.random.rand() < self.epsilon:
            # Explore: random action
            return np.random.randint(self.n_actions)
        else:
            # Exploit: best action from Q-table
            return int(np.argmax(self.Q[state_idx]))
    
    def update(
        self, 
        state: State, 
        action: int, 
        reward: float, 
        next_state: State, 
        done: bool
    ):
        """
        Update Q-table using Q-learning update rule.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        state_idx = state.to_index()
        next_state_idx = next_state.to_index()
        
        # Q-learning update
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.Q[next_state_idx])
        
        self.Q[state_idx, action] += self.alpha * (target - self.Q[state_idx, action])
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def train_episode(self, env: SpacedRepetitionEnv) -> Dict[str, Any]:
        """
        Train for one episode.
        
        Args:
            env: The environment to train on
            
        Returns:
            Episode summary
        """
        state = env.reset()
        total_reward = 0
        steps = 0
        
        while not env.done:
            # Select action
            action = self.get_action(state, explore=True)
            
            # Execute action
            next_state, reward, done, info = env.step(action)
            
            # Update Q-table
            self.update(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            steps += 1
        
        # Decay epsilon
        self.decay_epsilon()
        self.total_episodes += 1
        
        # Record metrics
        summary = env.get_episode_summary()
        self.training_metrics.episode_rewards.append(total_reward)
        self.training_metrics.episode_lengths.append(steps)
        self.training_metrics.episode_retentions.append(summary['retention_rate'])
        self.training_metrics.epsilon_values.append(self.epsilon)
        
        return summary
    
    def train(
        self, 
        env: SpacedRepetitionEnv, 
        n_episodes: int = 1000,
        verbose: bool = True,
        log_interval: int = 100
    ) -> TrainingMetrics:
        """
        Train the agent for multiple episodes.
        
        Args:
            env: Environment to train on
            n_episodes: Number of training episodes
            verbose: Whether to print progress
            log_interval: How often to print progress
            
        Returns:
            Training metrics
        """
        if verbose:
            print(f"\n🎓 Training for {n_episodes} episodes...")
            print("-" * 50)
        
        for ep in range(n_episodes):
            summary = self.train_episode(env)
            
            if verbose and (ep + 1) % log_interval == 0:
                recent_rewards = self.training_metrics.episode_rewards[-log_interval:]
                recent_retentions = self.training_metrics.episode_retentions[-log_interval:]
                print(f"  Episode {ep+1:4d}: "
                      f"avg_reward={np.mean(recent_rewards):.2f}, "
                      f"avg_retention={np.mean(recent_retentions):.1%}, "
                      f"epsilon={self.epsilon:.3f}")
        
        if verbose:
            print("-" * 50)
            print("✅ Training complete!")
        
        return self.training_metrics
    
    def evaluate(
        self, 
        env: SpacedRepetitionEnv, 
        n_episodes: int = 100
    ) -> Dict[str, float]:
        """
        Evaluate the trained policy.
        
        Args:
            env: Environment to evaluate on
            n_episodes: Number of evaluation episodes
            
        Returns:
            Evaluation metrics
        """
        rewards = []
        retentions = []
        review_counts = []
        
        for _ in range(n_episodes):
            state = env.reset()
            total_reward = 0
            
            while not env.done:
                action = self.get_action(state, explore=False)
                state, reward, done, info = env.step(action)
                total_reward += reward
            
            summary = env.get_episode_summary()
            rewards.append(total_reward)
            retentions.append(summary['retention_rate'])
            review_counts.append(summary['n_reviews'])
        
        return {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'mean_retention': np.mean(retentions),
            'std_retention': np.std(retentions),
            'mean_reviews': np.mean(review_counts),
            'std_reviews': np.std(review_counts),
            'efficiency': np.mean(retentions) / np.mean(review_counts)  # Retention per review
        }
    
    def get_policy_table(self) -> Dict[Tuple[int, int, int, int], str]:
        """
        Get the learned policy as a readable table.
        
        Returns:
            Dictionary mapping state tuples to action names
        """
        policy = {}
        for h_bucket in range(4):
            for time_bucket in range(4):
                for last_outcome in range(2):
                    for difficulty_bucket in range(2):
                        state = State(h_bucket, time_bucket, last_outcome, difficulty_bucket)
                        action_idx = int(np.argmax(self.Q[state.to_index()]))
                        policy[state.to_tuple()] = Action(action_idx).name
        return policy
    
    def print_policy(self):
        """Print the learned policy in a readable format."""
        print("\n📋 Learned Policy:")
        print("=" * 60)
        print("State: (h_bucket, time_bucket, last_outcome, difficulty_bucket) → Action")
        print("-" * 60)
        
        h_labels = ['weak(<3)', 'med(3-7)', 'strong(7-15)', 'v.strong(>15)']
        time_labels = ['soon(<2)', 'med(2-5)', 'long(5-10)', 'v.long(>10)']
        outcome_labels = ['forgot', 'recalled']
        difficulty_labels = ['easy', 'hard']
        
        for h_bucket in range(4):
            for last_outcome in range(2):
                for difficulty_bucket in range(2):
                    print(f"\n  h={h_labels[h_bucket]}, outcome={outcome_labels[last_outcome]}, diff={difficulty_labels[difficulty_bucket]}:")
                    for time_bucket in range(4):
                        state = State(h_bucket, time_bucket, last_outcome, difficulty_bucket)
                        q_values = self.Q[state.to_index()]
                        action_idx = int(np.argmax(q_values))
                        action = Action(action_idx)
                        interval = ACTION_TO_INTERVAL[action]
                        
                        print(f"    time={time_labels[time_bucket]:12s} → "
                              f"wait {interval:2d} days (Q={q_values[action_idx]:.2f})")
        
        print("=" * 60)
    
    def save(self, filepath: str):
        """Save the trained Q-table and parameters."""
        data = {
            'Q': self.Q.tolist(),
            'n_states': self.n_states,
            'n_actions': self.n_actions,
            'alpha': self.alpha,
            'gamma': self.gamma,
            'epsilon': self.epsilon,
            'total_episodes': self.total_episodes
        }
        with open(filepath, 'w') as f:
            json.dump(data, f)
        print(f"✅ Saved Q-table to {filepath}")
    
    def load(self, filepath: str):
        """Load a trained Q-table."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        self.Q = np.array(data['Q'])
        self.n_states = data['n_states']
        self.n_actions = data['n_actions']
        self.total_episodes = data['total_episodes']
        print(f"✅ Loaded Q-table from {filepath}")
    
    def run_simulation(
        self,
        learner: SimulatedLearner,
        total_time: float,
        seed: Optional[int] = None
    ):
        """
        Run the trained policy on a learner (for comparison with baselines).
        
        Args:
            learner: The learner to schedule for
            total_time: Total simulation time
            seed: Random seed
            
        Returns:
            SchedulingResult-like dict for comparison
        """
        if seed is not None:
            np.random.seed(seed)
        
        env = SpacedRepetitionEnv(learner=learner, max_time=total_time)
        state = env.reset()
        
        while not env.done:
            action = self.get_action(state, explore=False)
            state, _, _, _ = env.step(action)
        
        summary = env.get_episode_summary()
        times, h_values = learner.get_h_trajectory()
        
        return {
            'learner_id': learner.learner_id,
            'initial_h': learner.h0,
            'final_h': summary['final_h'],
            'num_reviews': summary['n_reviews'],
            'correct_recalls': summary['n_correct'],
            'final_retention': learner.recall_probability(0),
            'total_time': total_time,
            'h_trajectory': (times, h_values)
        }


def verify_rl_scheduler():
    """Verify the RL scheduler works correctly."""
    print("=" * 60)
    print("RL SCHEDULER VERIFICATION")
    print("=" * 60)
    
    # Create environment and agent
    learner = SimulatedLearner(learner_id=0, h0=5.0)
    env = SpacedRepetitionEnv(learner=learner, max_time=30.0)
    agent = TabularQLearningScheduler(
        n_states=env.n_states,
        n_actions=env.n_actions,
        alpha=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_decay=0.99
    )
    
    print(f"\n🤖 Agent initialized:")
    print(f"  Q-table shape: {agent.Q.shape}")
    print(f"  Learning rate (α): {agent.alpha}")
    print(f"  Discount factor (γ): {agent.gamma}")
    print(f"  Initial ε: {agent.epsilon}")
    
    # Train on single learner first
    print("\n📈 Training on single learner (500 episodes):")
    agent.train(env, n_episodes=500, log_interval=100)
    
    # Evaluate
    print("\n📊 Evaluation (50 episodes):")
    eval_metrics = agent.evaluate(env, n_episodes=50)
    print(f"  Mean reward: {eval_metrics['mean_reward']:.2f} ± {eval_metrics['std_reward']:.2f}")
    print(f"  Mean retention: {eval_metrics['mean_retention']:.1%} ± {eval_metrics['std_retention']:.1%}")
    print(f"  Mean reviews: {eval_metrics['mean_reviews']:.1f} ± {eval_metrics['std_reviews']:.1f}")
    print(f"  Efficiency (ret/rev): {eval_metrics['efficiency']:.3f}")
    
    # Print learned policy
    agent.print_policy()
    
    # Train on diverse population
    print("\n\n🌍 Training on diverse population (1000 episodes):")
    population = LearnerPopulation(n_learners=10, h0_mean=5.0, seed=42)
    multi_env = MultiLearnerEnv(population, max_time=30.0)
    
    diverse_agent = TabularQLearningScheduler(
        n_states=multi_env.n_states,
        n_actions=multi_env.n_actions,
        alpha=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_decay=0.995
    )
    
    for ep in range(1000):
        state = multi_env.reset()
        while not multi_env.env.done:
            action = diverse_agent.get_action(state, explore=True)
            next_state, reward, done, info = multi_env.step(action)
            diverse_agent.update(state, action, reward, next_state, done)
            state = next_state
        diverse_agent.decay_epsilon()
        
        if (ep + 1) % 200 == 0:
            print(f"  Episode {ep+1}: ε={diverse_agent.epsilon:.3f}")
    
    # Evaluate on diverse population
    print("\n📊 Evaluation on diverse population:")
    for learner in population.learners[:3]:
        env = SpacedRepetitionEnv(learner=learner, max_time=30.0)
        metrics = diverse_agent.evaluate(env, n_episodes=20)
        print(f"  h0={learner.h0:.1f}: retention={metrics['mean_retention']:.1%}, "
              f"reviews={metrics['mean_reviews']:.1f}")
    
    print("\n" + "=" * 60)
    print("✅ RL scheduler verification complete!")
    print("=" * 60)
    
    return True


if __name__ == "__main__":
    np.random.seed(42)
    verify_rl_scheduler()
