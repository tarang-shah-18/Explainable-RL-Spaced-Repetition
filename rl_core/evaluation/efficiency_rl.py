"""
Efficiency-Optimized RL Scheduler
=================================
Extended action space with longer intervals to achieve SM2-like efficiency.

Key changes:
1. Extended action space: {1, 3, 7, 14, 21, 30} days
2. Modified reward function for efficiency
3. Better state representation for long-term planning
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from enum import IntEnum 
import os

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_core.cognitive.memory_model import SimulatedLearner, LearnerPopulation


class ExtendedAction(IntEnum):
    """Extended action space with longer intervals."""
    DAY_1 = 0
    DAY_3 = 1
    DAY_7 = 2
    DAY_14 = 3
    DAY_21 = 4
    DAY_30 = 5


EXTENDED_ACTION_TO_INTERVAL = {
    ExtendedAction.DAY_1: 1,
    ExtendedAction.DAY_3: 3,
    ExtendedAction.DAY_7: 7,
    ExtendedAction.DAY_14: 14,
    ExtendedAction.DAY_21: 21,
    ExtendedAction.DAY_30: 30,
}


@dataclass 
class State:
    h_bucket: int
    time_bucket: int
    last_outcome: int
    
    def to_index(self, n_h=4, n_time=4):
        return self.h_bucket * n_time * 2 + self.time_bucket * 2 + self.last_outcome


class EfficiencyEnv:
    """Environment optimized for efficiency with extended actions."""
    
    H_BUCKETS = [3.0, 7.0, 15.0]
    TIME_BUCKETS = [3.0, 7.0, 14.0]
    
    def __init__(self, learner, max_time=30.0, review_cost=0.3):
        self.learner = learner
        self.max_time = max_time
        self.review_cost = review_cost
        
        self.current_time = 0.0
        self.last_review_time = 0.0
        self.last_outcome = True
        self.done = False
        self.history = []
    
    @property
    def n_states(self):
        return 4 * 4 * 2  # 32
    
    @property
    def n_actions(self):
        return 6  # Extended action space
    
    def _bucketize(self, value, boundaries):
        for i, b in enumerate(boundaries):
            if value < b:
                return i
        return len(boundaries)
    
    def _get_state(self):
        time_since = self.current_time - self.last_review_time
        return State(
            h_bucket=self._bucketize(self.learner.h, self.H_BUCKETS),
            time_bucket=self._bucketize(time_since, self.TIME_BUCKETS),
            last_outcome=int(self.last_outcome)
        )
    
    def reset(self, learner=None):
        if learner:
            self.learner = learner
        self.learner.reset()
        self.current_time = 0.0
        self.last_review_time = 0.0
        self.last_outcome = True
        self.done = False
        self.history = []
        return self._get_state()
    
    def step(self, action):
        interval = EXTENDED_ACTION_TO_INTERVAL[ExtendedAction(action)]
        self.current_time += interval
        
        if self.current_time >= self.max_time:
            self.done = True
            return self._get_state(), 0, True, {}
        
        outcome = self.learner.review(interval)
        self.last_review_time = self.current_time
        self.last_outcome = outcome
        
        # Efficiency-focused reward
        # Bonus for correct + bonus for using longer intervals
        reward = float(outcome) - self.review_cost
        
        # Extra bonus for longer intervals to encourage efficiency
        if interval >= 7:
            reward += 0.05 * (interval / 30.0)
        
        self.history.append({
            'time': self.current_time,
            'interval': interval,
            'outcome': outcome,
            'h': self.learner.h
        })
        
        return self._get_state(), reward, self.done, {'outcome': outcome}
    
    def get_summary(self):
        n_reviews = len(self.history)
        n_correct = sum(e['outcome'] for e in self.history)
        return {
            'n_reviews': n_reviews,
            'n_correct': n_correct,
            'retention': n_correct / n_reviews if n_reviews > 0 else 0
        }


@dataclass
class TrainingMetrics:
    rewards: List[float] = field(default_factory=list)
    retentions: List[float] = field(default_factory=list)
    epsilon: List[float] = field(default_factory=list)


class EfficiencyQLearning:
    """Q-Learning agent optimized for efficiency."""
    
    def __init__(self, n_states=32, n_actions=6, alpha=0.2, gamma=0.85,
                 epsilon=1.0, epsilon_decay=0.997, epsilon_min=0.02):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Initialize Q-table favoring longer intervals
        self.Q = np.random.uniform(0, 0.1, (n_states, n_actions))
        # Slight bias toward longer intervals
        for s in range(n_states):
            for a in range(n_actions):
                self.Q[s, a] += 0.01 * a  # Higher initial Q for longer intervals
        
        self.metrics = TrainingMetrics()
    
    def get_action(self, state, explore=True):
        s = state.to_index()
        if explore and np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.Q[s]))
    
    def update(self, state, action, reward, next_state, done):
        s = state.to_index()
        ns = next_state.to_index()
        
        target = reward if done else reward + self.gamma * np.max(self.Q[ns])
        self.Q[s, action] += self.alpha * (target - self.Q[s, action])
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def run_simulation(self, learner, total_time=30.0, seed=None):
        if seed:
            np.random.seed(seed)
        
        env = EfficiencyEnv(learner, max_time=total_time)
        state = env.reset()
        
        while not env.done:
            action = self.get_action(state, explore=False)
            state, _, _, _ = env.step(action)
        
        summary = env.get_summary()
        return {
            'learner_id': learner.learner_id,
            'initial_h': learner.h0,
            'final_h': learner.h,
            'num_reviews': summary['n_reviews'],
            'correct_recalls': summary['n_correct'],
            'retention': summary['retention']
        }


def train_efficiency_agent(n_episodes=3000, review_cost=0.3, seed=42):
    """Train an efficiency-focused agent."""
    np.random.seed(seed)
    
    population = LearnerPopulation(n_learners=20, h0_mean=6.0, h0_std=3.0, seed=seed)
    agent = EfficiencyQLearning(n_actions=6, alpha=0.2, gamma=0.85,
                                 epsilon=1.0, epsilon_decay=0.997)
    
    for ep in range(n_episodes):
        learner = population.learners[ep % len(population)]
        env = EfficiencyEnv(learner, max_time=30.0, review_cost=review_cost)
        state = env.reset()
        
        while not env.done:
            action = agent.get_action(state, explore=True)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
        
        summary = env.get_summary()
        agent.metrics.rewards.append(sum(e['outcome'] for e in env.history) - 
                                    review_cost * len(env.history))
        agent.metrics.retentions.append(summary['retention'])
        agent.metrics.epsilon.append(agent.epsilon)
        
        agent.decay_epsilon()
    
    return agent


def evaluate_agent(agent, seed=42):
    """Evaluate on test learners."""
    np.random.seed(seed)
    h0_values = [2.0, 4.0, 6.0, 10.0, 15.0]
    
    total_reviews = 0
    total_correct = 0
    results = []
    
    for i, h0 in enumerate(h0_values):
        learner = SimulatedLearner(learner_id=i, h0=h0)
        result = agent.run_simulation(learner, 30.0, seed=seed)
        total_reviews += result['num_reviews']
        total_correct += result['correct_recalls']
        results.append(result)
    
    avg_reviews = total_reviews / 5
    avg_retention = total_correct / total_reviews if total_reviews > 0 else 0
    
    return {
        'avg_reviews': avg_reviews,
        'avg_retention': avg_retention,
        'efficiency': avg_retention / avg_reviews if avg_reviews > 0 else 0,
        'per_learner': results
    }


def run_all_baselines(seed=42):
    """Run baselines for comparison."""
    from rl_core.baselines.fixed import FixedHalfLifeScheduler
    from rl_core.baselines.sm2 import SM2Scheduler
    
    results = {}
    h0_values = [2.0, 4.0, 6.0, 10.0, 15.0]
    
    # Fixed
    fixed = FixedHalfLifeScheduler(assumed_h=10.0, target_retention=0.7)
    reviews, correct = 0, 0
    for i, h0 in enumerate(h0_values):
        learner = SimulatedLearner(learner_id=i, h0=h0)
        r = fixed.run_simulation(learner, 30.0, seed=seed)
        reviews += r.num_reviews
        correct += r.correct_recalls
    results['Fixed'] = {
        'avg_reviews': reviews / 5,
        'avg_retention': correct / reviews if reviews > 0 else 0,
        'efficiency': (correct / reviews) / (reviews / 5) if reviews > 0 else 0
    }
    
    # SM2
    reviews, correct = 0, 0
    for i, h0 in enumerate(h0_values):
        learner = SimulatedLearner(learner_id=i, h0=h0)
        sm2 = SM2Scheduler()
        r = sm2.run_simulation(learner, 30.0, seed=seed)
        reviews += r.num_reviews
        correct += r.correct_recalls
    results['SM2'] = {
        'avg_reviews': reviews / 5,
        'avg_retention': correct / reviews if reviews > 0 else 0,
        'efficiency': (correct / reviews) / (reviews / 5) if reviews > 0 else 0
    }
    
    return results


def create_comparison_plot(rl_results_list, baseline_results):
    """Create final comparison plot."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # === LEFT: Pareto Frontier ===
    ax1 = axes[0]
    
    # Plot RL configurations
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(rl_results_list)))
    for i, (name, data) in enumerate(rl_results_list):
        ax1.scatter(data['avg_reviews'], data['avg_retention'],
                   s=200, c=[colors[i]], marker='o', edgecolor='black', linewidth=1.5,
                   label=name, zorder=5)
    
    # Plot baselines
    fixed = baseline_results['Fixed']
    sm2 = baseline_results['SM2']
    
    ax1.scatter(fixed['avg_reviews'], fixed['avg_retention'],
               s=300, c='#e74c3c', marker='s', edgecolor='black', linewidth=2,
               label=f"Fixed", zorder=6)
    ax1.scatter(sm2['avg_reviews'], sm2['avg_retention'],
               s=300, c='#3498db', marker='^', edgecolor='black', linewidth=2,
               label=f"SM2", zorder=6)
    
    # Reference
    ax1.axhline(y=sm2['avg_retention'], color='#3498db', linestyle=':', alpha=0.5)
    ax1.axvline(x=sm2['avg_reviews'], color='#3498db', linestyle=':', alpha=0.5)
    
    ax1.set_xlabel('Average Reviews (Lower = Efficient)', fontsize=12)
    ax1.set_ylabel('Retention Rate (Higher = Better)', fontsize=12)
    ax1.set_title('Pareto Frontier: RL with Extended Action Space\n'
                 'Balancing Retention and Efficiency', fontsize=13)
    ax1.legend(loc='lower right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 35)
    ax1.set_ylim(0.3, 1.0)
    
    # === RIGHT: Efficiency Comparison ===
    ax2 = axes[1]
    
    methods = ['Fixed', 'SM2'] + [name for name, _ in rl_results_list]
    efficiencies = [baseline_results['Fixed']['efficiency'],
                   baseline_results['SM2']['efficiency']] + \
                  [data['efficiency'] for _, data in rl_results_list]
    retentions = [baseline_results['Fixed']['avg_retention'],
                 baseline_results['SM2']['avg_retention']] + \
                [data['avg_retention'] for _, data in rl_results_list]
    
    x = np.arange(len(methods))
    width = 0.35
    
    bar_colors = ['#e74c3c', '#3498db'] + list(colors)
    
    ax2.bar(x - width/2, efficiencies, width, color=bar_colors, alpha=0.9, 
           edgecolor='black', label='Efficiency')
    ax2.bar(x + width/2, retentions, width, color=bar_colors, alpha=0.4,
           edgecolor='black', hatch='//', label='Retention')
    
    ax2.axhline(y=sm2['efficiency'], color='#3498db', linestyle='--', linewidth=2,
               label=f'SM2 Eff: {sm2["efficiency"]:.3f}')
    
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=45, ha='right')
    ax2.set_ylabel('Score')
    ax2.set_title('Efficiency vs Retention by Method')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_path = os.path.join(project_root, 'results', 'paper_figures', 'efficiency_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def main():
    print("=" * 70)
    print("  EFFICIENCY-OPTIMIZED RL ANALYSIS")
    print("  Extended Action Space for Better Efficiency")
    print("=" * 70)
    
    os.makedirs(os.path.join(project_root, 'results', 'paper_figures'), exist_ok=True)
    SEED = 42
    
    # Train agents with different review costs
    configs = [
        ('RL-c=0.1', 0.1),
        ('RL-c=0.3', 0.3),
        ('RL-c=0.5', 0.5),
        ('RL-c=0.8', 0.8),
    ]
    
    rl_results = []
    
    print("\n🤖 Training efficiency-optimized RL agents (extended action space)...")
    for name, cost in configs:
        print(f"\n  Training {name}...")
        agent = train_efficiency_agent(n_episodes=3000, review_cost=cost, seed=SEED)
        stats = evaluate_agent(agent, seed=SEED)
        rl_results.append((name, stats))
        print(f"    → Ret: {stats['avg_retention']:.1%}, "
              f"Rev: {stats['avg_reviews']:.1f}, "
              f"Eff: {stats['efficiency']:.4f}")
    
    print("\n📊 Running baselines...")
    baseline_results = run_all_baselines(seed=SEED)
    sm2 = baseline_results['SM2']
    print(f"  SM2: Ret={sm2['avg_retention']:.1%}, Rev={sm2['avg_reviews']:.1f}, "
          f"Eff={sm2['efficiency']:.4f}")
    
    print("\n📈 Creating comparison plot...")
    create_comparison_plot(rl_results, baseline_results)
    
    # Summary table
    print("\n" + "=" * 85)
    print("FINAL COMPARISON: EXTENDED ACTION SPACE RL")
    print("=" * 85)
    print(f"{'Method':<15} {'Retention':>12} {'Reviews':>10} {'Efficiency':>12} {'vs SM2':>12}")
    print("-" * 85)
    
    for method in ['Fixed', 'SM2']:
        data = baseline_results[method]
        vs_sm2 = ((data['efficiency'] / sm2['efficiency']) - 1) * 100
        print(f"{method:<15} {data['avg_retention']:>12.1%} {data['avg_reviews']:>10.1f} "
              f"{data['efficiency']:>12.4f} {vs_sm2:>+11.1f}%")
    
    print("-" * 85)
    
    for name, data in rl_results:
        vs_sm2_eff = ((data['efficiency'] / sm2['efficiency']) - 1) * 100
        vs_sm2_ret = ((data['avg_retention'] / sm2['avg_retention']) - 1) * 100
        print(f"{name:<15} {data['avg_retention']:>12.1%} {data['avg_reviews']:>10.1f} "
              f"{data['efficiency']:>12.4f} {vs_sm2_eff:>+11.1f}%")
    
    print("=" * 85)
    
    # Key findings
    print("\n🎯 KEY FINDINGS:")
    
    # Best balanced
    best = max(rl_results, key=lambda x: x[1]['avg_retention'] * x[1]['efficiency'])
    print(f"\n  BEST BALANCED: {best[0]}")
    print(f"    Retention: {best[1]['avg_retention']:.1%} "
          f"({((best[1]['avg_retention']/sm2['avg_retention'])-1)*100:+.1f}% vs SM2)")
    print(f"    Efficiency: {best[1]['efficiency']:.4f} "
          f"({((best[1]['efficiency']/sm2['efficiency'])-1)*100:+.1f}% vs SM2)")
    
    # Closest to SM2 efficiency
    closest = min(rl_results, key=lambda x: abs(x[1]['efficiency'] - sm2['efficiency']))
    if closest[1]['avg_retention'] > sm2['avg_retention']:
        print(f"\n  MATCHES SM2 EFFICIENCY: {closest[0]}")
        print(f"    Achieves {((closest[1]['avg_retention']/sm2['avg_retention'])-1)*100:+.1f}% "
              f"higher retention at similar efficiency!")
    
    print("\n" + "=" * 70)
    print("  ✅ ANALYSIS COMPLETE!")
    print("=" * 70)
    
    return rl_results, baseline_results


if __name__ == "__main__":
    results = main()
