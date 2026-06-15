import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate

project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)

from rl_core.env.gym_env import SpacedRepetitionGymEnv
from rl_core.agents.double_dqn_agent import DoubleDQNAgent
from rl_core.baselines.sm2_scheduler import SM2Scheduler
from rl_core.baselines.fixed_scheduler import FixedScheduler
from rl_core.baselines.random_scheduler import RandomScheduler
from rl_core.baselines.hlr_scheduler import HLRScheduler
from rl_core.evaluation.statistical_tests import StatisticalEvaluator
from rl_core.population.population_generator import PopulationGenerator
from rl_core.cognitive.memory_model import SimulatedLearner
from rl_core.evaluator import MetricLogger

# Default Hyperparameters from Search (or reasonable defaults)
AGENT_CFG = {
    'batch_size': 64,
    'lr': 0.0008546606199521755,
    'gamma': 0.9281936115727115,
    'target_update_freq': 8
}

def train_agent_for_archetype(archetype, model_path, episodes=200):
    """Quickly trains a DDQN on a specific archetype if weights don't exist."""
    print(f"  Training DDQN on {archetype} for {episodes} episodes...")
    env = SpacedRepetitionGymEnv(max_steps=50, use_empirical_data=False)
    # Using n_observations=6 as per Uncertainty-Aware Memory Modeling upgrade
    agent = DoubleDQNAgent(n_observations=6, n_actions=9, **AGENT_CFG)
    
    for ep in range(episodes):
        env.learner = SimulatedLearner.create_archetype(ep, archetype)
        state, _ = env.reset()
        done = False
        truncated = False
        while not done and not truncated:
            action = agent.select_action(state)
            next_state, reward, done, truncated, info = env.step(action)
            agent.store_transition(state, action, reward, next_state, done or truncated)
            agent.optimize_model()
            state = next_state
            
    agent.save(model_path)
    return agent

def run_empirical_benchmark():
    print("=" * 60)
    print("1. EMPIRICAL BENCHMARK SUITE")
    print("=" * 60)
    
    # Generate empirical population from real Duolingo dataset (if available)
    profiles_path = os.path.join(project_root, 'data', 'processed', 'learner_profiles.csv')
    
    population = None
    if os.path.exists(profiles_path):
        print(f"Loading empirical distributions from {profiles_path}...")
        gen = PopulationGenerator(profiles_path)
        population = gen.generate_population(n_learners=2000)
    else:
        print("Warning: Real dataset profiles not found. Falling back to default archetypes.")

    # Environment
    env = SpacedRepetitionGymEnv(
        max_steps=50, 
        use_empirical_data=(population is not None),
        empirical_population=population
    )
    
    # DDQN Agent
    ddqn = DoubleDQNAgent(n_observations=6, n_actions=9, **AGENT_CFG)
    model_path = os.path.join(project_root, 'results', 'generalization', 'ood_ddqn_model.pth')
    
    loaded = False
    if os.path.exists(model_path):
        try:
            ddqn.load(model_path)
            loaded = True
        except Exception as e:
            print(f"Warning: Failed to load pre-trained DDQN from {model_path} ({e}). Retraining...")
            
    if not loaded:
        print("Training default agent...")
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        ddqn = train_agent_for_archetype('average', model_path, episodes=300)
        
    # Baselines
    sm2 = SM2Scheduler(env.ACTION_TO_INTERVAL)
    fixed = FixedScheduler(env.ACTION_TO_INTERVAL, fixed_action_index=2)
    random_sched = RandomScheduler(env.ACTION_TO_INTERVAL)
    hlr = HLRScheduler(env.ACTION_TO_INTERVAL, target_retention=0.90)
    
    evaluator = StatisticalEvaluator(env)
    
    # Evaluate
    print("Evaluating models on real data distribution (200 episodes each)...")
    evaluator.evaluate_scheduler("Double DQN", ddqn, num_episodes=200)
    evaluator.evaluate_scheduler("SM-2 Algorithm", sm2, num_episodes=200)
    evaluator.evaluate_scheduler("Half-Life Regression", hlr, num_episodes=200)
    evaluator.evaluate_scheduler("Fixed (3 Days)", fixed, num_episodes=200)
    evaluator.evaluate_scheduler("Random", random_sched, num_episodes=200)
    
    # Generate Stats
    out_dir = os.path.join(project_root, 'results', 'benchmark')
    os.makedirs(out_dir, exist_ok=True)
    df_stats = evaluator.run_tests_vs_baseline(target_model="Double DQN")
    df_stats.to_csv(os.path.join(out_dir, 'statistical_significance.csv'), index=False)
    
    # Model Performance Metrics Summary
    df_metrics = evaluator.generate_experiment_table()
    df_metrics_print = df_metrics.reset_index()
    df_metrics_print.columns = ['Model'] + list(df_metrics.columns)
    
    print("\nOverall Performance Summary:")
    print(tabulate(df_metrics_print, headers='keys', tablefmt='github', showindex=False))
    
    print("\nStatistical Significance (vs DDQN):")
    print(tabulate(df_stats, headers='keys', tablefmt='github', showindex=False))
    
    # Pareto Frontier Plot (Figure A)
    print("\nGenerating Figure A: Pareto Frontier Plot...")
    
    # Save table to Markdown
    with open(os.path.join(out_dir, 'benchmark_metrics.md'), 'w') as f:
        f.write("# Model Performance Metrics\n\n")
        f.write(tabulate(df_metrics_print, headers='keys', tablefmt='github', showindex=False))
    
    plt.figure(figsize=(9, 7))
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
    sns.scatterplot(data=df_metrics_print, x='Scheduling Cost', y='Retention Rate (%)', hue='Model', s=300, palette='Set1', edgecolor='k')
    
    # Annotate points
    for i, row in df_metrics_print.iterrows():
        plt.text(row['Scheduling Cost'] + 0.1, row['Retention Rate (%)'], row['Model'], fontsize=11, fontweight='bold')
        
    plt.title("Pareto Frontier: Retention vs. Review Cost", pad=20, fontweight='bold')
    plt.xlabel("Review Cost (Lower is Better)")
    plt.ylabel("Retention Rate % (Higher is Better)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'figure_A_pareto_frontier.png'), dpi=300)
    plt.close()
    
    return ddqn

def run_generalization_matrix():
    print("\n" + "=" * 60)
    print("2. GENERALIZATION MATRIX (Figure B)")
    print("=" * 60)
    
    out_dir = os.path.join(project_root, 'results', 'benchmark')
    archetypes = ['fast', 'average', 'slow']
    
    # Prepare agents trained on different archetypes
    agents = {}
    for arch in archetypes:
        model_path = os.path.join(out_dir, f'ddqn_{arch}_trained.pth')
        if not os.path.exists(model_path):
            agents[arch] = train_agent_for_archetype(arch, model_path, episodes=200)
        else:
            agents[arch] = DoubleDQNAgent(n_observations=6, n_actions=9, **AGENT_CFG)
            agents[arch].load(model_path)
            
    matrix = np.zeros((3, 3))
    env = SpacedRepetitionGymEnv(use_empirical_data=False)
    
    for i, train_arch in enumerate(archetypes):
        for j, test_arch in enumerate(archetypes):
            agent = agents[train_arch]
            logger = MetricLogger()
            for ep in range(50):
                env.learner = SimulatedLearner.create_archetype(ep, test_arch)
                state, _ = env.reset()
                done = False
                truncated = False
                while not done and not truncated:
                    if hasattr(agent, 'select_action') and 'evaluate' in agent.select_action.__code__.co_varnames:
                        action = agent.select_action(state, evaluate=True)
                    else:
                        action = agent.select_action(state)
                        
                    next_state, reward, done, truncated, info = env.step(action)
                    logger.log_step(info.get('p_before', 0.5), info.get('recalled', True), -reward if reward < 0 else 0)
                    state = next_state
            
            metrics = logger.compute_metrics()
            matrix[i, j] = metrics['Retention Rate (%)']
            
    plt.figure(figsize=(8, 6))
    sns.set_theme(context="paper", font_scale=1.4)
    ax = sns.heatmap(matrix, annot=True, fmt=".1f", cmap="YlGnBu", 
                     xticklabels=[a.capitalize() for a in archetypes], 
                     yticklabels=[a.capitalize() for a in archetypes],
                     cbar_kws={'label': 'Retention Rate (%)'})
    
    ax.set_xlabel("Test Demographic", fontweight='bold')
    ax.set_ylabel("Train Demographic", fontweight='bold')
    plt.title("OOD Generalization Matrix", pad=20, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'figure_B_generalization_matrix.png'), dpi=300)
    plt.close()
    
    print(f"Generalization matrix saved to: {out_dir}")

def run_policy_visualization(ddqn):
    print("\n" + "=" * 60)
    print("3. POLICY BEHAVIOR VISUALIZATION (Figure C)")
    print("=" * 60)
    
    out_dir = os.path.join(project_root, 'results', 'benchmark')
    env = SpacedRepetitionGymEnv(max_steps=50)
    
    # We will vary memory_strength (h_norm) and uncertainty (uncert_norm)
    # Keeping forgetting_rate, recall_prob, review_count, learner_type constant
    resolution = 50
    h_norms = np.linspace(0.0, 1.0, resolution)
    uncert_norms = np.linspace(0.0, 1.0, resolution)
    
    policy_map = np.zeros((resolution, resolution))
    
    # Base state: beta=0.5, p=0.8, reviews=0.2, type=0.5
    for i, h in enumerate(h_norms):
        for j, u in enumerate(uncert_norms):
            state = np.array([h, 0.5, 0.8, 0.2, 0.5, u], dtype=np.float32)
            # Get argmax action
            with np.testing.suppress_warnings(): # Torch warnings
                action_idx = ddqn.select_action(state, evaluate=True)
            interval = env.ACTION_TO_INTERVAL[action_idx]
            policy_map[i, j] = interval
            
    plt.figure(figsize=(8, 6))
    sns.set_theme(context="paper", font_scale=1.4)
    # Transpose to have memory on X and uncertainty on Y
    ax = sns.heatmap(policy_map.T, cmap="rocket_r",
                     xticklabels=np.round(h_norms, 1)[::10],
                     yticklabels=np.round(uncert_norms, 1)[::10])
    
    # Fix ticks
    ax.set_xticks(np.arange(0, resolution, 10))
    ax.set_yticks(np.arange(0, resolution, 10))
    
    ax.set_xlabel("Memory Strength (Normalized)", fontweight='bold')
    ax.set_ylabel("Uncertainty (Normalized)", fontweight='bold')
    ax.invert_yaxis()
    plt.title("Policy Behavior: Chosen Interval", pad=20, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'figure_C_policy_behavior.png'), dpi=300)
    plt.close()
    
    print(f"Policy visualization saved to: {out_dir}")

def main():
    ddqn = run_empirical_benchmark()
    run_generalization_matrix()
    run_policy_visualization(ddqn)
    
    print("\n[Benchmark Suite Complete]")
    print(f"All outputs saved to: {os.path.join(project_root, 'results', 'benchmark')}")

if __name__ == "__main__":
    main()
