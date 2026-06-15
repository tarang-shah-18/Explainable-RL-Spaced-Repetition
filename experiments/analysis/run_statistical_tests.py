import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

from rl_core.env.gym_env import SpacedRepetitionGymEnv
from rl_core.agents.double_dqn_agent import DoubleDQNAgent
from rl_core.baselines.sm2_scheduler import SM2Scheduler
from rl_core.baselines.fixed_scheduler import FixedScheduler
from rl_core.baselines.random_scheduler import RandomScheduler
from rl_core.evaluation.statistical_tests import StatisticalEvaluator

def main():
    print("=" * 60)
    print("STATISTICAL SIGNIFICANCE TESTING")
    print("=" * 60)
    
    RESULTS_DIR = os.path.join(project_root, 'results', 'statistics')
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # 1. Setup Environment
    env = SpacedRepetitionGymEnv(max_steps=50)
    
    # 2. Setup Schedulers
    # Note: Using random initialization of DDQN here if no weights exist. 
    # For a true experiment we load the trained weights.
    agent_cfg = {'batch_size': 64, 'lr': 1e-4}
    ddqn = DoubleDQNAgent(n_observations=6, n_actions=9, **agent_cfg)
    
    model_path = os.path.join(project_root, 'results', 'generalization', 'ood_ddqn_model.pth')
    if os.path.exists(model_path):
        try:
            ddqn.load(model_path)
        except Exception as e:
            print(f"Warning: Failed to load trained weights from {model_path} ({e}). Using untrained DDQN.")
    else:
        print(f"Warning: Could not find trained weights at {model_path}. Using untrained DDQN.")
        
    sm2 = SM2Scheduler(env.ACTION_TO_INTERVAL)
    fixed = FixedScheduler(env.ACTION_TO_INTERVAL, fixed_action_index=2)
    random_sched = RandomScheduler(env.ACTION_TO_INTERVAL)
    
    evaluator = StatisticalEvaluator(env)
    
    NUM_EPISODES = 200
    
    print(f">> Evaluating Double DQN ({NUM_EPISODES} episodes)...")
    evaluator.evaluate_scheduler("Double DQN", ddqn, num_episodes=NUM_EPISODES)
    
    print(f">> Evaluating SM-2 ({NUM_EPISODES} episodes)...")
    evaluator.evaluate_scheduler("SM-2 Algorithm", sm2, num_episodes=NUM_EPISODES)
    
    print(f">> Evaluating Fixed (3 Days) ({NUM_EPISODES} episodes)...")
    evaluator.evaluate_scheduler("Fixed (3 Days)", fixed, num_episodes=NUM_EPISODES)
    
    print(f">> Evaluating Random ({NUM_EPISODES} episodes)...")
    evaluator.evaluate_scheduler("Random", random_sched, num_episodes=NUM_EPISODES)
    
    # 3. Compute Statistics and Summary
    print("\nComputing overall performance metrics and significance tests (T-Tests, Mann-Whitney U, Cohen's d)...")
    df_summary = evaluator.generate_experiment_table()
    df_stats = evaluator.run_tests_vs_baseline(target_model="Double DQN")
    
    # 4. Save Results
    csv_path = os.path.join(RESULTS_DIR, "statistical_significance.csv")
    md_path = os.path.join(RESULTS_DIR, "statistical_significance.md")
    summary_path = os.path.join(RESULTS_DIR, "overall_performance.csv")
    
    df_stats.to_csv(csv_path, index=False)
    df_summary.to_csv(summary_path)
    
    with open(md_path, 'w') as f:
        f.write("# Performance & Statistical Significance Analysis\n\n")
        f.write("## Overall Performance Summary\n\n")
        f.write(df_summary.to_string())
        f.write("\n\n## Pairwise Significance Tests (Target: Double DQN)\n\n")
        f.write(df_stats.to_string(index=False))
        f.write("\n\n*Significance Levels: ns (not sig), * (p<0.05), ** (p<0.01), *** (p<0.001)*\n")
        
    print("\n[1. Overall Performance Summary]")
    print(df_summary.to_string())
    print("\n[2. Statistical Significance vs Double DQN]")
    print(df_stats.to_string(index=False))
    print(f"\nSaved tables to: {RESULTS_DIR}/")

if __name__ == "__main__":
    main()
