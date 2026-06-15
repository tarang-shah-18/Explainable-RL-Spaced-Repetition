import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

from rl_core.env.gym_env import SpacedRepetitionGymEnv
from rl_core.baselines.random_scheduler import RandomScheduler
from rl_core.baselines.fixed_scheduler import FixedScheduler
from rl_core.baselines.sm2_scheduler import SM2Scheduler
from rl_core.evaluator import Evaluator

def main():
    print("=" * 60)
    print("BASELINE EVALUATION EXPERIMENT")
    print("=" * 60)
    
    # Standard Action Space: [1, 2, 3, 5, 7, 10, 15, 21, 30]
    action_space = [1, 2, 3, 5, 7, 10, 15, 21, 30]
    
    # Initialize the Gymnasium Environment
    # We will just run it with default synthetic parameters for the baseline test
    env = SpacedRepetitionGymEnv()
    
    evaluator = Evaluator(env)
    
    # 1. Random Scheduler
    print("Evaluating Random Scheduler...")
    random_agent = RandomScheduler(action_space)
    evaluator.evaluate_scheduler("Random Baseline", random_agent, num_episodes=50)
    
    # 2. Fixed Scheduler (Always picks index 2 -> 3 days)
    print("Evaluating Fixed Interval Scheduler (3 Days)...")
    fixed_agent = FixedScheduler(action_space, fixed_action_index=2)
    evaluator.evaluate_scheduler("Fixed Baseline", fixed_agent, num_episodes=50)
    
    # 3. SuperMemo-2 (SM-2) Scheduler
    print("Evaluating SuperMemo-2 (SM-2)...")
    sm2_agent = SM2Scheduler(action_space)
    evaluator.evaluate_scheduler("SM-2 Algorithm", sm2_agent, num_episodes=50)
    
    # Generate the experiment tables
    output_dir = os.path.join(project_root, "results", "evaluation")
    evaluator.generate_experiment_table(output_dir)

if __name__ == "__main__":
    main()
