import os
import sys
import optuna
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

from rl_core.env.gym_env import SpacedRepetitionGymEnv
from rl_core.agents.double_dqn_agent import DoubleDQNAgent

def objective(trial):
    # Hyperparameters to search
    lr = trial.suggest_float('lr', 1e-5, 1e-3, log=True)
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
    gamma = trial.suggest_float('gamma', 0.90, 0.999)
    target_update_freq = trial.suggest_int('target_update_freq', 5, 50)
    
    # Environment
    env = SpacedRepetitionGymEnv(max_steps=50)
    
    # Agent
    # We now have 6 observations due to Uncertainty-Aware Memory Modeling
    agent = DoubleDQNAgent(
        n_observations=6, 
        n_actions=9, 
        batch_size=batch_size, 
        lr=lr,
        gamma=gamma,
        target_update_freq=target_update_freq
    )
    
    # Training Loop
    n_episodes = 100 # Shortened for search efficiency
    
    retention_rates = []
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        done = False
        truncated = False
        
        correct_recalls = 0
        total_steps = 0
        
        while not done and not truncated:
            action = agent.select_action(state)
            next_state, reward, done, truncated, info = env.step(action)
            
            agent.store_transition(state, action, reward, next_state, done or truncated)
            agent.optimize_model()
            
            if info.get('recalled', False):
                correct_recalls += 1
            total_steps += 1
            
            state = next_state
            
        retention = correct_recalls / max(1, total_steps)
        retention_rates.append(retention)
        
        # Report intermediate value
        trial.report(np.mean(retention_rates[-10:]), episode)
        
        # Handle pruning based on the intermediate value
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
            
    return np.mean(retention_rates[-20:])

def main():
    print("=" * 60)
    print("HYPERPARAMETER SEARCH (OPTUNA)")
    print("=" * 60)
    
    out_dir = os.path.join(project_root, 'results', 'hyperparameters')
    os.makedirs(out_dir, exist_ok=True)
    
    study_name = 'ddqn_hyperparameters'
    storage_name = f"sqlite:///{os.path.join(out_dir, 'optuna_study.db')}"
    
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_name,
        direction='maximize',
        load_if_exists=True
    )
    
    print(f"Starting optimization (saving to {storage_name})...")
    study.optimize(objective, n_trials=20) # 20 trials as a fast default
    
    print("\n[Optimization Completed]")
    print(f"Number of finished trials: {len(study.trials)}")
    
    print("\nBest trial:")
    trial = study.best_trial
    
    print(f"  Value: {trial.value}")
    print("  Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")
        
    # Save best params to a file for reproducibility
    best_params_path = os.path.join(out_dir, 'best_params.txt')
    with open(best_params_path, 'w') as f:
        f.write(f"Best Value: {trial.value}\n")
        for key, value in trial.params.items():
            f.write(f"{key}: {value}\n")
            
    print(f"\nBest hyperparameters saved to: {best_params_path}")

if __name__ == "__main__":
    main()
