# Experiments & Pipelines

This folder contains scripts for training RL agents, evaluating benchmarks, searching hyperparameters, performing ablation studies, and estimating cognitive parameters.

## Directory Structure

```
experiments/
├── training/
│   ├── train_dqn.py               # Standard tabular/deep Q-learning training setup
│   ├── train_ddqn.py              # Double DQN training pipeline with tensorboard logging
│   ├── train_multi_item.py        # Multi-item deck training (budget constraints)
│   └── train_generalization.py    # Demographic-specific model training
│
├── evaluation/
│   ├── evaluate_models.py         # Models benchmark comparison
│   └── evaluate_generalization.py # Out-Of-Distribution generalization validation
│
├── analysis/
│   ├── run_ablation_study.py      # Study removing state features (e.g. uncertainty)
│   ├── run_explainability.py      # Explainability via SHAP/LIME or Q-table policy checks
│   └── run_statistical_tests.py   # Statistical significance tests (paired t-tests)
│
├── data/
│   ├── estimate_parameters.py     # Fits forgetting curves to Duolingo/synthetic data
│   └── validate_population.py     # Validates generated demographic traits
│
├── optimization/
│   └── hyperparameter_search.py   # Optuna-based search for DDQN hyperparameters
│
└── run_pipeline.py                # Main workflow script to execute tabular benchmarks
```

---

## Core Experiments Execution

### 1. Main Tabular Q-learning Simulation Benchmark
Runs a 30-day comparative scheduling simulation for a cohort of learners:
```bash
python experiments/run_pipeline.py
```
Outputs are written to `results/paper_figures/` and `results/experiments/generalization/`.

### 2. Double DQN Training Pipeline
Trains a Double DQN agent with automated evaluation and checkpointing:
```bash
python experiments/training/train_ddqn.py
```
Logs are saved to `logs/` (including TensorBoard events) and best model weights save to `results/models/best_ddqn_model.pth`.

### 3. Hyperparameter Search
Finds optimal architectures and learning configurations for DQN networks:
```bash
python experiments/optimization/hyperparameter_search.py
```
Outputs are stored in `results/experiments/ddqn/hyperparameters/`.
