# Reproducibility Framework

To satisfy rigorous academic peer-review standards, this project implements a strict reproducibility framework controlled by configuration files and random seeding wrappers.

## Seeding Controls

All random processes (simulating learner populations, drawing archetype traits, epsilon-greedy decay, and neural network weight initializations) are seeded globally.

The `ExperimentTracker` initializes random seeds for:
- Python standard `random`
- NumPy `np.random`
- PyTorch `torch.manual_seed` (where applicable)

The seed value is defined globally in [configs/default.yaml](file:///d:/Users/Chavan/Desktop/rl_spaced_repetetion/configs/default.yaml) under:
```yaml
global:
  seed: 42
```

---

## Experiment Tracker (`rl_core/utils/reproducibility.py`)

Every experiment run is assigned a timestamped, unique experiment ID (e.g. `ieee_baseline_20260609_104347`). The tracker automatically performs:
1. **Directory Creation:** Creates a versioned results directory under `results/`.
2. **Config Snapshotting:** Copies the exact active configuration `default.yaml` or `ddqn.yaml` to the results directory to verify what parameters produced the outputs.
3. **Execution Logging:** Records standard stdout and debug messages to `logs/tensorboard/` or `logs/<exp_id>.log`.

This ensures that any figure, table, or model checkpoint can be directly linked back to its exact generating code and configuration.
