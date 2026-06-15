# RL-Driven Spaced Repetition: Ebbinghaus-DDQN Framework

## Authors
**Tarang Shah** and **Vijay Sangolgi**

## Overview
This project implements a Reinforcement Learning (RL) approach to optimize spaced repetition scheduling for learners. By leveraging a **Double Deep Q-Network (DDQN)** agent, the system dynamically schedules flashcard reviews to maximize long-term memory retention while minimizing the total number of reviews (cost). It bridges cognitive science (Ebbinghaus forgetting curves) with deep reinforcement learning.

## Datasets

This project relies on two primary data sources:
1. **Duolingo Second Language Acquisition Dataset**: We utilize the official [Duolingo Half-Life Regression (HLR) dataset](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/N8XJME) containing historical review trajectories. It is processed via our ETL pipeline (`data/dataset_loader.py`) to estimate real-world empirical parameters for the Ebbinghaus forgetting curve. Due to its large size (e.g. 1.3GB for 13M logs), the raw `.csv` files are ignored in version control.
2. **Synthetic Learner Population Dataset**: Using the parameters extracted from the Duolingo dataset, we generate large-scale synthetic datasets (`rl_core/data/population_simulator.py`) that simulate diverse learner archetypes (e.g., Fast, Average, Slow learners). These synthetic distributions form the robust training ground for our Reinforcement Learning agents.

## Key Features & Contributions
1. **Cognitive Foundation:** Models human memory decay using the exponential forgetting curve.
2. **Synthetic Learner Population:** Utilizes parameters extracted from the Duolingo Half-Life Regression (HLR) dataset.
3. **Double DQN Agent:** An RL agent trained to balance the trade-off between studying too often and studying too rarely.
4. **Multi-Model Benchmarking:** Outperforms traditional spaced repetition algorithms (SM-2, Fixed intervals, HLR).
5. **OOD Generalization:** Exhibits strong zero-shot generalization.
6. **Explainability & Transparency:** Incorporates gradient saliency and policy heatmaps.

## 🚀 Key Results
---

Evaluated against standard spaced repetition algorithms on empirical learner distributions, the DDQN achieves **state-of-the-art** scheduling efficiency completely model-free:

| Model                | Retention Rate | Learning Efficiency | Scheduling Cost (Lower is Better) |
|----------------------|---------------:|--------------------:|----------------:|
| **Double DQN (Ours)**| **45.20%**     | **0.904**           | **1.44**        |
| Fixed (3 Days)       | 38.27%         | 0.765               | 1.75            |
| SM-2 Algorithm       | 25.03%         | 0.501               | 1.89            |
| Random               | 13.72%         | 0.274               | 2.20            |

- **Retention Dominance:** Achieves up to **+80%** better retention than the industry-standard SM-2 algorithmic baseline under bounded review limits.
- **Efficiency:** The RL agent learns to optimally expand review intervals for well-known items, significantly lowering scheduling cost while aggressively prioritizing difficult concepts.
- **Statistical Significance:** The DDQN outperforms traditional baselines (SM-2, Fixed) with high statistical significance ($p < 0.01$).

### Model Capabilities Comparison

While standard algorithms rely on rigid, hardcoded equations, our RL approach thrives on adaptability. The table below illustrates why the Double DQN represents a structural leap forward:

| Algorithm            | Requires Mathematical Priors? | Dynamically Adapts to Novel Learners? | Model-Free? | Overall Practicality |
|----------------------|:---:|:---:|:---:|:---|
| **Double DQN (Ours)**| **No** 🚫 | **Yes** ✅ | **Yes** ✅ | **High** (Learns from scratch, handles noisy real-world data) |
| Half-Life Regression | Yes (Oracle) ⚠️ | No 🚫 | No 🚫 | **Low** (Requires massive historical datasets to fit parameters) |
| SM-2 Algorithm       | Yes (Rigid) ⚠️ | No 🚫 | No 🚫 | **Medium** (Static industry standard) |
| Fixed Intervals      | No 🚫 | No 🚫 | N/A | **Low** (Ignores learner feedback) |

*Note: All performance graphs (Pareto Frontier, h(t) Trajectories, Action Distributions, and Generalization Matrices) are formatted for IEEE layout and are available in the `results/` directory.*

## System Architecture

Here is a high-level overview of the data pipeline and workflow:

```mermaid
graph TD
    classDef main fill:#2b5c8f,stroke:#fff,stroke-width:2px,color:#fff,font-weight:bold;
    classDef branch fill:#e2ecf5,stroke:#2b5c8f,stroke-width:2px,color:#333;

    A[1. Raw Learner Recall Metrics]:::main --> B[2. Preprocessing and State Encoding]:::main
    B --> C[3. Hybrid Cognitive & Deep Q-Learning Encoder]:::main
    C --> D[4. Forgetting Trajectories & Q-Value Embeddings]:::main
    D --> E[5. Adaptive Interval Selector]:::main
    E --> F[6. Explainable AI Layer]:::main
    F --> G[7. Review Interval Classification]:::main
    
    G --> H[Short Spacing Interval]:::branch
    G --> I[Long Spacing Interval]:::branch
```

The framework consists of several core components:
- `rl_core/`: Contains the environment definitions (MDP) and the RL agents.
- `configs/`: Hyperparameter configurations.
- `experiments/`: Scripts for running training pipelines, ablation studies, etc.
- `results/`: Output directories for trained models, evaluation metrics, and visualization plots.
- `data/`: Processed datasets and learner profiles.

## Intended Use
This repository serves as the empirical codebase for evaluating RL-based scheduling systems against traditional algorithms. It includes all necessary scripts to reproduce the training curves, Pareto frontiers, statistical significance tests, and explainability heatmaps presented in the accompanying research paper.

## Usage & Commands

Here is the complete set of commands to run the different components of the project. Run these from the project root directory.

### Core Pipelines
- **Verify Environment:** Test the Gym Environment configuration.
  ```bash
  python launcher.py
  ```
- **Run DDQN Benchmarks:** Run the empirical baseline benchmarks, generalization testing, and policy visualization.
  ```bash
  python benchmark.py
  ```
- **Run Full IEEE Experiment Pipeline:** Run comprehensive Tabular Q-Learning vs baselines pipeline.
  ```bash
  python experiments/run_pipeline.py
  ```

### Training
Scripts to train specific RL agents under different conditions:
- **Train DDQN:** `python experiments/training/train_ddqn.py`
- **Train Standard DQN:** `python experiments/training/train_dqn.py`
- **Train for Generalization Testing:** `python experiments/training/train_generalization.py`
- **Train Multi-Item Environment:** `python experiments/training/train_multi_item.py`

### Evaluation
Scripts to evaluate pre-trained models:
- **Evaluate Models against Baselines:** `python experiments/evaluation/evaluate_models.py`
- **Evaluate OOD Generalization:** `python experiments/evaluation/evaluate_generalization.py`

### Analysis & Explainability
Scripts to generate deep insights into model scheduling decisions:
- **Run Ablation Studies:** `python experiments/analysis/run_ablation_study.py`
- **Generate Explainability Plots:** `python experiments/analysis/run_explainability.py`
- **Run Statistical Significance Tests:** `python experiments/analysis/run_statistical_tests.py`

### Optimization
- **Run Hyperparameter Search:** `python experiments/optimization/hyperparameter_search.py`

### Tests
Run the unit test suite:
- **Using pytest:** `pytest tests/`
- **Using unittest:** `python -m unittest discover tests/`

### Miscellaneous
- **Fetch Architecture Diagram:** `python fetch_mermaid.py`
