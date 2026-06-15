# RL-Driven Spaced Repetition: Ebbinghaus-DDQN Framework

## Overview
This project implements a Reinforcement Learning (RL) approach to optimize spaced repetition scheduling for learners. By leveraging a **Double Deep Q-Network (DDQN)** agent, the system dynamically schedules flashcard reviews to maximize long-term memory retention while minimizing the total number of reviews (cost). It bridges cognitive science (Ebbinghaus forgetting curves) with deep reinforcement learning.

## Key Features & Contributions
1. **Cognitive Foundation:** Models human memory decay using the exponential forgetting curve $P(\text{recall}) = e^{-\Delta t / h}$, where half-life $h$ evolves based on review outcomes.
2. **Synthetic Learner Population:** Utilizes parameters extracted from the Duolingo Half-Life Regression (HLR) dataset to simulate distinct learner archetypes (Fast, Average, Slow).
3. **Double DQN Agent:** An RL agent trained to balance the trade-off between studying too often (high cost) and studying too rarely (high forgetting).
4. **Multi-Model Benchmarking:** Outperforms traditional spaced repetition algorithms (SM-2, Fixed intervals, HLR) by achieving the optimal Pareto frontier for retention vs. cost.
5. **OOD Generalization:** Exhibits strong zero-shot generalization when tested on Out-Of-Distribution (OOD) learner archetypes without fine-tuning.
6. **Explainability & Transparency:** Incorporates gradient saliency and policy heatmaps to ensure the neural network's scheduling decisions are interpretable and align with cognitive science spacing effects.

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
- `rl_core/`: Contains the environment definitions (MDP) and the RL agents (Double DQN).
- `configs/`: Hyperparameter configurations for the neural networks and training pipelines.
- `experiments/`: Scripts for running training pipelines, ablation studies, multi-item benchmarks, and explainability analysis.
- `results/`: Output directories for trained models (`.pth`), evaluation metrics, and visualization plots.
- `data/`: Processed datasets and learner profiles.

## Performance Highlights
- **Dominance:** DDQN achieves up to **+167%** better retention than SM-2 and **+253%** over Fixed interval baselines under strict review constraints.
- **Efficiency:** The agent learns to allocate more frequent reviews to difficult items (or slower learners) while drastically expanding the review intervals for well-known items.
- **Explainability:** Ablation and saliency analyses confirm that "Review Count" and "Memory Strength" are the primary drivers of the agent's policy, proving the model is not a black box but a cognitively sound scheduler.

## Intended Use
This repository serves as the empirical codebase for evaluating RL-based scheduling systems against traditional algorithms. It includes all necessary scripts to reproduce the training curves, Pareto frontiers, statistical significance tests, and explainability heatmaps presented in the accompanying research paper.
