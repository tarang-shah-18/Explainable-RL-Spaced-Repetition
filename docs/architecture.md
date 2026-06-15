# System Architecture

This spaced repetition scheduling project is structured around clean reinforcement learning principles and cognitive memory models. The codebase is organized into modular packages to isolate concerns.

## Directory Overview

- `rl_core/`
  - `agents/`: Contains reinforcement learning agent implementations (Tabular Q-learning, Double DQN).
  - `baselines/`: Core baseline schedulers (SM-2, Leitner, fixed interval, half-life regression).
  - `cognitive/`: Explicit human memory modeling components (exponential forgetting curve and learner half-life estimation).
  - `population/`: Tools for simulating synthetic learner populations and loading Duolingo parameters.
  - `env/`: Reinforcement learning environments matching Gym standards.
  - `models/`: Neural networks for deep reinforcement learning (DQN network).
  - `evaluation/`: Modules for calculating metric summaries, generating Pareto frontiers, and explainability analyses.
  - `utils/`: Common configurations, logging, and reproducibility seed utilities.

---

## Core Concept: Separation of Memory Model and Scheduling Policy

Traditional adaptive schedulers combine learner capability mapping directly with scheduling rules. In this project, we explicitly decouple:
1. **The Cognitive Memory State:** Models how individual learner memory decays based on a parameterized forgetting curve $P(\text{recall}) = e^{-\Delta t / h}$, where $h$ is updated iteratively (increased by $10\%$ on recall success, decreased by $5\%$ on recall failure).
2. **The Scheduling Policy:** Optimizes review intervals ($1, 3, 7, 14$ days) modeled as a Markov Decision Process (MDP) using Q-learning or Double DQN agents, operating on the explicit cognitive state.

```mermaid
graph TD
    A[Learner Interaction] --> B[Cognitive Memory Model]
    B -->|Half-life h & State| C[RL Gym Env State]
    C -->|Observation Space| D[Double DQN / Tabular Q Agent]
    D -->|Interval Action| E[Review Scheduler]
    E -->|Scheduled Time| A
```
This separation allows researchers to replace the memory model or the RL scheduling agent independently without affecting other components.
