# MDP Addition Algorithm

Modeling the standard middle-school addition algorithm for 4-digit positive integers as a Markov Decision Process by.
The model find out the right-to-left column-processing order without hardcoding it using value iteration and policy iteration.

Course project for an Reinforcement Learning course at Toronto Metropolitan University.

## Overview

We frame 4-digit addition as a sequential decision problem and ask whether MDP planning techniques can rediscover the standard addition procedure. The agent is never told that columns must be processed right-to-left — it learns this purely from the reward structure.

## Problem Formulation

**States:** Tuples containing
- `attempted_mask` — which columns have been processed
- `sum1, sum2, sum3, sum4` — computed digit per column
- `carry2, carry3, carry4, carry5` — carry values per column

**Actions:** `add(i, j, k)` where `i, j, k ∈ {1, 2, 3, 4}` → 64 total actions

**Transitions:** Deterministic

**Rewards:**
| Condition | Reward |
|---|---|
| Index mismatch | −1 |
| Result digit correct, right column | +1 |
| Column correct but result wrong | 0 |
| Column already processed | 0 |

## Implementation

- BFS from the initial state to discover all reachable states
- Transition and reward tables stored as NumPy arrays
- Value iteration: values initialized to 0, updated by selecting the best action until convergence
- Policy iteration: same convergence threshold of `1e-10`
- Both algorithms produce identical value functions and optimal policies

## Key Findings

- The agent always learns right-to-left column processing because each column's carry must be computed before the next column can use it. Wrong ordering → wrong carry → no +1 reward.
- Value iteration converges in 5 iterations; policy iteration in 3–4. Both yield identical optimal policies.
- The mismatch penalty shown it is not strictly necessary.

## Repo Contents

```
.
├── MDPAddition.py    # MDP construction + VI/PI implementation
├── MDPAddition.pdf   # Written report
└── README.md
```

## Running It

Requires Python 3.8+ and NumPy.

```bash
pip install numpy
python MDPAddition.py
```


