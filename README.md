\# Optimal Liquidation in Adaptive Markets via Reinforcement Learning



!\[Language](https://img.shields.io/badge/Language-Julia-9558B2.svg)

!\[Status](https://img.shields.io/badge/Status-Complete-brightgreen.svg)



\## 📌 Executive Summary

This repository investigates the \*\*Optimal Liquidation Problem\*\* within a non-stationary market environment governed by the \*\*Adaptive Market Hypothesis (AMH)\*\*. 



Unlike traditional execution models (e.g., Almgren-Chriss) that assume Geometric Brownian Motion, this project simulates a complex market microstructure driven by interacting, boundedly rational agents (trend-following Chartists and mean-reverting Fundamentalists). This interaction results in endogenous price dynamics, volatility clustering, and leptokurtic (fat-tailed) returns. 



To minimize implementation shortfall and inventory risk, two distinct control frameworks are derived and compared:

1\. \*\*Analytical Approach:\*\* A closed-form Riccati-style approximation assuming a martingale price process.

2\. \*\*Numerical \& RL Approaches:\*\* A Backward Induction Dynamic Programming (DP) solver and a custom tabular Q-Learning agent that fully adapt to the shifting state-space.



\## 🧮 Mathematical Framework

The execution problem is modeled as a Markov Decision Process (MDP) where an agent must liquidate an inventory $q\_t$ over a finite horizon $T$. 



The step reward balances the revenue from selling $a\_t$ units against a quadratic market impact penalty ($\\xi$) and an inventory holding risk penalty ($\\lambda$):

$$r(q\_t, a\_t, P\_t) = a\_t P\_t - \\xi a\_t^2 - \\lambda q\_t^2$$



The objective is to maximize the expected discounted reward, leading to the Bellman equation:

$$V\_t(q\_t, P\_t, F\_t) = \\max\_{a\_t \\in \[0, q\_t]}  \\mathbb{E}\\left\[ r(q\_t, a\_t, P\_t) + \\delta V\_{t+1}(q\_t - a\_t, P\_{t+1}, F\_{t+1}) \\right]$$

Subject to the terminal full-liquidation constraint $q\_{T+1} = 0$.



\## ⚙️ Architecture \& Tech Stack

\* \*\*Language:\*\* Julia (Optimized for high-performance numerical computing and fast JIT compilation).

\* \*\*Architecture:\*\* Modularized `src/` engine separating environment simulation, DP baseline, and RL logic.

\* \*\*RL Agent:\*\* Custom-built Tabular Q-Learning utilizing an $\\epsilon$-greedy exploration strategy with temporal difference error updates.



\## 📊 Key Findings \& Parameter Sensitivity

Through rigorous parameter sweeps ($\\xi, \\lambda, \\delta$), the project demonstrates a coherent picture of execution strategy under market frictions:

\* \*\*Market Impact ($\\xi$):\*\* Higher execution costs systematically penalize aggressive trading, forcing the agent to smooth liquidation over the time horizon (minimizing temporary impact).

\* \*\*Inventory Risk ($\\lambda$):\*\* Higher holding penalties force front-loaded execution trajectories, explicitly showing the tension between waiting for better prices vs. holding exposure.

\* \*\*Discount Factor ($\\delta$):\*\* At lower discount factors (myopic behavior), the analytical martingale approximation closely matches the numerical solutions. As $\\delta \\to 1$, the analytical solution diverges, proving the necessity of the Q-Learning and DP agents to account for stochastic intertemporal price feedback.



\## 🚀 How to Run

```bash

git clone \[https://github.com/lucaruggiero133/physics-interacting-agents.git](https://github.com/lucaruggiero133/physics-interacting-agents.git)

cd physics-interacting-agents

julia --project=.

