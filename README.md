# Optimal Liquidation in Adaptive Markets

Course project for *Physics of Interacting Agents* (Politecnico di Torino, 2025–26), written in Julia with E. Milione.

## The problem

A trader must sell an inventory $q_t$ within a finite horizon $T$. The market is not a geometric Brownian motion: prices come from an agent-based model of trend-following chartists and mean-reverting fundamentalists, in the spirit of the Adaptive Market Hypothesis. Their interaction produces fat-tailed returns and volatility clustering.

The liquidation is a Markov decision process. Selling $a_t$ units at price $P_t$ earns revenue but pays a quadratic market impact $\xi$, and holding inventory costs $\lambda$:

$$r(q_t, a_t, P_t) = a_t P_t - \xi a_t^2 - \lambda q_t^2 ,$$

and the value function obeys the Bellman equation

$$V_t(q_t, P_t, F_t) = \max_{a_t \in [0, q_t]} \mathbb{E}\left[ r(q_t, a_t, P_t) + \delta V_{t+1}(q_t - a_t, P_{t+1}, F_{t+1}) \right],$$

where $F_t$ is the fundamental value and $\delta$ the discount factor. The trader is meant to sell everything by the end, $q_{T+1} = 0$, but the code does not impose this as a hard constraint: the terminal value is zero whatever inventory remains, and the inventory penalty $\lambda$ is what pushes the selling.

## Three solutions

1. A closed-form approximation that treats the price as a martingale.
2. Backward-induction dynamic programming on a discretised $(q, P, F)$ grid.
3. Tabular Q-learning with $\epsilon$-greedy exploration.

## What the parameter sweeps show

- A larger impact cost $\xi$ spreads the selling over the horizon.
- A larger inventory penalty $\lambda$ moves the selling to the start.
- For small $\delta$ the closed-form approximation agrees with the numerical solutions; as $\delta \to 1$ it departs from them, because it treats the price as a martingale and ignores its dynamics. In the runs shown the permanent impact is zero ($\eta = 0$), so selling does not move future prices.

## Repository

- `src/market_env.jl` — the agent-based market
- `src/dp_solver.jl` — dynamic programming
- `src/q_learning.jl` — Q-learning
- `notebooks/optimal_liquidation_analysis.ipynb` — experiments and figures

## Running it

Julia 1.9 or later, with these packages:

```julia
using Pkg
Pkg.add(["Distributions", "StatsBase", "UnPack", "Plots", "IJulia"])
```

then open the notebook:

```bash
git clone https://github.com/lucaruggiero133/physics-interacting-agents.git
cd physics-interacting-agents
julia -e 'using IJulia; notebook(dir=pwd())'
```
