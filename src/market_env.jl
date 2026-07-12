using Random, Distributions, Statistics, UnPack

# ==========================================
# 1. AMH SIMULATION ENVIRONMENT (PHASE 1)
# ==========================================

mutable struct MarketState
    Dc::Array{Float64} #chartist demand
    Df::Array{Float64} #fundamentalist demand
    Dr::Array{Float64} #random demand 
end

function MarketState(hor::Int64)
    Dc = zeros(Float64, hor)
    Df = zeros(Float64, hor)
    Dr = zeros(Float64, hor)
    return MarketState(Dc, Df, Dr)
end

Base.@kwdef struct MarketParameters
    α::Float64 = 1.0
    β::Float64 = 0.04
    γ::Float64 = 0.012
    σChi::Float64 = 0.01
    σPhi::Float64 = 0.03
    σEps::Float64 = 0.002
    N::Int64 = 0
    h::Float64 = 0.1
end

function simulateMarket!(state::MarketState, hor, params::MarketParameters) 
    P = zeros(Float64, hor)
    F = zeros(Float64, hor)

    P[1] = 1.0
    P[2] = 1.05
    F[1:2] .= 1.0

    @unpack α, β, γ, σChi, σPhi, σEps, N, h = params

    for t in 2:(hor-1)
        ε = rand(Normal(0,σEps))
        F[t+1] = F[t] + ε 

        χ = rand(Normal(0,σChi)) 
        state.Dc[t] = β*(P[t]-P[t-1]) + χ 

        mispricing = F[t] - P[t]
        ϕ = rand(Normal(0,σPhi))

        if abs(mispricing) > h
            state.Df[t] = γ*mispricing + ϕ 
        else 
            state.Df[t] = 0.0 
        end

        totalDemand = state.Dc[t] + state.Df[t] + state.Dr[t] - N
        P[t+1] = P[t] + α*totalDemand 

        if P[t+1] <= 0.0
            P[t+1] = 0.01
        end
    end
    return P, F, state.Dc, state.Df
end

# ==========================================
# 2. LIQUIDATION AGENT ENVIRONMENT (PHASE 2)
# ==========================================

struct Params
    α::Float64
    β::Float64
    γ::Float64
    η::Float64
    h::Float64
    ξ::Float64
    λ::Float64
    σ1::Float64
    σ2::Float64
    σ3::Float64
    q0::Float64
    δ::Float64
end

# The common reward function for the agent
reward(P, q, a, p) = a*P - p.ξ*a^2 - p.λ*q^2

# Utility function to discretize the state space
function get_state_idx(val, grid)
    # Ensure the grid has a step size to avoid division errors
    if length(grid) <= 1
        return 1
    end
    idx = round(Int, (val - first(grid)) / step(grid)) + 1
    return clamp(idx, 1, length(grid))
end