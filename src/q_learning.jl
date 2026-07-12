using Printf, Random, Distributions

# =========================
# Q-LEARNING AGENT
# =========================

function train_q_learning(p, q_grid, P_grid, F_grid, a_grid; n_episodes=1000000, α=0.01, γ_disc=p.δ, ε_start=0.99, ε_end=0.1, decay=0.99999)

    n_q, n_P, n_F, n_a = length(q_grid), length(P_grid), length(F_grid), length(a_grid)
    Q = zeros(n_q, n_P, n_F, n_a) 
    
    # Pre-compute boundaries
    q_lims = (first(q_grid), last(q_grid))
    P_lims = (first(P_grid), last(P_grid))
    F_lims = (first(F_grid), last(F_grid))

    @printf("Training Q-Learning Agent (%d episodes)...\n", n_episodes)

    for ep in 1:n_episodes

        ε = max(ε_end, ε_start * decay^ep) 
        q_val, P_val, F_val = p.q0, 1.0, 1.0

        for t in 1:20
            if q_val <= 1e-4; break; end 

            # 1. Map State to Index
            iq = get_state_idx(q_val, q_grid)
            iP = get_state_idx(P_val, P_grid)
            iF = get_state_idx(F_val, F_grid)

            # 2. Select Action (Epsilon-Greedy)
            if rand() < ε
                ia = rand(1:n_a)
            else
                ia = argmax(Q[iq, iP, iF, :])
            end

            action_attempt = a_grid[ia]
            u_exec = min(action_attempt, q_val)

            χ = rand(Normal(0, p.σ1))
            ϕ = rand(Normal(0, p.σ2))
            
            Dc = χ * (p.β + 1.0) 
            Df = abs(F_val - P_val) > p.h ? p.γ * (F_val - P_val) + ϕ : 0.0

            P_next = P_val + p.α * (Dc + Df) - p.η * u_exec
            F_next = F_val + rand(Normal(0, p.σ3))
            q_next = q_val - u_exec

            iq_next = get_state_idx(clamp(q_next, q_lims...), q_grid)
            iP_next = get_state_idx(clamp(P_next, P_lims...), P_grid)
            iF_next = get_state_idx(clamp(F_next, F_lims...), F_grid)

            r = reward(P_val, q_val, u_exec, p)
            best_next_Q = maximum(Q[iq_next, iP_next, iF_next, :])
            
            Q[iq, iP, iF, ia] += α * (r + γ_disc * best_next_Q - Q[iq, iP, iF, ia])
            
            q_val, P_val, F_val = q_next, P_next, F_next
        end
    end
    return Q
end
