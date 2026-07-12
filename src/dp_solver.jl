using Printf, Statistics, Distributions, Random

# =========================
# DYNAMIC PROGRAMMING SOLVER
# =========================

function bellman_backward(Pgrid, Fgrid, qgrid, agrid, p; T, n_samples)
    nq, nP, nF = length(qgrid), length(Pgrid), length(Fgrid)
    
    V     = [zeros(nq, nP, nF) for _ in 1:T+1]
    π     = [zeros(nq, nP, nF) for _ in 1:T]
    Ppred = [zeros(nq, nP, nF) for _ in 1:T]

    V[T+1] .= 0.0 # Terminal condition

    for t in T:-1:1
        for (iq,q) in enumerate(qgrid),
            (iP,P) in enumerate(Pgrid),
            (iF,F) in enumerate(Fgrid)

            bestV = -Inf
            besta = 0.0
            bestP = 0.0

            for a in agrid
                a > q && continue
                
                vals  = zeros(n_samples)
                Pnext = zeros(n_samples)

                for s in 1:n_samples
                    χ = rand(Normal(0,p.σ1))
                    ϕ = rand(Normal(0,p.σ2))
                    ε = rand(Normal(0,p.σ3))

                    Dc = χ*(p.β+1.0)
                    Df = abs(F-P) > p.h ? p.γ*(F-P) + ϕ : 0.0

                    Pn = P + p.α*(Dc + Df) - p.η*a
                    Fn = F + ε
                    qn = q - a

                    iqn = get_state_idx(clamp(qn, first(qgrid), last(qgrid)), qgrid)
                    iPn = get_state_idx(clamp(Pn, first(Pgrid), last(Pgrid)), Pgrid)
                    iFn = get_state_idx(clamp(Fn, first(Fgrid), last(Fgrid)), Fgrid)

                    vals[s] = reward(P,q,a,p) + p.δ*V[t+1][iqn,iPn,iFn]
                    Pnext[s] = Pn
                end

                v̄ = mean(vals)
                if v̄ > bestV
                    bestV = v̄
                    besta = a
                    bestP = mean(Pnext)
                end
            end

            V[t][iq,iP,iF] = bestV
            π[t][iq,iP,iF] = besta
            Ppred[t][iq,iP,iF] = bestP
        end
    end
    return V, π, Ppred
end

# =========================
# ANALYTICAL SOLUTION
# =========================

function analytical(T, p, P0)
    A = zeros(T+1)
    B = zeros(T+1)
    A[T] = -(p.ξ+p.λ)

    for t in T-1:-1:1
        A[t] = -p.λ + p.δ*A[t+1] + (p.δ^2*A[t+1]^2)/(p.ξ-p.δ*A[t+1])
        B[t] = p.δ*B[t+1] - (p.δ*A[t+1]*(P0-p.δ*B[t+1]))/(p.δ*A[t+1]-p.ξ)
    end

    q = zeros(T+1); a = zeros(T)
    q[1] = p.q0

    for t in 1:T
        a[t] = clamp(
            (P0 - p.δ*B[t+1] - 2p.δ*A[t+1]*q[t]) /
            (2*(p.ξ - p.δ*A[t+1])),
            0.0, q[t]
        )
        q[t+1] = q[t] - a[t]
    end
    return a, q[1:end-1], A, B
end