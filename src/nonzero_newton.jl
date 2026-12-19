# Newton's method for approximate solutions with m>=1 in floating-point
# arithmetic. Nothing in this file is used as proof evidence.
isdefined(@__MODULE__, :nonzero_linear_matrix) || include("newton_toy_problem.jl")
isdefined(@__MODULE__, :NONZERO_SEED) || include("nonzero_seed.jl")

# Candidate-only kernel: one eigensystem per (m,N), followed by dense Newton
# algebra. The CAP independently encloses F and DF using cap_mmt afterwards.
function nonzero_candidate_kernel(N::Int, m::Int)
    eigpair = eigen(Amat(2*N, 0, 2*m))
    M = disk_iMMT_mat(2*N, 0, m, eigpair)[:, 1:N+1]
    B = disk_MMT_mat(2*N, 0, 2*m, eigpair)
    nonlinear = nonzero_linear_matrix(2*N, m)[1:N+1, :] * B
    return (; M, nonlinear)
end

function nonzero_refine_candidate(initial, m::Int; iterations::Int=40)
    U = Float64.(initial)
    N = length(U)-1
    kernel = nonzero_candidate_kernel(N, m)
    residual(V) = V + kernel.nonlinear * (kernel.M * V).^2
    best = copy(U)
    best_norm = norm(residual(U), 1)
    for iteration in 1:iterations
        values = kernel.M * U
        F = U + kernel.nonlinear * values.^2
        DF = Matrix{Float64}(I, N+1, N+1) +
             kernel.nonlinear * (Diagonal(2 .* values) * kernel.M)
        step = DF \ F
        all(isfinite, step) || error("Nonfinite Newton correction for m=$m")
        # A fixed backtracking sequence makes the candidate search reproducible.
        trial = U-step
        trial_norm = norm(residual(trial), 1)
        for damping in 1:12
            trial_norm <= norm(F, 1) && break
            trial = U-ldexp(1.0, -damping)*step
            trial_norm = norm(residual(trial), 1)
        end
        if trial_norm < best_norm
            best, best_norm = copy(trial), trial_norm
        end
        all(isfinite, trial) || error("Nonfinite Newton candidate for m=$m")
        unchanged = trial == U
        U = trial
        unchanged && break
        norm(step, 1) <= 8eps(Float64)*max(1.0, norm(U, 1)) && break
    end
    norm(best, 1) > 1e-3 || error("Continuation reached the zero branch for m=$m")
    best_norm <= 1e-8*max(1.0, norm(best, 1)) ||
        error("Candidate Newton residual is too large for m=$m: $best_norm")
    return (; center=best, numerical_residual=best_norm)
end

"""
Approximate solutions for the given modes, computed by continuation in m from
the rounded initial guess at m=20. The result is a Dict from m to the
coefficients.
"""
function nonzero_approximate_solutions(modes=(1, 2, 5, 20))
    solutions = Dict{Int,Vector{Float64}}()
    U, previous_mode = copy(NONZERO_SEED), 20
    for m in 20:-1:minimum(modes)
        U = nonzero_refine_candidate(U * (m / previous_mode)^2, m).center
        previous_mode = m
        m in modes && (solutions[m] = nonzero_refine_candidate(U, m).center)
    end
    return solutions
end
