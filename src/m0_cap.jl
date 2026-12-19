# Radial Neumann CAP in the Legendre coefficient algebra l1.
# This file defines the proof procedure; including it does not run a computation.
# The formulation and the finite/tail bounds are given in Section 4 of the paper.
using IntervalArithmetic, LinearAlgebra
if !isdefined(@__MODULE__, :cap_mmt)
    include("cap_common.jl")
end

"""
    m0_K(output_degree, input_degree, unit)

Finite rectangle of the mean-zero Neumann inverse K in Q_n(r)=P_n(2r^2-1).
K Q_0=0, Delta K=I-P, P K=0.  Each column satisfies the Neumann condition.
The Q_0 term of K Q_1 is omitted to select the mean-zero inverse.
For every n>=1, sum_l 2l(l+1)|K[l,n]|=1/2.  Thus the radial derivative
series of Kf converges uniformly for f in l1, and its boundary trace is zero.
Use unit=interval(1) for the proof; unit=1.0 is for candidate generation only.
"""
function m0_K(output_degree::Integer, input_degree::Integer, unit)
    output_degree >= 0 && input_degree >= 0 || throw(ArgumentError("negative degree"))
    K = fill(zero(unit), output_degree + 1, input_degree + 1)
    two, four = 2 * unit, 4 * unit
    for n in 1:input_degree
        nn = n * unit
        if n + 1 <= output_degree
            K[n + 2, n + 1] = unit / (four * (two * nn + unit) * (two * nn + two))
        end
        if n <= output_degree
            K[n + 1, n + 1] = -unit / (two * (two * nn) * (two * nn + two))
        end
        if n >= 2 && n - 1 <= output_degree
            K[n, n + 1] = unit / (four * (two * nn) * (two * nn + unit))
        end
    end
    return K
end

# B=P+R^2 K.  Its finite output has no input columns above N+1.
function m0_B(output_degree, input_degree, R2, unit)
    B = R2 .* m0_K(output_degree, input_degree, unit)
    B[1, 1] += unit
    return B
end

"""Outward-rounded bound for ||pi_tail K||_1, with modes 0:N finite."""
function m0_K_tail_bound(N::Integer)
    N >= 1 || throw(ArgumentError("the tail estimate requires N >= 1"))
    return interval(1) / (interval(2) * (interval(N) + interval(1)))^2
end

# The largest tail input reaching finite output in D F(U) is J=3N+1.
# For a coefficient s<=N+1 of U^2 Q_j, the Gauss integrand has degree
# <=2N+J+(N+1)=6N+2.  J+1 Gauss points integrate through degree 2J+1=6N+3.
# Only these low coefficients are extracted: the high product coefficients
# would alias on this grid and must not be used as a full multiplication map.
function m0_low_derivative(U, R2, M, B)
    N, J = length(U) - 1, size(M, 2) - 1
    J == 3N + 1 || throw(DimensionMismatch("expected Gauss degree 3N+1"))
    unit = one(U[1])
    values = M[:, 1:N+1] * U
    multiplication_low = B[1:N+2, :] * (Diagonal(3 * unit .* values.^2) * M)
    DF = R2 .* m0_K(N, J, unit) - m0_B(N, N+1, R2, unit) * multiplication_low
    for j in 1:N+1
        DF[j, j] += unit
    end
    return DF
end

# The cube has degree 3N; application of K adds one.  This returns every
# nonzero residual coefficient, including the first and last tail modes.
function m0_full_residual(U, R2, M, B)
    N = length(U) - 1
    unit = one(U[1])
    values = M[:, 1:N+1] * U
    cube = B[1:3N+1, :] * values.^3
    F = R2 .* (m0_K(3N+1, N, unit) * U) - m0_B(3N+1, 3N, R2, unit) * cube
    F[1:N+1] += U
    return F
end

"""
Read the coefficients of an arbitrary Float64 initial guess from a text file.
"""
function m0_read_candidate(path::AbstractString)
    U = Float64[]
    for line in eachline(path)
        match_coefficient = match(r"^\s*U_0\[(\d+)\]\s*=\s*(\S+)\s*$", line)
        isnothing(match_coefficient) && continue
        index = parse(Int, match_coefficient.captures[1])
        index == length(U) || error("Candidate coefficients must be consecutive from index zero")
        value = parse(Float64, match_coefficient.captures[2])
        isfinite(value) || error("Candidate contains a nonfinite coefficient")
        push!(U, value)
    end
    length(U) >= 2 || error("Candidate file contains fewer than two coefficients")
    return U
end

# This deterministic floating-point refinement is not a certificate.
# In particular, every returned candidate is reevaluated by verify_m0_cap.
function m0_refine_candidate(U_initial, R, M, B; iterations=15)
    U = Float64.(U_initial)
    Mf, Bf, R2 = mid.(M), mid.(B), Float64(R)^2
    N = length(U) - 1
    for _ in 1:iterations
        F = m0_full_residual(U, R2, Mf, Bf)[1:N+1]
        DF = m0_low_derivative(U, R2, Mf, Bf)[:, 1:N+1]
        correction = DF \ F
        updated = U - correction
        all(isfinite, updated) || error("Candidate refinement produced a nonfinite coefficient")
        updated == U && return U
        U = updated
        norm(correction, 1) <= 8eps(Float64) * max(1.0, norm(U, 1)) && break
    end
    return U
end

"""
    verify_m0_cap(U_center, R; bits=256, radii=nothing)

Evaluate the infinite-dimensional bounds for F(u)=u+R^2 K u-(P+R^2 K)u^3,
with A=A_N direct-sum I_tail.  A finite Float64 inverse is a freely chosen
preconditioner; all residual, derivative and tail estimates use intervals.
No saved matrix or verification flag is trusted.
"""
function verify_m0_cap(U_center::AbstractVector{<:AbstractFloat}, R::Real;
                       bits=256, radii=nothing)
    all(isfinite, U_center) || throw(ArgumentError("nonfinite center"))
    isfinite(R) && R > 0 || throw(ArgumentError("R must be finite and positive"))
    N = length(U_center) - 1
    N >= 1 || throw(ArgumentError("N must be at least one"))
    J = 3N + 1
    MMT = cap_mmt(J, 0, 0, 0, 0; bits=bits)
    U = interval.(Float64.(U_center))
    R2 = interval(R)^2
    DF_low = m0_low_derivative(U, R2, MMT.M, MMT.B)
    A_N = interval.(inv(mid.(DF_low[:, 1:N+1])))
    F = m0_full_residual(U, R2, MMT.M, MMT.B)

    Y0 = cap_norm1(A_N * F[1:N+1]) + cap_norm1(F[N+2:end])
    identity_N = interval.(Matrix{Float64}(I, N+1, N+1))
    Z1_finite = cap_opnorm1(identity_N - A_N * DF_low[:, 1:N+1])
    # This independent check certifies that the finite A_N, hence A, is
    # injective.  The tail part of A is exactly the identity.
    sup(Z1_finite) < 1 || error("Finite preconditioner injectivity was not certified")
    Z1_cross = cap_opnorm1(A_N * DF_low[:, N+2:J+1])
    U_norm = cap_norm1(U)
    K_tail = m0_K_tail_bound(N)
    # Both finite-input/tail-output and tail-input/tail-output columns are
    # covered by this bound on pi_tail (H-3 B M(U^2)).
    Z1_tail = R2 * K_tail * (interval(1) + interval(3) * U_norm^2)
    Z1 = interval(max(sup(Z1_finite), sup(Z1_cross))) + Z1_tail

    # The finite-output block includes every input through N+1.  All other
    # input columns, and all tail outputs, are covered by R^2 ||pi_tail K||.
    AB_norm = cap_opnorm1(A_N * m0_B(N, N+1, R2, interval(1))) + R2 * K_tail
    # These are bounds on the derivative difference, with coefficients 6,3.
    # The theorem uses q(r)=Z1+Z2*r+Z3*r^2 and p(r)=Y0+(q(r)-1)*r.
    Z2 = interval(6) * U_norm * AB_norm
    Z3 = interval(3) * AB_norm
    bounds = (; Y0, Z0=Z1_finite, Z1, Z2, Z3,
                Z1_cross, Z1_tail, AB_norm, K_tail)
    diagnostics = (; Z1_finite, Z1_cross, Z1_tail, AB_norm, K_tail,
                    residual_degree=3N+1, last_tail_input=J, gauss_degree=J)
    gate = cap_radii(Y0, Z1, Z2, Z3; radii=radii)
    # A nonconstant coefficient must remain nonzero throughout the ball.
    nonconstant = gate.verified && inf(cap_norm1(U[2:end])) > gate.radius
    return (; center=Float64.(U_center), A_N, bounds, diagnostics, gate, nonconstant)
end

"""Approximate radial solution, computed from the initial guess in data/."""
function m0_approximate_solution(R=4; candidate_path=joinpath(@__DIR__, "..", "data", "m0_seed.txt"))
    seed = m0_read_candidate(candidate_path)
    MMT = cap_mmt(3 * (length(seed) - 1) + 1, 0, 0, 0, 0)
    return m0_refine_candidate(seed, R, MMT.M, MMT.B)
end

"""
Verify the radial problem for a given center and write a certificate. An error
is raised if the conditions or the nonconstancy of the solution fail.
"""
function run_m0_cap(center, R, output_path; bits=256)
    result = verify_m0_cap(center, R; bits=bits)
    result.gate.verified || error("The interval radii conditions failed; no certificate was written")
    result.nonconstant || error("Nonconstancy was not verified; no certificate was written")
    N = length(center) - 1
    metadata = (; problem="radial Allen--Cahn Neumann problem", m=0, N, R=Float64(R), bits,
        formulation="F(u)=u+R^2*K*u-(P+R^2*K)*u^3; A=A_N direct-sum I_tail",
        nonconstant=true, residual_degree=3N+1, last_tail_input=3N+1)
    cap_write_certificate(output_path, metadata, result.center, result.bounds, result.gate;
                          preconditioner=result.A_N)
    return result
end
