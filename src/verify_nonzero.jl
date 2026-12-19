# Verification entry point for the nonzero-mode equation.
# Loading this file performs no candidate search and no CAP computation.
isdefined(@__MODULE__, :interval_nonzero_df_finite) || include("newton_toy_problem.jl")
using DelimitedFiles

"""
    verify_nonzero(coeff, m; bits=256, radii=nothing, evidence_path=nothing)

Verify a supplied finite Float64 center for m>=1. All nonlinear transforms,
operator norms, and the final radii-polynomial evaluation use enclosures.
A floating-point inverse selects A_N only; its finite defect is then bounded
rigorously. A certificate is written only after the interval radius test,
invertibility of A_N, and nontriviality of the enclosed zero all pass.

`radii` supplies trial radii, not claimed bounds. With `radii=nothing`, the
common helper proposes trial radii and applies the same rigorous gate.
This function does not locate a numerical center or claim that old tables
have been reproduced. It returns failed verification attempts with status
`unverified`, and never labels them as proof results.
"""
function verify_nonzero(coeff::AbstractVector{<:Real}, m::Int;
                        bits::Int=256, radii=nothing, evidence_path=nothing)
    m >= 1 || throw(ArgumentError("m must be a positive integer"))
    bits >= 256 || throw(ArgumentError("use at least 256 bits for MMT enclosures"))
    length(coeff) >= 2 || throw(ArgumentError("the center must have degree N>=1"))
    any(x -> x isa Interval, coeff) &&
        throw(ArgumentError("supply a point center, not intervals with uncertain coefficients"))
    U = Float64.(coeff) # These stored binary coefficients define the exact center.
    all(isfinite, U) || throw(ArgumentError("the center must be finite"))
    iU = interval.(U)
    N = length(U)-1
    J = 2*N+m+1
    iI = interval.(Matrix{Float64}(I, N+1, N+1))

    # All columns 0:J are evaluated; columns j>J have zero finite output.
    derivative = interval_nonzero_df_finite(iU, m; input_degree=J, bits=bits)
    DF_N = iI + derivative[:, 1:N+1]
    A_N = interval.(inv(mid.(DF_N)))
    finite_residual, tail_residual = interval_newton_f(iU, m; bits=bits)
    Y0_finite = cap_norm1(A_N * finite_residual)
    Y0_tail = cap_norm1(tail_residual)
    Y0 = Y0_finite + Y0_tail

    Z0 = cap_opnorm1(iI - A_N * DF_N)
    Z1_cross = cap_opnorm1(A_N * derivative[:, N+2:J+1])
    Z1_finite = max(Z0, Z1_cross)
    denominator = (interval(2)*(interval(N)+interval(1))+interval(m))^2
    Z1_tail = interval(2)*cap_norm1(iU)/denominator
    Z1 = Z1_finite + Z1_tail

    # pi^N Delta^(-1)(R^-)^m only uses input coefficients 0:N+1.
    linear = nonzero_linear_matrix(N+1, m; rigorous=true)[1:N+1, :]
    Z2_finite = interval(2)*cap_opnorm1(A_N * linear)
    Z2_tail = interval(2)/denominator
    Z2 = Z2_finite + Z2_tail
    Z3 = interval(0)
    bounds = (; Y0, Y0_finite, Y0_tail, Z0, Z1_cross, Z1_finite,
              Z1_tail, Z1, Z2_finite, Z2_tail, Z2, Z3)

    radius_gate = cap_radii(Y0, Z1, Z2, Z3; radii=radii)
    inverse_verified = isfinite(sup(Z0)) && sup(Z0) < 1
    norm_lower = inf(sum(abs.(iU)))
    nontrivial_verified = radius_gate.verified && norm_lower > radius_gate.radius
    verified = radius_gate.verified && inverse_verified && nontrivial_verified
    gate = merge(radius_gate, (; verified))
    metadata = (; problem="nonzero quadratic Neumann problem", m, N, bits,
                  derivative_input_degree=J, derivative_product_projection=N+1,
                  derivative_gauss_nodes=J+1, residual_gauss_nodes=2*N+1,
                  inverse_verified, nontrivial_verified, center_norm_lower=norm_lower)
    if evidence_path !== nothing && verified
        cap_write_certificate(evidence_path, metadata, U, bounds, gate; preconditioner=A_N)
    end
    return (; verified, status=verified ? "verified" : "unverified",
              metadata, center=U, A_N, bounds, gate,
              evidence_path=verified ? evidence_path : nothing)
end

"""
    verify_nonzero_examples(candidates; bits=256, output_dir=nothing)

Recheck m=1,2,5,20 from an explicit dictionary of coefficient vectors.
The caller supplies the centers; this function does not substitute
randomly generated branches. Existing certificate files are never replaced.
"""
function verify_nonzero_examples(candidates::AbstractDict;
                                 bits::Int=256, output_dir=nothing)
    modes = (1, 2, 5, 20)
    all(m -> haskey(candidates, m), modes) ||
        throw(ArgumentError("supply coefficient vectors for all m=1,2,5,20"))
    return Dict(m => verify_nonzero(candidates[m], m; bits=bits,
        evidence_path=output_dir === nothing ? nothing :
                      joinpath(output_dir, "nonzero_m_$(m).toml")) for m in modes)
end

# Opt-in CLI: julia julia/verify_nonzero.jl m coefficients.txt certificate.toml
# The coefficient file contains the exact chosen Float64 center, one value per
# line. An unsuccessful attempt exits with an error and writes no certificate.
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || error("usage: julia verify_nonzero.jl m coefficients.txt certificate.toml")
    m = parse(Int, ARGS[1])
    U = vec(readdlm(ARGS[2], Float64))
    result = verify_nonzero(U, m; evidence_path=ARGS[3])
    println("status: ", result.status)
    println("bounds: ", result.bounds)
    println("radius gate: ", result.gate)
    result.verified || error("CAP conditions did not pass; no certificate was written")
end
