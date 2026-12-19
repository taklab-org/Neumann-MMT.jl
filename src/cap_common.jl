# Shared, fail-closed CAP infrastructure. Including this file runs no proof.
using IntervalArithmetic, LinearAlgebra, SHA, TOML, Dates
if !isdefined(@__MODULE__, :interval_disk_MMT_mat)
    include("disk_polynomial.jl")
end

const CAP_MMT_CACHE = Dict{NTuple{6,Int},Any}()

cap_finite(x::Interval) = !isempty_interval(x) && !isnai(x) &&
    isfinite(inf(x)) && isfinite(sup(x))

"""Interval enclosure of a vector's unweighted coefficient l1 norm."""
function cap_norm1(v)
    isempty(v) && return interval(0)
    all(cap_finite, v) || error("Nonfinite interval in coefficient vector")
    return sum(abs.(v))
end

"""Interval enclosure of the maximum absolute column sum."""
function cap_opnorm1(M)
    isempty(M) && return interval(0)
    all(cap_finite, M) || error("Nonfinite interval in operator matrix")
    return maximum([sum(abs.(view(M, :, j))) for j in axes(M, 2)])
end

"""
Construct certified MMT matrices at degree+1 Gauss--Jacobi nodes of the
output basis. Only nonnegative integer Jacobi parameters are supported by
this CAP path. BigFloat intervals are converted outward to Float64 intervals.
No disk cache is trusted; the in-memory key includes every basis parameter.
The caller must prove the polynomial degree needed for its chosen projection.
"""
function cap_mmt(degree::Int, k_in::Int, m_in::Int, k_out::Int, m_out::Int;
                 bits::Int=256)
    degree >= 2 || throw(ArgumentError("CAP MMT requires degree >= 2"))
    min(k_in, m_in, k_out, m_out) >= 0 ||
        throw(ArgumentError("CAP MMT supports nonnegative integer parameters"))
    bits >= 256 || throw(ArgumentError("CAP precision must be at least 256 bits"))
    key = (degree, k_in, m_in, k_out, m_out, bits)
    if !haskey(CAP_MMT_CACHE, key)
        CAP_MMT_CACHE[key] = setprecision(BigFloat, bits) do
            J = interval_Amat(degree, BigFloat(k_out), BigFloat(m_out))
            nodes, vectors = Amat2eig(J)
            all(x -> cap_finite(x) && inf(x) > -1 && sup(x) < 1, nodes) ||
                error("Gauss node enclosures are not contained in (-1,1)")
            all(j -> sup(nodes[j]) < inf(nodes[j+1]), 1:degree) ||
                error("Gauss node enclosures are not distinct")
            M_big = interval_disk_iMMT_mat(degree, k_in, m_in, nodes)
            B_big = interval_disk_MMT_mat(degree, k_out, m_out, nodes, vectors)
            all(cap_finite, M_big) && all(cap_finite, B_big) ||
                error("Invalid interval MMT")
            M = convert(Matrix{Interval{Float64}}, M_big)
            B = convert(Matrix{Interval{Float64}}, B_big)
            all(issubset_interval.(M_big, M)) && all(issubset_interval.(B_big, B)) ||
                error("MMT conversion failed to preserve enclosure")
            (; M, B)
        end
    end
    # Do not let a caller mutate a cached enclosure used by another proof.
    data = CAP_MMT_CACHE[key]
    return (M=copy(data.M), B=copy(data.B))
end

"""
Check the derivative-bound radii polynomial, not a midpoint zero.
Z2 and Z3 must bound ||A(DF(c)-DF(U))|| <= Z2*r + Z3*r^2.
Floating-point arithmetic proposes radii only; all acceptance uses intervals.
"""
function cap_radii(Y::Interval, Z1::Interval, Z2::Interval,
                   Z3::Interval=interval(0); radii=nothing)
    valid = all(x -> cap_finite(x) && inf(x) >= 0, (Y, Z1, Z2, Z3))
    valid || error("CAP bounds must be finite nonnegative intervals")
    failure = (verified=false, radius=NaN, p=interval(0), q=interval(1))
    sup(Z1) < 1 || return failure
    candidates = if radii === nothing
        lower_scale = sup(Y / (interval(1) - Z1))
        # An exact zero residual still needs a strictly positive radius.
        start = max(Float64(lower_scale), eps(Float64)^2)
        [ldexp(start, j) for j in 1:40]
    else
        Float64.(collect(radii))
    end
    last_result = failure
    for r in candidates
        isfinite(r) && r > 0 || continue
        ir = interval(r)
        p = ((Z3 * ir + Z2) * ir - (interval(1) - Z1)) * ir + Y
        q = Z1 + (Z2 + Z3 * ir) * ir
        accepted = cap_finite(p) && cap_finite(q) && sup(p) < 0 && sup(q) < 1
        last_result = (verified=accepted, radius=r, p=p, q=q)
        accepted && return last_result
    end
    return last_result
end

cap_interval_record(x::Interval) = Dict("lower" => inf(x), "upper" => sup(x))

"""
Write a new certificate only after the caller's full validation gate passes.
Coefficients are exact binary Float64 centers, stored in round-trippable TOML
and as UInt64 bit patterns. Old certificates are never overwritten.
"""
function cap_write_certificate(path, metadata::NamedTuple, U,
                               bounds::NamedTuple, gate::NamedTuple;
                               preconditioner=nothing)
    gate.verified || error("Refusing to write a failed CAP as a certificate")
    check = cap_radii(bounds.Y0, bounds.Z1, bounds.Z2, bounds.Z3;
                      radii=[gate.radius])
    check.verified || error("Certificate radii check failed")
    hasproperty(bounds, :Z0) && sup(bounds.Z0) < 1 ||
        error("Certificate requires Z0 < 1 to prove finite inverse injectivity")
    center = Float64.(U)
    all(isfinite, center) || error("Nonfinite certificate center")
    preconditioner === nothing && error("Certificate requires the chosen finite preconditioner")
    size(preconditioner) == (length(center), length(center)) ||
        error("Preconditioner size does not match the center")
    all(x -> cap_finite(x) && inf(x) == sup(x), preconditioner) ||
        error("The chosen preconditioner must consist of finite point intervals")
    AN = Float64.(inf.(preconditioner))
    inf(cap_norm1(interval.(center))) > gate.radius ||
        error("Certificate ball has not been separated from the zero solution")
    ispath(path) && error("Certificate already exists; select a new output path")
    sources = Dict{String,String}()
    project_root = normpath(joinpath(@__DIR__, ".."))
    for name in sort(readdir(@__DIR__))
        endswith(name, ".jl") || continue
        sources[joinpath("src", name)] = bytes2hex(sha256(read(joinpath(@__DIR__, name))))
    end
    for name in ("Project.toml", "Manifest.toml")
        source = joinpath(project_root, name)
        isfile(source) && (sources[name] = bytes2hex(sha256(read(source))))
    end
    packages = Dict{String,String}()
    for mod in (IntervalArithmetic, GenericLinearAlgebra, SpecialFunctions)
        version = Base.pkgversion(mod)
        packages[string(nameof(mod))] = version === nothing ? "unknown" : string(version)
    end
    data = Dict{String,Any}(
        "status" => "verified", "created_utc" => string(now(UTC)),
        "julia_version" => string(VERSION), "machine" => Sys.MACHINE,
        "threads" => Threads.nthreads(), "packages" => packages,
        "metadata" => Dict(string(k) => v for (k, v) in pairs(metadata)),
        "coefficients" => center,
        "coefficient_bits" => [string(reinterpret(UInt64, x), base=16, pad=16) for x in center],
        "preconditioner_rows" => [collect(AN[i, :]) for i in axes(AN, 1)],
        "preconditioner_bits_rows" => [[string(reinterpret(UInt64, AN[i,j]), base=16, pad=16)
            for j in axes(AN, 2)] for i in axes(AN, 1)],
        "bounds" => Dict(string(k) => cap_interval_record(v) for (k, v) in pairs(bounds)),
        "radius" => gate.radius, "p" => cap_interval_record(check.p),
        "contraction" => cap_interval_record(check.q), "source_sha256" => sources,
        "manifest_present" => isfile(joinpath(project_root, "Manifest.toml")))
    mkpath(dirname(abspath(path)))
    # A complete temporary file is moved into place only after serialization.
    tmp_path, io = mktemp(dirname(abspath(path)))
    try
        TOML.print(io, data; sorted=true)
        close(io)
        mv(tmp_path, path; force=false)
    finally
        isopen(io) && close(io)
        isfile(tmp_path) && rm(tmp_path)
    end
    return abspath(path)
end
