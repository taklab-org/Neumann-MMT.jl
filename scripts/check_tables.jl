# Check the constants in Tables 1 and 2 of the paper and the two conditions
# p(r0) <= 0 and p'(r0) < 0 in the Newton--Kantorovich theorem, where
#     p(r) = (Z2/2) r^2 - (1 - Z1) r + Y0.
# The printed decimals and the Float64 endpoints in the certificates are
# rational numbers, so everything below is exact rational arithmetic.
# Usage: julia --project=. scripts/check_tables.jl [results directory]
using SHA, TOML

const Q = Rational{BigInt}

function decimal(s::AbstractString)::Q
    mantissa, exponent = occursin('e', s) ? split(s, 'e') : (s, "0")
    digits = length(mantissa) - something(findfirst('.', mantissa), length(mantissa))
    return parse(BigInt, replace(mantissa, "." => "")) * Q(10)^(parse(Int, exponent) - digits)
end
exact(x::Float64) = Q(BigInt(numerator(rationalize(BigInt, x; tol=0))),
                      BigInt(denominator(rationalize(BigInt, x; tol=0))))

# m, Y0, Z1, Z2, r0 and the upper bounds for p(r0) and q(r0) = 1 + p'(r0)
const TABLES = [
    (1,  "9.51e-14", "4.74e-3", "4.32e-1", "1.91e-13", "-9.49e-14", "4.75e-3"),
    (2,  "3.31e-13", "1.55e-2", "1.43e-1", "6.71e-13", "-3.29e-13", "1.56e-2"),
    (5,  "3.55e-12", "7.62e-2", "2.89e-2", "7.69e-12", "-3.55e-12", "7.63e-2"),
    (20, "5.07e-6",  "7.12e-1", "2.42e-3", "3.52e-5",  "-5.06e-6",  "7.13e-1"),
    (0,  "5.62e-15", "7.86e-3", "2.23e1",  "1.14e-14", "-5.69e-15", "7.87e-3")]

check(condition, message) = condition || error("FAILED: " * message)

root = normpath(joinpath(@__DIR__, ".."))
results = isempty(ARGS) ? joinpath(root, "results") : ARGS[1]
for (m, row...) in TABLES
    Y0, Z1, Z2, r0, p_table, q_table = decimal.(row)
    data = TOML.parsefile(joinpath(results, "m_$m.toml"))
    upper(name) = exact(data["bounds"][name]["upper"])
    check(data["status"] == "verified", "status, m=$m")
    for (name, digest) in data["source_sha256"]
        check(bytes2hex(sha256(read(joinpath(root, name)))) == digest, "source hash of $name, m=$m")
    end
    # The stored center is U_0, given by the bit patterns.
    U = [exact(reinterpret(Float64, parse(UInt64, b; base=16))) for b in data["coefficient_bits"]]
    check(U == exact.(Float64.(data["coefficients"])), "coefficients, m=$m")
    paper = TOML.parsefile(joinpath(root, "data", "approximate_solutions", "m_$m.toml"))
    check(data["coefficient_bits"] == paper["coefficient_bits"], "U_0 is not the one in the paper, m=$m")
    # For m=0, the bound Z2 in the paper is Z2 + Z3*r0 in the certificate.
    check(upper("Y0") <= Y0, "Y0, m=$m")
    check(upper("Z1") <= Z1, "Z1, m=$m")
    check(upper("Z2") + upper("Z3") * r0 <= Z2, "Z2, m=$m")
    check(upper("Z0") < 1, "finite block, m=$m")
    p = Z2 / 2 * r0^2 - (1 - Z1) * r0 + Y0
    q = Z1 + Z2 * r0
    check(p <= p_table < 0, "p(r0) < 0, m=$m")
    check(q <= q_table < 1, "p'(r0) < 0, m=$m")
    check(sum(abs, U) > r0, "nontrivial solution, m=$m")
    m == 0 && check(sum(abs, U[2:end]) > decimal("0.4394") > r0, "nonconstant solution")
    println("m=$m: p(r0) <= ", Float64(p), ",  1+p'(r0) <= ", Float64(q), "  OK")
end
println("All conditions hold for the constants printed in Tables 1 and 2.")
