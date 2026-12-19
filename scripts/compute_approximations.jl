# Compute approximate solutions by Newton's method from the initial guesses.
# Usage: julia --project=. scripts/compute_approximations.jl <output directory>
# The last digits depend on the Julia and BLAS versions, so the result can
# differ slightly from data/approximate_solutions, which the paper uses.
include(joinpath(@__DIR__, "..", "src", "nonzero_newton.jl"))
include(joinpath(@__DIR__, "..", "src", "m0_cap.jl"))
BLAS.set_num_threads(1)

length(ARGS) == 1 || error("Give an output directory")
solutions = nonzero_approximate_solutions()
solutions[0] = m0_approximate_solution()
mkpath(ARGS[1])
for (m, U) in solutions
    path = joinpath(ARGS[1], "m_$m.toml")
    ispath(path) && error("File already exists: $path")
    open(path, "w") do io
        TOML.print(io, Dict("m" => m, "N" => length(U) - 1, "coefficients" => U,
            "coefficient_bits" => [string(reinterpret(UInt64, x); base=16, pad=16) for x in U]))
    end
    println("m=$m: ||U_0||_1 = ", sum(abs, U))
end
