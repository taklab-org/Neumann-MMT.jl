# Run the computer-assisted proofs for given approximate solutions U_0.
# Usage: julia --project=. scripts/run_proofs.jl [output directory] [input directory]
# The default input is data/approximate_solutions, which contains U_0 in the
# paper. Existing certificates are never overwritten.
include(joinpath(@__DIR__, "..", "src", "verify_nonzero.jl"))
include(joinpath(@__DIR__, "..", "src", "m0_cap.jl"))
BLAS.set_num_threads(1)

root = normpath(joinpath(@__DIR__, ".."))
output = length(ARGS) >= 1 ? ARGS[1] : joinpath(root, "results")
input = length(ARGS) >= 2 ? ARGS[2] : joinpath(root, "data", "approximate_solutions")

function read_center(m)
    data = TOML.parsefile(joinpath(input, "m_$m.toml"))
    return [reinterpret(Float64, parse(UInt64, b; base=16)) for b in data["coefficient_bits"]]
end

for m in (1, 2, 5, 20, 0)
    path = joinpath(output, "m_$m.toml")
    ispath(path) && error("Certificate already exists: $path")
    seconds = @elapsed if m == 0
        run_m0_cap(read_center(0), 4, path)
    else
        result = verify_nonzero(read_center(m), m; evidence_path=path)
        result.verified || error("The proof failed for m=$m")
    end
    println("m=$m: verified in ", round(seconds; digits=1), " s")
end
