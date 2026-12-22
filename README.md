# Neumann-MMT.jl

Codes and data for the computer-assisted proofs in the paper

> T. Sakata and A. Takayasu, *A Zernike framework for computer-assisted proofs of Neumann steady states on the disk*.

The proofs concern two semilinear elliptic problems on the unit disk with the homogeneous Neumann boundary condition:

- `Δu + z̄^m u² = 0` for the azimuthal wave numbers `m = 1, 2, 5, 20` (Theorem 1.1),
- `Δu + R²(u - u³) = 0` for radial functions with `R = 4` (Theorem 1.2).

For each problem, the code takes an approximate solution `U_0`, stored in `data/approximate_solutions/`, and verifies with interval arithmetic that the problem has exactly one solution in the ball of radius `r_0` around `U_0` in the ℓ¹ norm of the Zernike coefficients.

## Requirements

- [Julia](https://julialang.org) 1.13. The packages and their versions are fixed by `Manifest.toml`.
- [CairoMakie.jl](https://docs.makie.org), only for the figures. It is installed in the separate environment `scripts/figures`.

Install the packages with

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Checking the stored proofs

The directory `results/` contains the output of a complete run. The following command takes a few seconds. It compares the constants printed in Tables 1 and 2 of the paper with the stored bounds, and checks the two conditions of the Newton–Kantorovich theorem (Theorem 2.2) in exact rational arithmetic.

```sh
julia --project=. scripts/check_tables.jl
```

This does not recompute the bounds. To recompute them, run the proofs as follows.

## Running the proofs

```sh
julia --project=. scripts/run_proofs.jl my_results
julia --project=. scripts/check_tables.jl my_results
```

The output directory must be new, because existing certificates are never overwritten. The five proofs take about 5 minutes on an Apple silicon Mac with one thread. The messages about fast multiplication come from `IntervalArithmetic.jl` and are harmless.

The bounds can differ in the last digits between Julia and BLAS versions, because the approximate inverse is computed in floating-point arithmetic. The proof itself does not depend on this, but `check_tables.jl` can then report that a bound slightly exceeds the rounded value printed in the paper.

The tests of the proof code are run by

```sh
julia --project=. test/runtests.jl
```

and Figures 1 and 2 are drawn by

```sh
julia --project=scripts/figures -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts/figures scripts/figures/make_figures.jl
```

The PDF files are written to `figures/`.

### Recomputing the approximate solutions

```sh
julia --project=. scripts/compute_approximations.jl my_solutions
julia --project=. scripts/run_proofs.jl my_results my_solutions
```

The first command computes approximate solutions by Newton's method from the initial guesses in `src/nonzero_seed.jl` and `data/m0_seed.txt`. The result can differ from the stored `U_0` in the last digits, so the second command then proves the theorems for a slightly different center. The theorems in the paper refer to the stored `U_0`.

## Results

| Problem | N | Y₀ | Z₁ | Z₂ | r₀ | p(r₀) ≤ | 1 + p′(r₀) ≤ |
|---|---|---|---|---|---|---|---|
| m = 1 | 25 | 9.51e-14 | 4.74e-3 | 4.32e-1 | 1.91e-13 | -9.49e-14 | 4.75e-3 |
| m = 2 | 25 | 3.31e-13 | 1.55e-2 | 1.43e-1 | 6.71e-13 | -3.29e-13 | 1.56e-2 |
| m = 5 | 25 | 3.55e-12 | 7.62e-2 | 2.89e-2 | 7.69e-12 | -3.55e-12 | 7.63e-2 |
| m = 20 | 25 | 5.07e-6 | 7.12e-1 | 2.42e-3 | 3.52e-5 | -5.06e-6 | 7.13e-1 |
| m = 0, R = 4 | 30 | 5.62e-15 | 7.86e-3 | 2.23e1 | 1.14e-14 | -5.69e-15 | 7.87e-3 |

All values are upper bounds, rounded upward, except for the radius `r₀`. The proof is successful if `p(r₀) ≤ 0` and `p′(r₀) < 0`, where `p(r) = (Z₂/2) r² - (1 - Z₁) r + Y₀`.

The stored results were obtained with Julia 1.13.4, IntervalArithmetic.jl 1.0.15, GenericLinearAlgebra.jl 0.4.1 and SpecialFunctions.jl 2.9.2 on arm64 macOS, using one thread.

## How the proofs work

1. **Approximate solution.** `U_0` was computed by Newton's method in floating-point arithmetic. For `m ≥ 1`, the solution for `m = 20` was continued down to `m = 1`. In the proof, the Float64 coefficients of `U_0` are regarded as exact numbers.
2. **Approximate inverse.** The matrix `A^N` is a floating-point inverse of the finite part of the derivative. It is also regarded as exact, and its accuracy is not assumed.
3. **Bounds.** Products are computed by the matrix-multiplication transform (MMT). The Gauss–Jacobi nodes and weights are enclosed by verified eigenpairs of the Jacobi matrix in 256-bit interval arithmetic, and the matrices are then converted to Float64 intervals that contain them. All norms are evaluated with outward rounding, and the infinitely many remaining coefficients are bounded by the analytic estimates in the paper.
4. **Conclusion.** A certificate is written only if all conditions are verified.

## Files

| Path | Contents |
|---|---|
| `src/verify_nonzero.jl` | Proofs for `m ≥ 1` and the bounds in Proposition 3.5 |
| `src/newton_toy_problem.jl` | Neumann inverse, multiplication by `z̄^m`, residual and derivative for `m ≥ 1` |
| `src/m0_cap.jl` | Proof for the radial problem and the bounds in Proposition 4.3 |
| `src/cap_common.jl` | MMT matrices, norms, radii polynomial, certificates |
| `src/disk_polynomial.jl`, `src/Jacobi.jl` | Zernike and Jacobi polynomials, verified eigenpairs |
| `src/nonzero_newton.jl`, `src/nonzero_seed.jl` | Newton's method and the initial guess for `m ≥ 1` (not part of the proofs) |
| `scripts/` | Scripts for the commands above |
| `data/approximate_solutions/` | Approximate solutions `U_0` in the paper |
| `results/` | Stored certificates |

### Notation in the code and in the paper

| Code | Paper |
|---|---|
| `m0_K` (denoted by `K`) | Neumann pseudoinverse `Δ_0^†` |
| `m0_B` (denoted by `B`) | `G_0 = P + R² Δ_0^†` |
| `nonzero_linear_matrix` | `G_m = Δ_0^{-1} (R^-)^m` |
| `Z0`, `Z1_cross` | `Z_FF`, `Z_FT` |
| `interval_disk_iMMT_mat`, `interval_disk_MMT_mat` | `r_j^m M̂` and `r_j^{-dm} B̂`, where `M̂` and `B̂` are the MMT matrices in Section 2.3 and `r_j = sqrt((1 + x_j)/2)`. The radial factors cancel in each product, so the computed coefficients are the same. |
| `Z2`, `Z3` for `m = 0` | the two terms of `Z₂ = 6‖U_0‖₁ C_N + 3 C_N r₀`, that is, `Z₂ = Z2 + Z3 r₀` |

The function `cap_radii` checks `Z3 r³ + Z2 r² - (1 - Z1) r + Y0 < 0` and `Z1 + Z2 r + Z3 r² < 1`. With `Z₂ = Z2 + Z3 r₀`, the second inequality is `p′(r₀) < 0`, and the first one implies `p(r₀) < 0`. The script `scripts/check_tables.jl` checks the conditions in the form stated in the paper.

### Certificates

Each file `results/m_*.toml` contains the coefficients of `U_0` and the matrix `A^N` as decimal numbers and as Float64 bit patterns, the lower and upper endpoints of all bounds, the radius found by the program, the package versions, and the SHA-256 hashes of the source files. This radius is slightly different from `r₀` in the table, which is the rounded value used in the paper.

## License

This code is released under the [MIT License](LICENSE).
