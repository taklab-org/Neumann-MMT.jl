# Regression tests for the proof code.
# Run from the project root: julia --project=. test/runtests.jl
using Test
include(joinpath(@__DIR__, "..", "src", "verify_nonzero.jl"))
include(joinpath(@__DIR__, "..", "src", "m0_cap.jl"))

@testset "Nonzero mode: missing input columns and full residual support" begin
    N, m = 1, 1
    J = 2*N+m+1
    U = interval.([0.0, 1.0])
    finite_derivative = interval_nonzero_df_finite(U, m; bits=256)
    @test size(finite_derivative) == (N+1, J+1)

    # Columns of input degree above 2N must not be replaced by zeros.
    # In this example the last such column reaches finite output degree N;
    # positivity follows from the leading Jacobi coefficient and the upper
    # off-diagonal of the inverse Laplacian. It must exclude zero.
    @test inf(finite_derivative[N+1, J+1]) > 0
    high_columns = finite_derivative[:, 2*N+2:J+1]
    @test any(x -> !in_interval(0, x), high_columns)

    finite_residual, tail_residual = interval_newton_f(U, m; bits=256)
    nonlinear = interval_f_tail(U, m; bits=256)
    @test length(finite_residual) == N+1
    @test length(tail_residual) == J-N
    @test length(nonlinear) == J+1
    # For U=Q_1^(0,1), U^2 has leading coefficient 3/5 in mode 2.
    # R_minus contributes 3/7 and Delta^(-1) contributes 1/288.
    @test in_interval(1//1120, nonlinear[end])
    @test inf(tail_residual[end]) > 0
end

@testset "Radii acceptance uses interval negativity" begin
    # Bounds for which p(r) is positive at the given radius must be rejected.
    old_bounds = (
        Y0=interval(1.471182427437763e-13),
        Z0=interval(0.0023975893291089956),
        Z1=interval(0.0023975893291089956),
        Z2=interval(40.09366426204758),
        Z3=interval(30.04969877807787))
    old_radius = 7.373590980216824e-14
    rejected = cap_radii(old_bounds.Y0, old_bounds.Z1, old_bounds.Z2,
                         old_bounds.Z3; radii=[old_radius])
    @test !rejected.verified
    @test inf(rejected.p) > 0

    safe_bounds = (Y0=interval(1)/interval(100), Z0=interval(1)/interval(10),
                   Z1=interval(1)/interval(10), Z2=interval(1)/interval(10),
                   Z3=interval(0))
    accepted = cap_radii(safe_bounds.Y0, safe_bounds.Z1, safe_bounds.Z2,
                         safe_bounds.Z3; radii=[0.1])
    @test accepted.verified
    @test sup(accepted.p) < 0
    @test sup(accepted.q) < 1
    @test !cap_radii(safe_bounds.Y0, safe_bounds.Z1, safe_bounds.Z2;
                    radii=[0.0, -0.1, NaN, Inf]).verified

    mktempdir() do directory
        path = joinpath(directory, "failed_certificate.toml")
        @test_throws ErrorException cap_write_certificate(path, (; example="test"),
                                                          [1.0, 0.0], old_bounds, rejected)
        @test !ispath(path)
        # A success flag or fabricated p interval cannot bypass recomputation.
        forged = (; verified=true, radius=old_radius, p=interval(-1), q=interval(0))
        @test_throws ErrorException cap_write_certificate(path, (; example="test"),
                                                          [1.0, 0.0], old_bounds, forged)
        @test !ispath(path)
    end
end

@testset "Radial inverse satisfies the mean and Neumann constraints" begin
    # Exact rational arithmetic isolates the mathematical column identities
    # from interval MMT, and retains the highest output of every input column.
    input_degree = 4
    output_degree = input_degree+1
    K = m0_K(output_degree, input_degree, 1//1)
    @test all(iszero, K[1, :])
    @test all(iszero, K[:, 1])
    @test K[2, 2] == -1//16
    @test K[3, 2] == 1//48
    @test count(x -> !iszero(x), K[:, 2]) == 2
    alpha = [2*n*(n+1) for n in 0:output_degree]
    @test all(iszero, transpose(alpha)*K)
    # Absolute boundary traces are summable, which justifies passing from
    # individual Neumann columns to infinite l1 combinations.
    @test vec(transpose(alpha)*abs.(K[:, 2:end])) == fill(1//2, input_degree)
end

@testset "Radial cubic residual retains its last tail coefficient" begin
    N = 1
    transforms = cap_mmt(3*N+1, 0, 0, 0, 0; bits=256)
    U = interval.([0.0, 1.0])
    residual = m0_full_residual(U, interval(1), transforms.M, transforms.B)
    @test length(residual) == 3*N+2
    # Q_1^3=(3/5)Q_1+(2/5)Q_3 and K Q_3 has Q_4 coefficient 1/224.
    @test in_interval(-1//560, residual[end])
    @test sup(residual[end]) < 0
    derivative = m0_low_derivative(U, interval(1), transforms.M, transforms.B)
    @test size(derivative) == (N+1, 3*N+2)
    @test !in_interval(0, derivative[N+1, end])
end
