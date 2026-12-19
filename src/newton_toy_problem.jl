isdefined(@__MODULE__, :disk_iMMT_mat) || include("disk_polynomial.jl")
isdefined(@__MODULE__, :cap_mmt) || include("cap_common.jl")
using IntervalArithmetic

function inv_delta(N, m) #inverse of the Delta matrix in boundary conditions
    A=1/(4*(m+1)*(m+2))
    B=-(3*m+4)/(4*m*(m+1)*(m+2))
    a(n)=1/(4*(2*n+m+1)*(2*n+m+2))
    b(n)=-1/(2*(2*n+m)*(2*n+m+2))
    c(n)=1/(4*(2*n+m)*(2*n+m+1))

    dl = prepend!(a.(1:N-1), A)
    d = prepend!(b.(1:N), B)
    du = c.(1:N)
    inv_Delta_b = Matrix(Tridiagonal(dl, d, du))
    return(inv_Delta_b)
end

function interval_inv_delta(N, m) #interval版 - inverse of the Delta matrix in boundary conditions
    A = interval(1) / (interval(4) * (interval(m) + interval(1)) * (interval(m) + interval(2)))
    B = -(interval(3) * interval(m) + interval(4)) / (interval(4) * interval(m) * (interval(m) + interval(1)) * (interval(m) + interval(2)))

    # interval版の係数関数
    a(n) = interval(1) / (interval(4) * (interval(2*n) + interval(m) + interval(1)) * (interval(2*n) + interval(m) + interval(2)))
    b(n) = -interval(1) / (interval(2) * (interval(2*n) + interval(m)) * (interval(2*n) + interval(m) + interval(2)))
    c(n) = interval(1) / (interval(4) * (interval(2*n) + interval(m)) * (interval(2*n) + interval(m) + interval(1)))

    dl = prepend!(a.(1:N-1), A)
    d = prepend!(b.(1:N), B)
    du = c.(1:N)
    inv_Delta_b = Matrix(Tridiagonal(dl, d, du))
    inv_Delta_b = vcat(inv_Delta_b, zeros(typeof(inv_Delta_b[1]), 1, N+1))
    inv_Delta_b[end, end] = a(N)
    return(inv_Delta_b)
end

function R_minus(N, m)
    a(n)=(n+1)/(2*n+m+1)
    b(n)=(n+m)/(2*n+m+1)
    Rminus = diagm(0 => b.(0:N), -1 => a.(0:N-1))
    return(Rminus)
end

function interval_R_minus(N, m)
    a(n) = (interval(n) + interval(1)) / (interval(2*n) + interval(m) + interval(1))
    b(n) = (interval(n) + interval(m)) / (interval(2*n) + interval(m) + interval(1))
    Rminus = diagm(0 => b.(0:N), -1 => a.(0:N-1))
    Rminus = vcat(Rminus, zeros(typeof(Rminus[1]), 1, N+1))
    Rminus[end, end] = a(N)
    return(Rminus)
end

# The conversion matrix keeps every generated row.  Its input degree is the
# degree before multiplication by bar(z)^m; every R_minus adds one output row.
function nonzero_linear_matrix(degree::Int, m::Int; rigorous::Bool=false)
    degree >= 1 || throw(ArgumentError("degree must be positive"))
    m >= 1 || throw(ArgumentError("the nonzero-mode implementation requires m >= 1"))
    C = rigorous ? interval.(Matrix{Float64}(I, degree+1, degree+1)) :
                   Matrix{Float64}(I, degree+1, degree+1)
    for mode in (2*m):-1:(m+1)
        n = size(C, 1)-1
        if rigorous
            C = interval_R_minus(n, mode) * C
        else
            R = vcat(R_minus(n, mode), zeros(1, n+1))
            R[end, end] = (n+1)/(2*n+mode+1)
            C = R * C
        end
    end
    n = degree+m
    if rigorous
        return interval_inv_delta(n, m) * C
    end
    D = vcat(inv_delta(n, m), zeros(1, n+1))
    D[end, end] = 1/(4*(2*n+m+1)*(2*n+m+2))
    return D * C
end

# Floating-point functions generate candidates only.  Projection follows both
# operators: projecting the product first loses the N+1 -> N contribution.
function newton_f(coeff, m::Int)
    N = length(coeff)-1
    eigpair = eigen(Amat(2*N, 0, 2*m))
    M = disk_iMMT_mat(2*N, 0, m, eigpair)
    B = disk_MMT_mat(2*N, 0, 2*m, eigpair)
    values = M[:, 1:N+1] * coeff
    nonlinear = nonzero_linear_matrix(2*N, m) * (B * values.^2)
    return coeff + nonlinear[1:N+1]
end

function newton_df(coeff, m::Int)
    N = length(coeff)-1
    eigpair = eigen(Amat(2*N, 0, 2*m))
    M = disk_iMMT_mat(2*N, 0, m, eigpair)[:, 1:N+1]
    B = disk_MMT_mat(2*N, 0, 2*m, eigpair)
    nonlinear = nonzero_linear_matrix(2*N, m) *
                (B * (Diagonal(2 .* (M * coeff)) * M))
    return Matrix{eltype(nonlinear)}(I, N+1, N+1) + nonlinear[1:N+1, :]
end

"""
    interval_f_tail(coeff, m; bits=256)

Enclose the complete nonlinear residual Delta^(-1)(R^-)^m U^2,
with coefficients 0:2N+m+1.  Gauss--Jacobi with 2N+1 nodes is exact
for all product coefficients 0:2N: the largest integrand degree is 4N.
The transforms are constructed by verified eigensystem enclosures; no external
MMT cache and no global mode parameter is used.
"""
function interval_f_tail(coeff::AbstractVector{<:Interval}, m::Int; bits::Int=256)
    N = length(coeff)-1
    M, B = cap_mmt(2*N, 0, m, 0, 2*m; bits=bits)
    values = M[:, 1:N+1] * coeff
    return nonzero_linear_matrix(2*N, m; rigorous=true) * (B * values.^2)
end

function interval_newton_f(coeff::AbstractVector{<:Interval}, m::Int; bits::Int=256)
    N = length(coeff)-1
    nonlinear = interval_f_tail(coeff, m; bits=bits)
    return coeff + nonlinear[1:N+1], nonlinear[N+2:end]
end

# Enclose coefficients 0:K of 2 U h for every input basis vector h=e_j,
# j=0:J. The weighted polynomial integrand has degree at most N+J+K.
# With degree d transforms there are d+1 Gauss nodes, exact through 2d+1.
function interval_nonzero_product_derivative(coeff::AbstractVector{<:Interval},
                                             m::Int, J::Int, K::Int;
                                             bits::Int=256)
    N = length(coeff)-1
    d = max(J, K, cld(N+J+K-1, 2))
    M, B = cap_mmt(d, 0, m, 0, 2*m; bits=bits)
    values = M[:, 1:N+1] * coeff
    return B[1:K+1, :] * (Diagonal(interval(2) .* values) * M[:, 1:J+1])
end

"""
    interval_nonzero_df_finite(coeff, m; input_degree=2N+m+1, bits=256)

Return pi^N Delta^(-1)(R^-)^m DG(U) pi^J, including every tail-input
column that can reach the finite output.  Only product coefficients 0:N+1
are needed, since R_minus is lower triangular and Delta^(-1) is tridiagonal.
For J=2N+m+1, d=J suffices: N+J+(N+1) <= 2J+1.

For j>2N+m+1 these finite-output columns vanish by Jacobi orthogonality:
(1+x)^m P_N^(0,m)(x) P_k^(0,2m)(x) has degree <= 2N+m+1 for k<=N+1.
No required input column is replaced by a zero column.
"""
function interval_nonzero_df_finite(coeff::AbstractVector{<:Interval}, m::Int;
                                    input_degree::Int=2*(length(coeff)-1)+m+1,
                                    bits::Int=256)
    N = length(coeff)-1
    K = N+1
    product = interval_nonzero_product_derivative(coeff, m, input_degree, K; bits=bits)
    linear = nonzero_linear_matrix(K, m; rigorous=true)
    return linear[1:N+1, :] * product
end

function interval_newton_df(coeff::AbstractVector{<:Interval}, m::Int; bits::Int=256)
    N = length(coeff)-1
    derivative = interval_nonzero_df_finite(coeff, m; input_degree=N, bits=bits)
    return interval.(Matrix{Float64}(I, N+1, N+1)) + derivative
end

# Compatibility function: return the COMPLETE nonlinear derivative for all
# relevant input columns 0:J, with real product rows through N+J+m+1.
# The result is rectangular.  Use interval_nonzero_df_finite for Z1, where
# only the finite output is needed and a smaller Gauss rule suffices.
function interval_df_tail(coeff::AbstractVector{<:Interval}, m::Int; bits::Int=256)
    N = length(coeff)-1
    J = 2*N+m+1
    K = N+J
    product = interval_nonzero_product_derivative(coeff, m, J, K; bits=bits)
    return nonzero_linear_matrix(K, m; rigorous=true) * product
end


function newton_method(x_init, m, iter)
    N=length(x_init)-1
    x_old=x_init
    x_new=ones(N+1)
    tol=1e-10
    for i in 1:iter
        x_new = x_old .- (newton_df(x_old, m) \ newton_f(x_old, m))
        if sum(abs.(x_new .- x_old)) < tol
            return(x_new)
            break
        else
            x_old = copy(x_new)
        end
    end
    println("not converge")
    return(x_new)
end

function newton_random_loop(N, m)
    for i in 1:1000
        x_init = (randn(N+1) .* rand(1:10)) .* exp.(-1 .* (1:N+1)) .* rand(1:10)
        res = newton_method(x_init, m, 50);
        if (abs(res[2]) > 1e-5  && abs(res[2]) < 1e3) || (abs(res[3]) > 1e-5  && abs(res[3]) < 1e3)
            cond_n = cond(newton_df(res, m))
            println("converged!!!!!")
            println("cond(DF(u)):",cond_n)
            return(res)
        end
    end
    println("error: not converged")
    return()
end

