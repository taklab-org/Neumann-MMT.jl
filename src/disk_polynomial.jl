using SpecialFunctions
using LinearAlgebra
using IntervalArithmetic
using GenericLinearAlgebra

include("Jacobi.jl")

function jacobiQ(n,k,m,r)
    x=2 * r.^2 .- 1
    apb=k+m
    if n==0
        return r .^ m .* ones(size(x)) .+ 0
    elseif n==1
        return (r .^ m) .* 0.5 .* ((apb+2) .* x .+ k .- m)
    else
        polylst=ones(size(x))
        poly=0.5*((apb+2)*x.+k.-m)
        polyn=zeros(size(x))
        for i=1:n-1
            a=(2*i+apb+1)*(2*i+apb+2)/(2*(i+1)*(i+apb+1))
	        b=(m^2-k^2)*(2*i+apb+1)/(2*(i+1)*(i+apb+1)*(2*i+apb))
	        c=(i+k)*(i+m)*(2*i+apb+2)/((i+1)*(i+apb+1)*(2*i+apb))
            polyn=(a*x.-b).*poly.-c*polylst
            polylst=poly
            poly=polyn
        end
        return r .^ m .* polyn
    end
end

function disk_iMMT_mat(n,k,m,eigen) #次数n,k,m,零点(固有値)を代入z
    eval=eigen.values
    # apb=k+m
    point_r=sqrt.((eval .+ 1) ./ 2)
    R=Diagonal(point_r.^m)
    M=iMMT_mat(n,k,m,eigen)
    return R * M
end

function disk_MMT_mat(n,k,m,eigen)
    eval=eigen.values
    B=MMT_mat(n,k,m,eigen)
    point=1 ./ sqrt.((eval .+ 1) ./ 2)
    invR=Diagonal(point.^m)
    return B*invR
end

function interval_disk_iMMT_mat(n,k,m,eval::Vector{Interval{T}}) where {T<:Real} #次数n,k,m,零点(固有値)を代入z
    # eval=eigen.values
    point_r=sqrt.((eval .+ interval(1)) ./ interval(2))
    R=Diagonal(point_r .^ interval(m))
    M=interval_iMMT_mat(n,k,m,eval)
    return R * M
end

function interval_disk_MMT_mat(n,k,m,eval::Vector{Interval{T}},vec::Matrix{Interval{T}}) where {T<:Real}
    B=interval_MMT_mat(n,k,m,eval,vec)
    point=interval(1) ./ sqrt.((eval .+ interval(1)) ./ interval(2))
    invR=Diagonal(point.^ interval(m))
    return B*invR
end

function disk_falg(n, k, m, c_n, r)
    x = 2 * r.^2 .- 1
    rec_a(j) = (2 * j + k + m - 1) * ((2 * j + k + m - 2) * (2 * j + k + m) * x .+ k^2 .- m^2) ./ (2 * j * (j + k + m) * (2 * j + k + m - 2))
    rec_b(j) = -(j + k - 1) * (j + m - 1) * (2 * j + k + m) / (j * (j + k + m) * (2 * j + k + m - 2))
    t_0 = 1.0
    f_0 = c_n[1]
    t_1 = ((k + m + 2) * x .+ k .- m) / 2 #rec_a(1)
    f_1 = f_0 .+ (@view c_n[2]) .* t_1
    f_2 = 0.0
    for i = 2:n
        t_2 = rec_a(i) .* t_1 .+ rec_b(i) .* t_0
        f_2 = f_1 .+ (@view c_n[i+1]) .* t_2
        t_0 = t_1
        t_1 = t_2
        f_1 = f_2
    end
    return r.^m .* f_2
end

