# Compute function value of Jacobi polynomial
using LinearAlgebra
#
function jacobiP(n, k, m, x) #引数alp=k,bet=m
    apb = k + m
    if n == 0
        return ones(size(x)) .+ 0
    elseif n == 1
        return 0.5 * ((apb + 2) * x .+ k .- m)
    else
        polylst = ones(size(x))
        poly = 0.5 * ((apb + 2) * x .+ k .- m)
        polyn = zeros(size(x))
        for i = 1:n-1
            a = (2 * i + apb + 1) * (2 * i + apb + 2) / (2 * (i + 1) * (i + apb + 1))
            b = (m^2 - k^2) * (2 * i + apb + 1) / (2 * (i + 1) * (i + apb + 1) * (2 * i + apb))
            c = (i + k) * (i + m) * (2 * i + apb + 2) / ((i + 1) * (i + apb + 1) * (2 * i + apb))
            polyn = (a * x .- b) .* poly .- c * polylst
            polylst = poly
            poly = polyn
        end
        return polyn
    end
end
#
# Compute function value of finite sum of Jacobi polynomials (Forsythe algorithm)
function falg(n, k, m, c_n, x)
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
    return f_2
end
#
# Compute function value of finite sum of Jacobi polynomials (Clenshaw algorithm)
function csalg(n, k, m, c_n, x)
    function rec_a(j)
        if j == 1
            return ((k + m + 2) .* x .+ (k - m)) ./ 2
        else
            return (2 * j + k + m - 1) * ((2 * j + k + m - 2) * (2 * j + k + m) * x .+ k^2 .- m^2) ./ (2 * j * (j + k + m) * (2 * j + k + m - 2))
        end
    end
    rec_b(j) = -(j + k - 1) * (j + m - 1) * (2 * j + k + m) / (j * (j + k + m) * (2 * j + k + m - 2))
    q2 = 0.0
    q1 = 0.0
    qval = 0.0
    for i = n:-1:0
        qval = @views c_n[i+1] .+ rec_a(i + 1) .* q1 .+ rec_b(i + 2) .* q2
        q2 = q1
        q1 = qval
    end
    return qval
end
#
# Compute function value of finite sum of Jacobi polynomials (Forsythe algorithm with matrix form)
function fmat(n, k, m, x)
    rec_a(j) = (2 * j + k + m - 1) * ((2 * j + k + m - 2) * (2 * j + k + m) .* x .+ k^2 .- m^2) ./ (2 * j * (j + k + m) * (2 * j + k + m - 2))
    rec_b(j) = -(j + k - 1) * (j + m - 1) * (2 * j + k + m) / (j * (j + k + m) * (2 * j + k + m - 2))
    E = Matrix{Float64}(I, n + 1, n + 1)
    F = repeat(E, outer=(1, 1, length(x)))
    F[n, n+1, :] .= -((k + m + 2) .* x .+ k .- m) ./ 2 #-rec_a(1)
    for i = 2:n
        F[n+1-i, n+2-i, :] .= -rec_a(i)
        F[n+1-i, n+3-i, :] .= -rec_b(i)
    end
    return F
end
#
function fmatalg(n, k, m, a_n, x)
    F = fmat(n, k, m, x)
    e = zeros(n + 1)
    e[end] = 1
    # M=rotr90(dropdims(mapslices(x ->  x \ e, F, dims=[1,2]),dims=2))
    #Fとeの右除算からxごと(列方向)の0～n次でのヤコビの関数値(行方向)
    M = Matrix{Float64}(undef, length(x), n + 1)
    Threads.@threads for i = 1:length(x)
        M[i, :] = F[:, :, i] \ e
    end
    reverse!(M, dims=2)
    y = M * a_n
    if length(y) == 1
        return y[1]
    else
        return y
    end
end
#
####################### Interval arithmetic zone #######################
using IntervalArithmetic
# Compute function value of finite sum of Jacobi polynomials (Forsythe algorithm) via interval arithmetic
function falg(n, k, m, c_n::Vector{Interval{T}}, x::Vector{Interval{T}}) where T
    k = interval(convert(T,k)); m = interval(convert(T,m))
    rec_a(j) = (2 * j + k + m - 1) * ((2 * j + k + m - 2) * (2 * j + k + m) * x .+ k^interval(2) .- m^interval(2)) ./ (2 * j * (j + k + m) * (2 * j + k + m - 2))
    rec_b(j) = -(j + k - 1) * (j + m - 1) * (2 * j + k + m) / (j * (j + k + m) * (2 * j + k + m - 2))
    t_0 = 1.0
    f_0 = c_n[1]
    t_1 = ((k + m + 2) * x .+ k .- m) / 2 #rec_a(1)
    f_1 = f_0 .+ (c_n[2]) .* t_1
    f_2 = 0.0
    for i = 2:n
        t_2 = rec_a(i) .* t_1 .+ rec_b(i) .* t_0
        f_2 = f_1 .+ (c_n[i+1]) .* t_2
        t_0 = t_1
        t_1 = t_2
        f_1 = f_2
    end
    return f_2
end
#
falg(n, k, m, c_n, x::Vector{Interval{T}}) where {T} = falg(n, k, m, interval(convert.(T,c_n)), x)
#
function falg(n, k, m, c_n::Vector{Interval{T}}, x) where T
    if length(x) == 1
        x = [x]
    end
    return falg(n, k, m, c_n, interval(convert.(T,x)))
end
#
# Compute function value of finite sum of Jacobi polynomials (Clenshaw algorithm) via interval arithmetic
function csalg(n, k, m, c_n::Vector{Interval{T}}, x::Vector{Interval{T}}) where T
    k = interval(convert(T,k)); m = interval(convert(T,m))
    function rec_a(j)
        if j == 1
            return ((k + m + 2) .* x .+ (k - m)) ./ 2
        else
            return (2 * j + k + m - 1) * ((2 * j + k + m - 2) * (2 * j + k + m) * x .+ k^2 .- m^2) ./ (2 * j * (j + k + m) * (2 * j + k + m - 2))
        end
    end
    rec_b(j) = -(j + k - 1) * (j + m - 1) * (2 * j + k + m) / (j * (j + k + m) * (2 * j + k + m - 2))
    q2 = 0.0
    q1 = 0.0
    qval = 0.0
    for i = n:-1:0
        qval =  c_n[i+1] .+ rec_a(i + 1) .* q1 .+ rec_b(i + 2) .* q2
        q2 = q1
        q1 = qval
    end
    return qval
end
#
csalg(n, k, m, c_n, x::Vector{Interval{T}}) where {T} = csalg(n, k, m, interval(convert.(T,c_n)), x)
#
function csalg(n, k, m, c_n::Vector{Interval{T}}, x) where T
    if length(x) == 1
        x = [x]
    end
    return csalg(n, k, m, c_n, interval(convert.(T,Vector(x))))
end
#
# Compute function value of finite sum of Jacobi polynomials (Forsythe algorithm with matrix form) via interval arithmetic
function fmat(n, k::Interval{T}, m::Interval{T}, x::Vector{Interval{T}}) where T
    rec_a(j) = (2 * j + k + m - 1) * ((2 * j + k + m - 2) * (2 * j + k + m) .* x .+ k^2 .- m^2) ./ (2 * j * (j + k + m) * (2 * j + k + m - 2))
    rec_b(j) = -(j + k - 1) * (j + m - 1) * (2 * j + k + m) / (j * (j + k + m) * (2 * j + k + m - 2))
    F = repeat(interval(Matrix{T}(I, n + 1, n + 1)), outer=(1, 1, length(x)))
    F[n, n+1, :] .= -((k + m + 2) .* x .+ k .- m) ./ 2 #-rec_a(1)
    for i = 2:n
        F[n+1-i, n+2-i, :] .= -rec_a(i)
        F[n+1-i, n+3-i, :] .= -rec_b(i)
    end
    return F
end
#
function fmatalg(n, k, m, a_n::Vector{Interval{T}}, x::Vector{Interval{T}}) where T
    k = interval(convert(T,k)); m = interval(convert(T,m))
    F = fmat(n, k, m, x)
    e = zeros(n + 1)
    e[end] = 1
    # M = rotr90(dropdims(mapslices(x -> (inv(mid.(x)) * x) \ (inv(mid.(x)) * e), F, dims=[1, 2]), dims=2))
    #Fとeの右除算からxごと(列方向)の0～n次でのヤコビの関数値(行方向)
    M = Matrix{Interval{T}}(undef, length(x), n + 1)
    Threads.@threads for i = 1:length(x)
        R = inv(mid.(F[:, :, i]))
        A = R * F[:, :, i]
        B = R*e
        Csup=interval(sup.(A)) \ B
        Cinf=interval(inf.(A)) \ B
        M[i,:]=interval.(min.(Csup,Cinf),max.(Csup,Cinf)) #エラー回避用
        # M[i, :] = (R * F[:, :, i]) \ (R * e)
    end
    reverse!(M, dims=2)
    y = M * a_n
    if length(y) == 1
        return y[1]
    else
        return y
    end
end
#
fmatalg(n, k, m, a_n, x::Vector{Interval{T}}) where {T} = fmatalg(n, k, m, interval(convert.(T,a_n)), x)
#
function fmatalg(n, k, m, a_n::Vector{Interval{T}}, x) where T
    if length(x) == 1
        x = [x]
    end
    return fmatalg(n, k, m, a_n, interval(convert.(T,x)))
end

function Amat(n,k,m)
    apb = k+m
    # A = zeros(n+1,n+1)
    if k+m == 0 #k+m=0の場合α0がnan
        if n == 0
            # A =
            return [(m-k)/2]
            # return eigen(A)
        else
            Aalp = zeros(n+1);
            i = 1:n; Aalp[2:n+1] = (m^2-k^2) ./ ((2*i .+ apb) .* (2*i .+ apb .+ 2))
            Abet = sqrt.(4*i .* (i .+ k) .* (i .+ m) .* (i .+ apb) ./ ((2*i .+ apb .- 1) .* ((2*i .+ apb) .^ 2) .* (2*i .+ apb .+ 1)))
            Aalp[1] = (m-k)/2
            # A =
            return SymTridiagonal(Aalp, Abet)
            # return eigen(A)
        end
    elseif k+m == -1
        if n == 0
            # A =
            return [(m^2-k^2)/((apb+2)*apb)]
            # return eigen(A)
        else
            i = 0:n; Aalp = (m^2-k^2) ./ ((2*i .+ apb) .* (2*i .+ apb .+ 2)) #行列Aの要素α_k
            i = 1:n; Abet = sqrt.(4*i .* (i .+ k) .* (i .+ m) .* (i .+ apb) ./ ((2*i .+ apb .- 1) .* ((2*i .+ apb) .^ 2) .* (2*i .+ apb .+ 1))) #行列Aの要素β_k
            lambda = [(m-k+sqrt(2*k*m+4))/3, (m-k-sqrt(2*k*m+4))/3]
            Abet[1] = sqrt.((-k+m .- lambda[1]) .* ((k-m)/3 .- lambda[1])) ##### どっちか[2]?
            # A =
            return SymTridiagonal(Aalp, Abet)
            # return eigen(A)
        end
    else
        if n == 0
            # A =
            return [(m^2-k^2)/((apb+2)*apb)]
            # return eigen(A)
        else
            i = 0:n; Aalp = (m^2-k^2) ./ ((2*i .+ apb) .* (2*i .+ apb .+ 2)) #行列Aの要素α_k
            i = 1:n; Abet = sqrt.(4*i .* (i .+ k) .* (i .+ m) .* (i .+ apb) ./ ((2*i .+ apb .- 1) .* ((2*i .+ apb) .^ 2) .* (2*i .+ apb .+ 1))) #行列Aの要素β_k
            # A =
            return SymTridiagonal(Aalp, Abet)
            # return eigen(A)
        end
    end
end

function iMMT_mat(n,k,m,eigen) #次数n,k,m,零点(固有値)を代入z
    eval=eigen.values
    # evec=eigen.vectors
    apb=k+m
    if n==0
        return ones(1)
    elseif n==1
        M=ones(2,2);
        poly=0.5 .* ((apb+2) .* eval .+ k .- m);
        M[:,2]=poly;
        return M
    else
        # invD=Vector{Float64}(undef,n+1);invD[1]=1
        # for i=0:n-1
        #     if i==0 && apb==-1
        #         invD[2]=sqrt((k+1)*(m+1) / 2)
        #     else
        #         invD[i+2]=sqrt((i+k+1)*(i+m+1)*(2*i+apb+1) / ((i+1)*(i+apb+1)*(2*i+apb+3))) * invD[i+1]
        #     end
        # end
        # Q=transpose(invD .* evec)
        # return Q ./ Q[:,1]
        polylst = ones(size(eval))
        poly = 0.5 * ((apb + 2) * eval .+ k .- m)
        M = zeros(n+1, n+1)
        M[:,1] = polylst; M[:,2] = poly
        polyn = zeros(size(eval))
        for i = 1:n-1
            a = (2 * i + apb + 1) * (2 * i + apb + 2) / (2 * (i + 1) * (i + apb + 1))
            b = (m^2 - k^2) * (2 * i + apb + 1) / (2 * (i + 1) * (i + apb + 1) * (2 * i + apb))
            c = (i + k) * (i + m) * (2 * i + apb + 2) / ((i + 1) * (i + apb + 1) * (2 * i + apb))
            polyn = (a * eval .- b) .* poly .- c * polylst
            M[:,i+2] = polyn
            polylst = poly
            poly = polyn
        end
        return M
    end
end

function MMT_mat(n,k,m,eigen)
    apb = k+m
    Weight = zeros(n+1,1)
    for i = 0:n
        if i==0 && k==-0.5 && m==-0.5
            Weight[1,1]=pi
        else
            Weight[i+1,1]=2^(apb+1) * gamma(big(i+k+1)) * gamma(big(i+m+1)) / ((2*i+apb+1) * factorial(big(i)) * gamma(big(i+apb+1)))
        end
    end
    vec = eigen.vectors
    omega_j = transpose(2^(apb+1)*gamma(k+1)*gamma(m+1)./gamma(apb+2)*(vec[1,:].^2))
    M = iMMT_mat(n,k,m,eigen)
    return omega_j .* transpose(M) ./ Weight
    # return B
end


function verifyeig(iA::Matrix{Interval{T}},lam,x,B = Matrix{T}(I,size(iA))) where T<:Real
    # function verifyeig(A,lam,x,B=I)
    if typeof(lam) <: Complex || eltype(x) <: Complex
        lam = convert(Complex{T},lam); x = convert.(Complex{T},Vector(x))
        println("lam is complex")
    else
        lam = convert(T,lam); x = convert.(T,Vector(x))
    end
    x = x./norm(x)
    ysize = length(x)
    ilam = interval(lam)
    ix = interval.(x)
    iB = interval.(B)

    function iDF(w)
        # mat=IntervalMatrix{BigFloat}(undef, length(w), length(w))
        mat = (zeros(typeof(ilam),length(w), length(w)))
        # mat[1,1]=0
        mat[1,2:end] = transpose(interval(2)*(ix + w[2:end]))
        mat[2:end,1] = -iB * (ix+w[2:end])
        mat[2:end,2:end] = iA - (ilam + w[1]) * iB
        return mat
    end
    zero = fill(interval(convert(T, 0)), ysize+1)
    R = inv(mid.(iDF(zero)))
    iR = interval.(R)
    iz = -iR * [dot(ix, ix) - interval(1.); iA * ix - ilam * (iB * ix)]
    ϵ = 2 * sup(norm(iz,1))
    # r = abs.(mid.(z)) #rが小さすぎる(rの要素が小さすぎるため縮まらない)と失敗
    # u = 50*r .+ (sum(r)/length(r)) #https://www.risk.tsukuba.ac.jp/~takitoshi/tutorial/verifynlss.html
    # u = ϵ*ones(ysize+1)
    if isreal(lam) && isreal(x)
        lam = real(lam)
        x = real(x)
        id = interval(0, ϵ; format=:midpoint)
        iy = interval.(zeros(ysize), ϵ; format=:midpoint)
        iI = interval(Matrix{T}(I, ysize + 1, ysize + 1))
        # lam = real(lam)
        # x = real(x)
        # iw = interval.(-u,u)
        # id = ϵ*interval.(-1,1)
        # iy =  ϵ*interval.(-ones(ysize),ones(ysize))
    else
        id = Complex(interval(0, ϵ; format=:midpoint), interval(0, ϵ; format=:midpoint))
        iy = Complex.(interval.(zeros(ysize), ϵ; format=:midpoint), interval.(zeros(ysize), ϵ; format=:midpoint))
        iI = interval(Matrix{Complex{T}}(I, ysize + 1, ysize + 1))
        # iw = Complex(interval.(-u,u),interval.(-u,u)) #複素数の分岐を修正する。(エラーとして処理する？)
        # id =Complex(interval(-ϵ,ϵ),interval(-ϵ,ϵ))
        # iy = Complex.(interval(-ϵ,ϵ)*ones(ysize),interval(-ϵ,ϵ)*ones(ysize))
        println("lam is complex")
    end
    iw = [id; iy]
    # Keep the derivative enclosure on the initial, origin-containing box.
    # Replacing iDF(iw) by iDF(gw) during refinement need not enclose the
    # mean derivative on [0, gw] once gw no longer contains the origin.
    defect = iI - iR * iDF(iw)
    contraction = maximum(sum(abs.(defect), dims=1))
    g(w) = iz + defect * w
    gw = g(iw)
    if sup(contraction) < 1 && all(issubset_interval.(gw, iw))
        for refinement in 1:8
            next_box = intersect_interval.(gw, g(gw))
            all(issubset_interval.(next_box, gw)) || error("Eigenpair enclosure refinement failed")
            gw = next_box
        end
        return ilam + gw[1], ix .+ gw[2:end]
    end
    error("Eigenpair verification failed: no contractive enclosing box")
end

# function Amat(n,k,m)
function interval_Amat(n,k::T,m::T) where {T}
    k = interval(convert(T,k)); m=interval(convert(T,m))
    apb = k+m
    A = zeros(Interval{T},n+1,n+1)
    if k+m == 0 #k+m=0の場合α0がnan
        if n == 0
            return [(m-k)/interval(2)]
            # return A
        else
            Aalp = zeros(Interval{T},n+1)#行列Aの要素α_k
            i = interval.(Vector{T}(1:n))
            i2 = interval(2)
            Aalp[2:n+1] = (m^i2-k^i2) ./ ((i2*i .+ apb) .* (i2*i .+ apb .+ i2)) #行列Aの要素α_k
            i = interval.(Vector{T}(1:n))
            Abet = sqrt.(interval(4)*i .* (i .+ k) .* (i .+ m) .* (i .+ apb) ./ ((i2*i .+ apb .- interval(1)) .* ((i2*i .+ apb) .^ i2) .* (i2*i .+ apb .+ interval(1)))) #行列Aの要素β_k
            Aalp[1] = (m-k)/i2
            return Matrix(SymTridiagonal(Aalp, Abet))
            # return A
        end
    elseif k+m == -1
        if n == 0
            i2 = interval(2)
            return [(m^i2-k^i2)/((apb+i2) * apb)]
            # return A
        else
            i2 = interval(2)
            i = interval.(Vector{T}(0:n))
            Aalp = (m^i2-k^i2) ./ ((i2*i .+ apb) .* (i2*i .+ apb .+ i2)) #行列Aの要素α_k
            Abet = zeros(Interval{T},n)
            i = interval(Vector{T}(2:n))
            Abet[2:n] = sqrt.(interval(4)*i .* (i .+ k) .* (i .+ m) .* (i .+ apb) ./ ((i2*i .+ apb .- 1) .* ((i2*i .+ apb) .^ i2) .* (i2*i .+ apb .+ interval(1)))) #行列Aの要素β_k
            lambda = [(m-k+sqrt(i2*k*m+interval(4)))/interval(3),(m-k-sqrt(i2*k*m+interval(4)))/interval(3)]
            Abet[1] = sqrt.((-k+m .- lambda[1]) .* ((k-m)/interval(3) .- lambda[1]))
            return Matrix(SymTridiagonal(Aalp, Abet))
            # return A
        end
    else
        if n==0
            i2 = interval(2)
            return [(m^i2-k^i2)/((apb+i2)*apb)]
            # return A
        else
            i2 = interval(2)
            i = interval.(Vector{T}(0:n))
            Aalp=(m^i2-k^i2) ./ ((i2*i .+ apb) .* (i2*i .+ apb .+ i2)) #行列Aの要素α_k
            i = interval.(Vector{T}(1:n))
            Abet = sqrt.(interval(4)*i .* (i .+ k) .* (i .+ m) .* (i .+ apb) ./ ((i2*i .+ apb .- interval(1)) .* ((i2*i .+ apb) .^ i2) .* (i2*i .+ apb .+ interval(1)))) #行列Aの要素β_k
            return Matrix(SymTridiagonal(Aalp, Abet))
            # return A#eigen(A)
        end
    end
end
interval_Amat(n,k::T,m) where {T} = interval_Amat(n,k,convert(T,m))
interval_Amat(n,k,m::T) where {T} = interval_Amat(n,convert(T,k),m)

# function interval_iMMT_mat(n,k,m,evec::Matrix{Interval{T}}) where {T<:Real} #次数n,k,m,零点(固有値)を代入z
function interval_iMMT_mat(n,k,m,eval::Vector{Interval{T}}) where {T<:Real} #次数n,k,m,零点(固有値)を代入z
    k=interval(convert(T,k)); m=interval(convert(T,m))
    # evec=interval.(big.(evec))
    apb=k+m
    if n==0
        return interval(ones(1))
    elseif n==1
        M=interval(ones(2,2))
        poly=interval(convert(T,0.5)) .* ((apb + interval(convert(T,2))) .* eval .+ k .- m)
        M[:,2]=poly
        return M
    else
        # i1=interval(convert(T,1))
        # i2=interval(convert(T,2))
        # i3=interval(convert(T,3))
        # invD=Vector{Interval{T}}(undef,n+1); invD[1]=i1
        # for j=0:n-1
        #     i=interval(convert(T,j))
        #     if j==0 && apb==-1
        #         invD[2]=sqrt((k+i1)*(m+i1) / i2)
        #     else
        #         invD[j+2]=sqrt((i+k+i1)*(i+m+i1)*(i2*i+apb+i1) / ((i+i1)*(i+apb+i1)*(i2*i+apb+i3))) * invD[j+1]
        #     end
        # end
        # Q=transpose(invD .* evec)
        # M=Q ./ Q[:,1]
        # return M
        # bigfloatで計算した結果を保存しておく -16乗程度
        i1 = interval(1)
        i2 = interval(2)
        polylst = interval(ones(size(eval)))
        poly = interval(0.5) * ((apb + interval(2)) * eval .+ k .- m)
        M = zeros(Interval{T}, n+1, n+1)
        M[:,1] = polylst; M[:,2] = poly
        polyn = zeros(Interval{T}, size(eval))
        for i = 1:n-1
            ii = interval(i)
            a = (i2 * ii + apb + i1) * (i2 * ii + apb + i2) / (i2 * (ii + i1) * (ii + apb + i1))
            b = (m^i2 - k^i2) * (i2 * ii + apb + i1) / (i2 * (ii + i1) * (ii + apb + i1) * (i2 * ii + apb))
            c = (ii + k) * (ii + m) * (i2 * ii + apb + i2) / ((ii + i1) * (ii + apb + i1) * (i2 * ii + apb))
            polyn = (a .* eval .- b) .* poly .- c .* polylst
            M[:,i+2] = polyn
            polylst = poly
            poly = polyn
            # println("Mの各列の区間幅 $(maximum(radius,polyn))")
        end
        return M
    end
end

function gamma_interval(x::Interval{T}) where {T<:Real}
    if precedes(abs(x-1), interval(1e-16))
        return interval(convert(T,1))
    elseif  precedes(abs(x-floor(x)- 0.5), interval(1e-16))
        y=sqrt(interval(convert(T,pi)))
        for i=1:floor(sup(x))
            y=(interval(convert(T,2) * i - interval(convert(T,1)))) / interval(convert(T,2)) * y
        end
        return y
    else
        y=interval(convert(T,1))
        for i=1:sup(x)-1
            y*=interval(convert(T,i))
        end
        return y
    end
end

function factorial_interval(x::Interval{T}) where {T<:Real}
    if sup(x) < 1
        return interval(convert(T,1))
    else
        y=interval(convert(T,1))
        for i=1:sup(x)
            y*=interval(convert(T,i))
        end
        return y
    end
end

function interval_MMT_mat(n,k,m,eval::Vector{Interval{T}},vec::Matrix{Interval{T}}) where {T<:Real}
    M=interval_iMMT_mat(n,k,m,eval)
    k=interval(convert(T,k)); m=interval(convert(T,m))
    apb=k+m
    Weight=zeros(Interval{T},n+1,1)
    i1=interval(convert(T,1))
    i2=interval(convert(T,2))
    for i=0:n
        if i==0 && k==-0.5 && m==-0.5
            Weight[1,1]=interval(convert(T,pi))
        else
            j=interval(convert(T,i))
            Weight[i+1,1]=(i2 ^ (apb + i1)) * gamma_interval(j + k + i1) * gamma_interval(j + m + i1) / ((i2 * j + apb + i1) * factorial_interval(j) * gamma_interval(j + apb + i1))
        end
    end
    # println("Wの区間幅 $(maximum(radius,Weight))")
    omega_j=transpose((i2 ^ (apb+i1)) * gamma_interval(k+i1)*gamma_interval(m+i1)/gamma_interval(apb+i2)*(vec[1,:].^i2))
    # println("ω_jの区間幅 $(maximum(radius,omega_j))")
    # println("固有値の区間幅 $(maximum(radius,eval))")
    # println("固有ベクトルの区間幅 $(maximum(radius,vec))")
    # println(M)
    # println("Mの区間幅 $(maximum(radius,M))")
    # println("M相対誤差 $(maximum(radius.(M[mig.(M).!=0]) ./ mig.(M[mig.(M).!=0])))")
    B=omega_j .* transpose(M) ./ Weight
    # println("Bの区間幅 $(maximum(radius,B))")
    # println("B相対誤差 $(maximum(radius.(B[mig.(B).!=0]) ./ mig.(B[mig.(B).!=0])))")
    return B
end

function Amat2eig(A::Matrix{Interval{T}}) where {T<:Real}
    hA = Hermitian(mid.(A))
    eigval, eigvec = eigen(hA) # r,uが小さくて縮まらない(包含できていない)とエラーになる
    ilam = Vector{Interval{T}}(undef,length(eigval))
    ivec = Matrix{Interval{T}}(undef,size(eigvec,1),size(eigvec,2))
    for i = 1:length(eigval)
        ilam[i], ivec[:,i] = verifyeig(A,eigval[i],eigvec[:,i])
    end
    # Distinct enclosures identify all eigenvalues of the real symmetric
    # Jacobi matrix; duplicated eigenpairs cannot define a Gauss rule.
    for i in 1:length(ilam)-1
        sup(ilam[i]) < inf(ilam[i+1]) || error("Eigenvalue enclosures overlap")
    end
    return ilam,ivec
end
