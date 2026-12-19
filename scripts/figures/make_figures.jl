# Draw Figures 1 and 2 of the paper from the approximate solutions.
# Usage: julia --project=scripts/figures scripts/figures/make_figures.jl
# The PDF files are written to figures/. Axes and labels are vector graphics,
# and only the surfaces are embedded as images. The figures are illustrations
# and not part of the proofs.
using CairoMakie, TOML

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))

# Values of P_0^(0,m), ..., P_N^(0,m) at x, by the three-term recurrence.
function jacobi_values(N, m, x)
    P = zeros(N + 1)
    P[1] = 1
    N >= 1 && (P[2] = ((m + 2) * x - m) / 2)
    for n in 1:N-1
        s = 2n + m
        a = (s + 1) * ((s + 2) * s * x - m^2)
        b = 2n * (n + m) * (s + 2)
        P[n+2] = (a * P[n+1] - b * P[n]) / (2 * (n + 1) * (n + m + 1) * s)
    end
    return P
end

function read_solution(m)
    data = TOML.parsefile(joinpath(ROOT, "data", "approximate_solutions", "m_$m.toml"))
    return [reinterpret(Float64, parse(UInt64, b; base=16)) for b in data["coefficient_bits"]]
end

function draw(m, filename; azimuth=-52, zticks=WilkinsonTicks(5))
    U = read_solution(m)
    r = range(0, 1; length=121)
    theta = range(0, 2pi; length=m >= 5 ? 961 : 361)
    radial = [s^m * sum(U .* jacobi_values(length(U) - 1, m, 2s^2 - 1)) for s in r]
    X = [s * cos(t) for s in r, t in theta]
    Y = [s * sin(t) for s in r, t in theta]
    Z = [radial[i] * cos(m * t) for i in eachindex(r), t in theta]

    figure = Figure(size=(360, 300), figure_padding=(4, 8, 4, 0))
    axis = Axis3(figure[1, 1]; azimuth=deg2rad(azimuth), elevation=deg2rad(30),
        aspect=(1, 1, 0.8), perspectiveness=0.3, protrusions=(28, 38, 30, 0),
        xlabel=L"x", ylabel=L"y", zlabel=m == 0 ? L"u" : L"\mathrm{Re}\,u",
        xticks=-1:0.5:1, yticks=-1:0.5:1, zticks=zticks, xlabelrotation=0,
        ylabelrotation=0, xlabelsize=15, ylabelsize=15, zlabelsize=15,
        xticklabelsize=11, yticklabelsize=11, zticklabelsize=11,
        xlabeloffset=36, ylabeloffset=38, zlabeloffset=38,
        xgridcolor=:gray88, ygridcolor=:gray88, zgridcolor=:gray88,
        xypanelvisible=false, xzpanelvisible=false, yzpanelvisible=false,
        xspinecolor_2=:gray85, xspinecolor_3=:gray85, yspinecolor_2=:gray85,
        yspinecolor_3=:gray85, zspinecolor_2=:gray85, zspinecolor_3=:gray85)
    surface!(axis, X, Y, Z; colormap=:viridis, shading=NoShading, rasterize=8)
    mkpath(joinpath(ROOT, "figures"))
    save(joinpath(ROOT, "figures", filename), figure; pt_per_unit=0.72)
    println(filename, ": u(0)=", Z[1, 1], ", u(1)=", Z[end, 1], ", ||U_0||_1=", sum(abs, U))
end

set_theme!(theme_latexfonts())
# For m=1 the default azimuth shows the surface almost edge-on.
draw(1, "cap_m1_N25.pdf"; azimuth=130)
draw(2, "cap_m2_N25.pdf")
draw(5, "cap_m5_N25.pdf")
draw(20, "cap_m20_N25.pdf")
draw(0, "cap_m0_R4_N30.pdf"; zticks=-0.1:0.1:0.4)
