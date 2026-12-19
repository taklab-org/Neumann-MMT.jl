"""Draw Figures 1 and 2 of the paper from the approximate solutions.

Usage: python3 scripts/make_figures.py   (requires numpy, scipy, matplotlib)
The PDF files are written to figures/. They are illustrations and not part of
the proofs.
"""
import re
import struct
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from scipy.special import eval_jacobi

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data" / "approximate_solutions"
HERE = ROOT / "figures"
CASES = {
    0: (RUN / "m_0.toml", "cap_m0_R4_N30.pdf"),
    **{m: (RUN / f"m_{m}.toml", f"cap_m{m}_N25.pdf") for m in (1, 2, 5, 20)},
}

# For m=1 the default view shows the surface almost edge-on.
AZIMUTH = {1: 130}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 10, "pdf.fonttype": 42,
})


def read_coefficients(path):
    text = path.read_text()
    bits = re.search(r"^coefficient_bits = \[(.*?)\]", text, re.M | re.S).group(1)
    return np.array([struct.unpack(">d", bytes.fromhex(b))[0]
                     for b in re.findall(r'"([0-9a-f]{16})"', bits)])


def draw(m, path, name):
    U = read_coefficients(path)
    r = np.linspace(0, 1, 161)
    theta = np.linspace(0, 2 * np.pi, 1201 if m >= 5 else 481)
    R, T = np.meshgrid(r, theta, indexing="ij")
    radial = sum(c * r**m * eval_jacobi(n, 0, m, 2 * r**2 - 1) for n, c in enumerate(U))
    Z = radial[:, None] * np.cos(m * T)
    fig = plt.figure(figsize=(3.6, 3.0))
    ax = fig.add_axes([0.02, 0.03, 0.90, 1.0], projection="3d")
    ax.plot_surface(R * np.cos(T), R * np.sin(T), Z, rstride=1, cstride=1,
                    cmap="viridis", norm=Normalize(Z.min(), Z.max()),
                    linewidth=0, antialiased=False, shade=False, rasterized=True)
    ax.view_init(elev=30, azim=AZIMUTH.get(m, -52))
    ax.set_box_aspect((1, 1, 0.8), zoom=0.92)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.tick_params(labelsize=8, pad=0)
    ax.set_xlabel("$x$", labelpad=0)
    ax.set_ylabel("$y$", labelpad=0)
    ax.set_zlabel("$u$" if m == 0 else r"$\mathrm{Re}\,u$", labelpad=2)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("white")
        axis.pane.set_edgecolor("0.85")
        axis._axinfo["grid"].update(color="0.88", linewidth=0.5)
    fig.savefig(HERE / name, dpi=600)
    plt.close(fig)
    print(name, f"u(0)={Z[0, 0]:.7f} u(1)={Z[-1, 0]:.7f}", f"|U|_1={np.abs(U).sum():.7f}",
          f"{(HERE / name).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    HERE.mkdir(exist_ok=True)
    for m, (path, name) in CASES.items():
        draw(m, path, name)
