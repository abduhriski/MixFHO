"""
Generate Supplementary Figure S0: 2D Continuous Base Landscapes of Tier 1 MVOPs.

Renders 3D surface plots and projected contours for the six continuous base functions
(Sphere, Ellipsoid, Rosenbrock, Ackley, Rastrigin, and Griewank) used to construct the
shifted and rotated Tier 1 mixed-variable benchmarks.

Author / Contact:
    Abduh Riski (riski.fmipa@unej.ac.id, abduhriski@gmail.com)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    out_dir = os.path.join("manuscript_figures", "supplementary")
    os.makedirs(out_dir, exist_ok=True)
    out_base = os.path.join(out_dir, "FigS0_Benchmark_Landscapes")

    funcs = [
        ("Sphere",     (-5.12, 5.12), lambda X, Y: X ** 2 + Y ** 2),
        ("Ellipsoid",  (-5.12, 5.12), lambda X, Y: X ** 2 + 100.0 * Y ** 2),
        ("Rosenbrock", (-2.0, 2.0),   lambda X, Y: 100.0 * (Y - X ** 2) ** 2 + (1.0 - X) ** 2),
        ("Ackley",     (-5.0, 5.0),   lambda X, Y: -20.0 * np.exp(-0.2 * np.sqrt(0.5 * (X ** 2 + Y ** 2)))
                                                   - np.exp(0.5 * (np.cos(2 * np.pi * X) + np.cos(2 * np.pi * Y)))
                                                   + 20.0 + np.e),
        ("Rastrigin",  (-5.12, 5.12), lambda X, Y: 20.0 + (X ** 2 - 10.0 * np.cos(2 * np.pi * X))
                                                   + (Y ** 2 - 10.0 * np.cos(2 * np.pi * Y))),
        ("Griewank",   (-10.0, 10.0), lambda X, Y: (X ** 2 + Y ** 2) / 4000.0
                                                   - np.cos(X) * np.cos(Y / np.sqrt(2.0)) + 1.0),
    ]

    fig = plt.figure(figsize=(14.0, 8.2), dpi=300)
    for idx, (name, (lo, hi), fn) in enumerate(funcs, 1):
        ax = fig.add_subplot(2, 3, idx, projection="3d")
        x = np.linspace(lo, hi, 100)
        y = np.linspace(lo, hi, 100)
        X, Y = np.meshgrid(x, y)
        Z = fn(X, Y)

        ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor="none", alpha=0.92, antialiased=True)
        ax.contour(X, Y, Z, zdir="z", offset=float(np.min(Z)), cmap="viridis", alpha=0.5, linewidths=0.7)
        ax.set_title(f"({chr(96 + idx)}) {name}", fontsize=11, fontweight="bold", pad=6)
        ax.set_xlabel("$x_1$", fontsize=9, labelpad=2)
        ax.set_ylabel("$x_2$", fontsize=9, labelpad=2)
        ax.set_zlabel("$f(x)$", fontsize=9, labelpad=2)
        ax.tick_params(labelsize=7)
        ax.view_init(elev=28, azim=-55)

    fig.suptitle(
        "2D Continuous Base Landscapes of Tier 1 MVOP Benchmark Functions",
        fontsize=13, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_base + ".png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_base + ".pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {out_base}.png & .pdf")


if __name__ == "__main__":
    main()
