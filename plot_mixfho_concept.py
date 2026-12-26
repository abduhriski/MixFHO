"""
Generate Manuscript Figure 1: MixFHO Conceptual Architecture & Dual-Mechanism Workflow.

Produces a two-panel 300-DPI PNG and vector PDF figure illustrating:
  (a) Static-range Gower-distance mixed-space territory formation and movement vectors.
  (b) Dual-mechanism numerical/categorical update and individual (1-to-1) elitist selection.

Author / Contact:
    Abduh Riski (riski.fmipa@unej.ac.id, abduhriski@gmail.com)
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def main():
    out_dir = os.path.join("manuscript_figures", "main")
    os.makedirs(out_dir, exist_ok=True)
    out_base = os.path.join(out_dir, "Fig1_MixFHO_Concept")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 6.2), dpi=300,
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )

    # =========================================================================
    # PANEL (a): Gower-Distance Mixed-Space Territory & Movement Mechanism
    # =========================================================================
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.set_xlabel("Continuous Subspace $x_1$", fontsize=10)
    ax1.set_ylabel("Continuous Subspace $x_2$", fontsize=10)
    ax1.set_title("(a) Gower-Distance Territory & Movement Mechanism", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(True, linestyle=":", alpha=0.45)

    # Fire Hawks: (x, y, cat_idx, label)
    fhs = [
        (2.4, 7.6, 0, "$FH_1$ (GB)"),
        (7.6, 7.3, 1, "$FH_2$"),
        (5.2, 2.3, 2, "$FH_3$"),
    ]
    cat_markers = {0: "o", 1: "s", 2: "^"}
    cat_colors = {0: "#d62728", 1: "#1f77b4", 2: "#2ca02c"}
    cat_names = {0: "Cat A", 1: "Cat B", 2: "Cat C"}

    for x, y, c, _ in fhs:
        ax1.add_patch(plt.Circle((x, y), 2.35, color=cat_colors[c], alpha=0.08))
        ax1.add_patch(plt.Circle(
            (x, y), 2.35, fill=False, edgecolor=cat_colors[c],
            linestyle="--", linewidth=1.1, alpha=0.55,
        ))

    # Preys: (x, y, cat_idx, assigned_fh)
    # Point (5.4, 7.1) is closer to FH2 in Euclidean space but shares nominal Cat A with FH1
    preys = [
        (1.3, 6.4, 0, 0), (3.5, 8.2, 0, 0), (2.8, 6.2, 0, 0),
        (6.4, 8.2, 1, 1), (8.6, 6.6, 1, 1), (7.0, 6.1, 1, 1),
        (4.1, 3.2, 2, 2), (6.5, 2.8, 2, 2), (5.0, 1.2, 2, 2),
        (5.4, 7.1, 0, 0),
    ]

    for px, py, pc, afh in preys:
        fx, fy, fc, _ = fhs[afh]
        is_special = (px == 5.4 and py == 7.1)
        ax1.plot(
            [px, fx], [py, fy],
            color=cat_colors[fc],
            linestyle="-" if is_special else ":",
            linewidth=1.6 if is_special else 0.9,
            alpha=0.75,
        )
        ax1.scatter(
            px, py,
            marker=cat_markers[pc],
            s=95 if is_special else 55,
            facecolor="white",
            edgecolor=cat_colors[pc],
            linewidth=2.0 if is_special else 1.4,
            zorder=4,
        )

    for idx, (fx, fy, fc, lbl) in enumerate(fhs):
        ax1.scatter(
            fx, fy,
            marker="*" if idx == 0 else cat_markers[fc],
            s=280 if idx == 0 else 150,
            color=cat_colors[fc],
            edgecolor="black",
            linewidth=1.0,
            zorder=6,
        )
        ax1.text(fx, fy + 0.45, lbl, ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # Safe Points
    sp_loc = (2.7, 6.9)
    sp_glob = (5.0, 5.4)
    ax1.scatter(*sp_loc, marker="D", s=85, color="#ff7f0e", edgecolor="black", zorder=6)
    ax1.text(sp_loc[0] - 0.15, sp_loc[1] - 0.55, "$SP_{\\mathrm{local}}$",
             fontsize=8.5, fontweight="bold", color="#d95f02")
    ax1.scatter(*sp_glob, marker="P", s=110, color="#9467bd", edgecolor="black", zorder=6)
    ax1.text(sp_glob[0] + 0.25, sp_glob[1] - 0.20, "$SP_{\\mathrm{global}}$",
             fontsize=8.5, fontweight="bold", color="#6a3d9a")

    # Highlight Gower-distance advantage and PR1 (exploit) / PR2 (explore) vectors
    ax1.annotate(
        "Gower assigns $PR_q$ to $FH_1$\n(same Cat A beats closer $FH_2$)",
        xy=(5.4, 7.1), xytext=(3.8, 9.0),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff8dc", ec="#b8860b", lw=0.8),
    )

    ax1.annotate("", xy=(3.8, 7.3), xytext=(5.4, 7.1),
                 arrowprops=dict(arrowstyle="-|>", color="#d62728", lw=2.0))
    ax1.text(4.3, 7.55, "$PR_1^{new}$ (Exploit)", fontsize=8, color="#d62728", fontweight="bold")

    ax1.annotate("", xy=(5.3, 4.3), xytext=(5.4, 7.1),
                 arrowprops=dict(arrowstyle="-|>", color="#9467bd", lw=1.8, linestyle="--"))
    ax1.text(5.55, 4.55, "$PR_2^{new}$ (Explore\ntoward $FH_{alter}$ & $SP_{global}$)",
             fontsize=7.8, color="#6a3d9a", fontweight="bold")

    handles = [
        plt.Line2D([0], [0], marker=cat_markers[c], color="w", label=f"Nominal {cat_names[c]}",
                   markerfacecolor=cat_colors[c], markeredgecolor="black", markersize=8)
        for c in range(3)
    ]
    ax1.legend(handles=handles, loc="lower left", fontsize=8.5, frameon=True)

    # =========================================================================
    # PANEL (b): Dual-Mechanism Update & Individual Elitist Selection
    # =========================================================================
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("(b) Dual-Mechanism Update & Elitist Selection", fontsize=11, fontweight="bold", pad=10)

    def draw_box(ax, x, y, w, h, text, fc, ec, fontsize=8.8, bold=False):
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.2",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold" if bold else "normal", color="#111111")

    def draw_arrow(ax, p1, p2):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13, linewidth=1.3, color="#333333"))

    draw_box(
        ax2, 1.0, 8.5, 8.0, 1.0,
        "Mixed-Variable Candidate Vector $X = [x_{\\mathrm{real}} \\mid x_{\\mathrm{ord}} \\mid x_{\\mathrm{cat}}]$",
        "#eef4fa", "#1f77b4", bold=True,
    )
    draw_box(
        ax2, 1.5, 6.8, 7.0, 0.9,
        "Gower Distance Matrix $d_G(FH_l, PR_q) \\rightarrow$ Territory Allocation",
        "#fff4e6", "#d95f02", bold=True,
    )
    draw_arrow(ax2, (5.0, 8.5), (5.0, 7.85))

    draw_box(
        ax2, 0.3, 3.6, 4.4, 2.3,
        "Numerical Subspace\n($x_{\\mathrm{real}}, x_{\\mathrm{ord}}$)\n\n"
        "- Shift-Invariant Update\n- Zero-Bias Differential Step\n- Adaptive Gaussian Perturb.",
        "#e8f5e9", "#2ca02c", fontsize=8.4,
    )
    draw_box(
        ax2, 5.3, 3.6, 4.4, 2.3,
        "Categorical Subspace\n($x_{\\mathrm{cat}}$)\n\n"
        "- Discrete Mode Safe Point\n- Probabilistic Inheritance\n- Annealed Mutation $p_{\\mathrm{mut}}(t)$",
        "#fce8e6", "#d62728", fontsize=8.4,
    )
    draw_arrow(ax2, (3.2, 6.8), (2.5, 6.05))
    draw_arrow(ax2, (6.8, 6.8), (7.5, 6.05))

    draw_box(
        ax2, 1.2, 1.9, 7.6, 0.95,
        "Recombine Offspring ($FH^{new}, PR_1^{new}, PR_2^{new}$) & Evaluate $f(X)$",
        "#f3e5f5", "#6a3d9a", bold=True,
    )
    draw_arrow(ax2, (2.5, 3.6), (3.5, 3.0))
    draw_arrow(ax2, (7.5, 3.6), (6.5, 3.0))

    draw_box(
        ax2, 1.2, 0.3, 7.6, 0.95,
        "Individual Elitist Selection (1-to-1 Survival)\n"
        "$FH_i \\leftarrow \\arg\\min(FH_i, FH_i^{new})$;  $PR_j \\leftarrow \\arg\\min(PR_j, PR_{1,j}^{new}, PR_{2,j}^{new})$",
        "#e0f2f1", "#00695c", fontsize=8.3, bold=True,
    )
    draw_arrow(ax2, (5.0, 1.9), (5.0, 1.4))

    plt.tight_layout()
    fig.savefig(out_base + ".png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_base + ".pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {out_base}.png & .pdf")


if __name__ == "__main__":
    main()
