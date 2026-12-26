"""
Generate Supplementary Figure S8: MixFHO-Tuned LSTM Cell & Forecasting Pipeline.

Produces a two-panel 300-DPI PNG and vector PDF diagram depicting:
  (a) Internal LSTM cell structure with fixed sigmoid gates and MixFHO-tuned GELU
      state/output activation (best validation configuration, Run 2).
  (b) End-to-end daily rainfall forecasting pipeline on BMKG Malang data.

Author / Contact:
    Abduh Riski (riski.fmipa@unej.ac.id, abduhriski@gmail.com)
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle


def main():
    out_dir = os.path.join("manuscript_figures", "supplementary")
    os.makedirs(out_dir, exist_ok=True)
    out_base = os.path.join(out_dir, "FigS8_MixFHO_LSTM_Architecture")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 5.8), dpi=300,
        gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.12},
    )

    def box(ax, x, y, w, h, text, fc, ec, fontsize=9.0, bold=True, text_color="#111111"):
        b = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.15",
            facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=4,
        )
        ax.add_patch(b)
        ax.text(
            x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight="bold" if bold else "normal",
            color=text_color, zorder=5,
        )

    def op_circle(ax, cx, cy, symbol, fc="#fff7ed", ec="#c2410c"):
        c = Circle((cx, cy), 0.34, facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=5)
        ax.add_patch(c)
        ax.text(
            cx, cy, symbol, ha="center", va="center",
            fontsize=12, fontweight="bold", color="#9a3412", zorder=6,
        )

    def arrow(ax, p1, p2, color="#334155", lw=1.35):
        ax.add_patch(FancyArrowPatch(
            p1, p2, arrowstyle="-|>", mutation_scale=12,
            linewidth=lw, color=color, zorder=3,
        ))

    # =========================================================================
    # PANEL (a): Internal LSTM Cell (recurrent_activation=sigmoid, activation=GELU)
    # =========================================================================
    ax1.set_xlim(0, 12)
    ax1.set_ylim(0, 8.2)
    ax1.axis("off")
    ax1.set_title(
        "(a) Tuned LSTM Cell (Run 2: activation = GELU, gates = sigmoid)",
        fontsize=10.8, fontweight="bold", pad=8,
    )

    # LSTM cell container
    ax1.add_patch(FancyBboxPatch(
        (1.1, 1.4), 9.6, 5.7, boxstyle="round,pad=0.15,rounding_size=0.35",
        facecolor="#f7fafc", edgecolor="#334155", linewidth=1.6,
    ))

    # Cell state pathway c_{t-1} -> c_t
    ax1.text(0.25, 6.25, "$c_{t-1}$", fontsize=11, fontweight="bold", ha="center", va="center")
    ax1.text(11.45, 6.25, "$c_t$", fontsize=11, fontweight="bold", ha="center", va="center")
    arrow(ax1, (0.65, 6.25), (2.55, 6.25), lw=1.8)
    op_circle(ax1, 2.9, 6.25, r"$\times$")
    arrow(ax1, (3.25, 6.25), (5.55, 6.25), lw=1.8)
    op_circle(ax1, 5.9, 6.25, r"$+$")
    arrow(ax1, (6.25, 6.25), (11.1, 6.25), lw=1.8)

    # Lower input bus h_{t-1} and x_t
    ax1.text(0.25, 2.15, "$h_{t-1}$", fontsize=11, fontweight="bold", ha="center", va="center")
    ax1.text(1.75, 0.55, "$x_t$", fontsize=11, fontweight="bold", ha="center", va="center")
    ax1.plot([0.65, 8.2], [2.15, 2.15], color="#334155", lw=1.5, zorder=2)
    arrow(ax1, (1.75, 0.85), (1.75, 2.15), lw=1.5)

    # Fixed sigmoid recurrent gates (Keras recurrent_activation='sigmoid')
    gate_fc, gate_ec = "#e0f2fe", "#0369a1"
    box(ax1, 2.35, 3.05, 1.10, 0.72, r"$\sigma$" + "\n($f_t$)", gate_fc, gate_ec, fontsize=8.5)
    box(ax1, 4.15, 3.05, 1.10, 0.72, r"$\sigma$" + "\n($i_t$)", gate_fc, gate_ec, fontsize=8.5)
    box(ax1, 7.65, 3.05, 1.10, 0.72, r"$\sigma$" + "\n($o_t$)", gate_fc, gate_ec, fontsize=8.5)

    # MixFHO-tuned activation blocks replacing default tanh
    tuned_fc, tuned_ec = "#fee2e2", "#b91c1c"
    box(ax1, 5.75, 3.05, 1.45, 0.72, "GELU*\n" + r"($\tilde{c}_t$)",
        tuned_fc, tuned_ec, fontsize=8.5, text_color="#7f1d1d")
    box(ax1, 8.75, 4.75, 1.45, 0.72, "GELU*",
        tuned_fc, tuned_ec, fontsize=8.8, text_color="#7f1d1d")

    # Vertical connections from the input bus
    for gx in [2.9, 4.7, 6.47, 8.2]:
        arrow(ax1, (gx, 2.15), (gx, 3.03), lw=1.3)

    # Forget gate -> cell state multiplication
    arrow(ax1, (2.9, 3.80), (2.9, 5.88), lw=1.35)

    # Input gate & candidate -> multiplication -> cell state addition
    op_circle(ax1, 5.9, 4.65, r"$\times$")
    arrow(ax1, (4.70, 3.80), (5.58, 4.55), lw=1.35)
    arrow(ax1, (6.47, 3.80), (6.12, 4.35), lw=1.35)
    arrow(ax1, (5.90, 5.02), (5.90, 5.88), lw=1.35)

    # Cell state branch -> GELU* -> multiplication with output gate o_t -> h_t
    op_circle(ax1, 9.47, 3.40, r"$\times$")
    arrow(ax1, (9.47, 6.25), (9.47, 5.50), lw=1.35)
    arrow(ax1, (9.47, 4.72), (9.47, 3.77), lw=1.35)
    arrow(ax1, (8.78, 3.40), (9.10, 3.40), lw=1.35)

    # Hidden state output h_t to next timestep and Dropout layer
    ax1.plot([9.47, 9.47], [3.04, 2.15], color="#334155", lw=1.5, zorder=2)
    arrow(ax1, (9.47, 2.15), (11.1, 2.15), lw=1.8)
    ax1.text(11.45, 2.15, "$h_t$", fontsize=11, fontweight="bold", ha="center", va="center")
    arrow(ax1, (10.2, 2.15), (10.2, 7.55), lw=1.5)
    ax1.text(10.2, 7.82, "$h_t$ (to Dropout)", fontsize=9.0, fontweight="bold", ha="center", va="center")

    ax1.text(
        6.0, 0.55,
        "Blue: fixed Keras recurrent_activation (sigmoid)   |   Red*: MixFHO-tuned activation (GELU replaces tanh)",
        ha="center", va="center", fontsize=8.0, color="#334155",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#cbd5e1", lw=0.9),
    )

    # =========================================================================
    # PANEL (b): End-to-End MixFHO-LSTM Forecasting Pipeline (Run 2)
    # =========================================================================
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 8.2)
    ax2.axis("off")
    ax2.set_title(
        "(b) End-to-End MixFHO-LSTM Pipeline (Run 2)",
        fontsize=10.8, fontweight="bold", pad=8,
    )

    box(
        ax2, 1.0, 6.85, 8.0, 0.95,
        "Input Window $X_{t-14:t-1} \\in \\mathbb{R}^{14 \\times 5}$\n"
        "(TAVG, RH_AVG, RR, SS, FF_AVG; MinMaxScaler on Train)",
        "#eef2ff", "#4338ca", fontsize=8.4, bold=False,
    )
    box(
        ax2, 1.0, 5.20, 8.0, 1.10,
        "LSTM Layer (MixFHO-Optimized)\n"
        "units = 15  |  activation = GELU  |  recurrent_act = sigmoid",
        "#fee2e2", "#b91c1c", fontsize=8.5, bold=True, text_color="#7f1d1d",
    )
    box(
        ax2, 1.0, 3.85, 8.0, 0.85,
        "Dropout Layer (rate = 0.1780)\nRegularization against daily rainfall noise",
        "#fef3c7", "#b45309", fontsize=8.4, bold=False,
    )
    box(
        ax2, 1.0, 2.50, 8.0, 0.85,
        "Dense Output Layer (1 unit, linear)\nTrained: Nadam (lr = 0.03765, batch = 32), Huber ($\\delta = 0.1$)",
        "#dcfce7", "#15803d", fontsize=8.3, bold=False,
    )
    box(
        ax2, 1.0, 0.95, 8.0, 1.05,
        "Inverse Scaling & BMKG Post-Processing\n"
        "$\\hat{y}_t < 0.1\\text{ mm} \\rightarrow 0.0\\text{ mm}$  |  ValFit = 0.3508, TestFit = 0.3817",
        "#e0f2fe", "#0369a1", fontsize=8.3, bold=True,
    )

    for y_top, y_bot in [(6.82, 6.34), (5.17, 4.74), (3.82, 3.39), (2.47, 2.04)]:
        arrow(ax2, (5.0, y_top), (5.0, y_bot), lw=1.45)

    fig.savefig(out_base + ".png", dpi=300, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    fig.savefig(out_base + ".pdf", bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {out_base}.png & .pdf")


if __name__ == "__main__":
    main()
