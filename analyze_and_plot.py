"""
Six-Layer Statistical Analysis & 300-DPI Publication Plotting for Tier 1 & Tier 2.

Aggregates raw per-task CSV and NPZ outputs from `run_benchmarks.py` and performs:
  1. Descriptive statistics (Best, Median, IQR, Mean, Std, Worst, Feasibility Rate, Runtime).
  2. Distributional assumption checks (Shapiro-Wilk normality & Levene homoscedasticity).
  3. Micro-level nonparametric testing (Kruskal-Wallis + exact Dunn's post-hoc with
     Holm-Bonferroni correction against MixFHO).
  4. Nonparametric effect size (Vargha-Delaney A12).
  5. Macro-level multi-problem ranking (Friedman test + Nemenyi CD + Holm post-hoc).
  6. 300-DPI PNG & vector PDF figures (convergence curves, boxplots, relative ECDF/RLD,
     and Friedman-Nemenyi Critical Difference diagrams).

Author / Contact:
    Abduh Riski (riski.fmipa@unej.ac.id, abduhriski@gmail.com)
"""

import os
import glob
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

warnings.filterwarnings("ignore")

ABLATION_ALGOS = [
    "MixFHO", "MixFHO-NumDist", "MixFHO-RandTerr",
    "FHO-SI-Round", "FHO-Round", "FHO-OHE",
]
COMPARATIVE_ALGOS = [
    "MixFHO", "DEmv", "GA", "PSO", "GWO", "FHO-Round", "FHO-OHE",
]
TIER1_ORDER = ["sphere", "ellipsoid", "rosenbrock", "ackley", "rastrigin", "griewank"]
TIER2_ORDER = ["pvd_d", "csd", "wbd_b"]

# Critical values q_alpha (alpha = 0.05) for Nemenyi post-hoc test (k = 2..10 algorithms)
NEMENYI_Q05 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728,
    6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
}


def holm_adjust(pvals: list) -> np.ndarray:
    """Apply Holm-Bonferroni step-down p-value adjustment without external dependencies."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def dunn_vs_control(samples_dict: dict, control: str = "MixFHO") -> dict:
    """
    Exact tie-corrected Dunn's post-hoc test (1964) comparing all competitors against
    a single control algorithm using the pooled Kruskal-Wallis ranks, followed by
    Holm-Bonferroni adjustment.

    For minimization problems, `Dunn_Z < 0` indicates that `control` achieves a lower
    (better) mean rank than the competitor.
    """
    algos = list(samples_dict.keys())
    all_vals = np.concatenate([samples_dict[a] for a in algos])
    N = len(all_vals)
    ranks = stats.rankdata(all_vals, method="average")

    # Tie correction: sum(t_r^3 - t_r) / (12 * (N - 1))
    _, counts = np.unique(all_vals, return_counts=True)
    tie_corr = np.sum(counts ** 3 - counts) / (12.0 * (N - 1)) if N > 1 else 0.0
    base_var = (N * (N + 1) / 12.0) - tie_corr

    mean_ranks = {}
    ns = {}
    cursor = 0
    for a in algos:
        n_a = len(samples_dict[a])
        mean_ranks[a] = float(np.mean(ranks[cursor : cursor + n_a]))
        ns[a] = n_a
        cursor += n_a

    comps = [a for a in algos if a != control]
    z_vals, p_raws = [], []
    for a in comps:
        se = np.sqrt(max(0.0, base_var * (1.0 / ns[control] + 1.0 / ns[a])))
        if se == 0.0:
            z, p = 0.0, 1.0
        else:
            z = (mean_ranks[control] - mean_ranks[a]) / se
            p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
        z_vals.append(float(z))
        p_raws.append(float(p))

    p_adjs = holm_adjust(p_raws)
    out = {}
    for a, z, pr, pa in zip(comps, z_vals, p_raws, p_adjs):
        out[a] = {
            "Dunn_Z": z,
            "p_raw": pr,
            "p_holm": float(pa),
            "Ctrl_MeanRank": mean_ranks[control],
            "Comp_MeanRank": mean_ranks[a],
        }
    return out


def vargha_delaney_a12(x: np.ndarray, y: np.ndarray) -> tuple:
    """
    Vargha-Delaney A12 effect size for minimization: probability that algorithm `x`
    yields a strictly smaller fitness than `y` (with half credit for ties).
    `A12 > 0.50` indicates superiority of `x` over `y`.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    diff = x[:, None] - y[None, :]
    less = np.sum(diff < 0)
    ties = np.sum(diff == 0)
    a12 = (less + 0.5 * ties) / (nx * ny)

    d = abs(a12 - 0.5)
    if d < 0.06:
        mag = "negligible"
    elif d < 0.14:
        mag = "small"
    elif d < 0.21:
        mag = "medium"
    else:
        mag = "large"
    return float(a12), mag


def run_statistical_suite(df_sub: pd.DataFrame, algos: list, control: str = "MixFHO") -> dict:
    """Execute the full 6-layer statistical pipeline for a given algorithm group."""
    df_sub = df_sub[df_sub["algorithm"].isin(algos)].copy()

    # 1. Descriptive statistics & best solutions
    desc_rows = []
    best_sol_rows = []
    for (suite, prob, dim, algo), g in df_sub.groupby(["suite", "problem", "dim", "algorithm"]):
        vals = g["best_fitness"].values
        q75, q25 = np.percentile(vals, [75, 25])
        desc_rows.append({
            "Suite": suite, "Problem": prob.upper(), "Dim": dim, "Algorithm": algo,
            "Runs": len(vals),
            "Best": np.min(vals),
            "Median": np.median(vals),
            "IQR": q75 - q25,
            "Mean": np.mean(vals),
            "Std": np.std(vals, ddof=1) if len(vals) > 1 else 0.0,
            "Worst": np.max(vals),
            "FeasRate": g["is_feasible"].mean(),
            "MeanTime_s": g["runtime_sec"].mean(),
        })
        best_row = g.loc[g["best_fitness"].idxmin()]
        best_sol_rows.append({
            "Suite": suite, "Problem": prob.upper(), "Dim": dim, "Algorithm": algo,
            "Best_Fitness": best_row["best_fitness"],
            "Raw_Obj": best_row["raw_obj"],
            "CV": best_row["cv"],
            "Is_Feasible": best_row["is_feasible"],
            "Seed": best_row["seed"],
            "Best_Solution": best_row["best_solution_json"],
        })
    df_desc = pd.DataFrame(desc_rows).sort_values(["Suite", "Dim", "Problem", "Median"])
    df_best_sol = pd.DataFrame(best_sol_rows).sort_values(["Suite", "Dim", "Problem", "Best_Fitness"])

    # 2-4. Assumption tests (Shapiro-Wilk, Levene) + micro-level tests (KW + Dunn-Holm + A12)
    assump_rows = []
    micro_rows = []
    wtl_summary = {a: {"win": 0, "tie": 0, "loss": 0} for a in algos if a != control}

    for (suite, prob, dim), grp in df_sub.groupby(["suite", "problem", "dim"]):
        samples = {}
        for a in algos:
            ga = grp[grp["algorithm"] == a].sort_values("seed")
            if len(ga) > 0:
                samples[a] = ga["best_fitness"].values
                if len(samples[a]) >= 3 and np.std(samples[a]) > 0:
                    sw_stat, sw_p = stats.shapiro(samples[a])
                else:
                    sw_stat, sw_p = np.nan, np.nan
                assump_rows.append({
                    "Problem": prob.upper(), "Dim": dim, "Algorithm": a,
                    "Shapiro_W": sw_stat, "Shapiro_p": sw_p,
                    "Normal_005": (sw_p > 0.05) if not np.isnan(sw_p) else False,
                })

        valid_groups = [samples[a] for a in algos if a in samples]
        if len(valid_groups) >= 2:
            try:
                _, lev_p = stats.levene(*valid_groups)
            except Exception:
                lev_p = np.nan
            try:
                kw_stat, kw_p = stats.kruskal(*valid_groups)
            except Exception:
                kw_stat, kw_p = np.nan, 1.0
        else:
            lev_p, kw_stat, kw_p = np.nan, np.nan, 1.0

        if control in samples and len(samples) >= 2:
            dunn_res = dunn_vs_control(samples, control=control)
            ctrl_vals = samples[control]
            for comp, d_info in dunn_res.items():
                other_vals = samples[comp]
                a12, mag = vargha_delaney_a12(ctrl_vals, other_vals)
                p_adj = d_info["p_holm"]

                if kw_p < 0.05 and p_adj < 0.05:
                    if d_info["Dunn_Z"] < 0:
                        verdict = "+"
                        wtl_summary[comp]["win"] += 1
                    elif d_info["Dunn_Z"] > 0:
                        verdict = "-"
                        wtl_summary[comp]["loss"] += 1
                    else:
                        verdict = "="
                        wtl_summary[comp]["tie"] += 1
                else:
                    verdict = "="
                    wtl_summary[comp]["tie"] += 1

                micro_rows.append({
                    "Suite": suite, "Problem": prob.upper(), "Dim": dim,
                    "Control": control, "Competitor": comp,
                    "Levene_p": lev_p, "KW_H": kw_stat, "KW_p": kw_p,
                    "Ctrl_MeanRank": d_info["Ctrl_MeanRank"],
                    "Comp_MeanRank": d_info["Comp_MeanRank"],
                    "Dunn_Z": d_info["Dunn_Z"],
                    "p_raw": d_info["p_raw"],
                    "p_holm": p_adj,
                    "Ctrl_Median": float(np.median(ctrl_vals)),
                    "Comp_Median": float(np.median(other_vals)),
                    "A12": a12, "Effect_Size": mag,
                    "Verdict": verdict,
                })

    df_assump = pd.DataFrame(assump_rows)
    df_micro = pd.DataFrame(micro_rows)

    # 5. Macro-level Friedman test + Nemenyi CD + Holm post-hoc across problem medians
    pivot_med = df_desc.pivot_table(
        index=["Suite", "Problem", "Dim"], columns="Algorithm", values="Median"
    )[algos].dropna()

    N_cases, k_algos = pivot_med.shape
    macro_rows = []
    cd_info = None
    if N_cases >= 2 and k_algos >= 3:
        rank_mat = np.apply_along_axis(stats.rankdata, 1, pivot_med.values)
        avg_ranks = np.mean(rank_mat, axis=0)
        f_stat, f_p = stats.friedmanchisquare(*[pivot_med[a].values for a in algos])

        q_alpha = NEMENYI_Q05.get(k_algos, 2.949)
        cd = q_alpha * np.sqrt(k_algos * (k_algos + 1) / (6.0 * N_cases))
        se = np.sqrt(k_algos * (k_algos + 1) / (6.0 * N_cases))

        ctrl_idx = algos.index(control)
        ctrl_rank = avg_ranks[ctrl_idx]
        z_scores, p_raw_holm, comp_list = [], [], []
        for i, a in enumerate(algos):
            if i == ctrl_idx:
                continue
            z = abs(avg_ranks[i] - ctrl_rank) / se
            p_two = 2.0 * (1.0 - stats.norm.cdf(z))
            z_scores.append(z)
            p_raw_holm.append(p_two)
            comp_list.append(a)
        p_adj_holm = holm_adjust(p_raw_holm)
        holm_map = {a: (z, pr, pa) for a, z, pr, pa in zip(comp_list, z_scores, p_raw_holm, p_adj_holm)}

        for i, a in enumerate(algos):
            z, pr, pa = holm_map.get(a, (0.0, np.nan, np.nan))
            wtl = wtl_summary.get(a, {"win": 0, "tie": 0, "loss": 0})
            macro_rows.append({
                "Algorithm": a,
                "Avg_Rank": float(avg_ranks[i]),
                "N_Problems": N_cases,
                "Friedman_Chi2": float(f_stat),
                "Friedman_p": float(f_p),
                "Nemenyi_CD_005": float(cd),
                "Holm_Z_vs_Ctrl": float(z),
                "Holm_p_raw": float(pr) if not np.isnan(pr) else np.nan,
                "Holm_p_adj": float(pa) if not np.isnan(pa) else np.nan,
                "Win_Tie_Loss_DunnHolm": f"{wtl['win']}/{wtl['tie']}/{wtl['loss']}" if a != control else "CONTROL",
            })
        cd_info = {"algos": algos, "avg_ranks": avg_ranks, "cd": cd, "n_cases": N_cases, "friedman_p": f_p}

    df_macro = pd.DataFrame(macro_rows).sort_values("Avg_Rank") if macro_rows else pd.DataFrame()

    return {
        "Raw_Data": df_sub,
        "Descriptive_Stats": df_desc,
        "Assumptions": df_assump,
        "Micro_Tests": df_micro,
        "Macro_Friedman": df_macro,
        "Best_Solutions": df_best_sol,
        "cd_info": cd_info,
    }


def save_excel_report(results_dict: dict, out_path: str) -> None:
    """Export statistical tables to a multi-sheet Excel workbook."""
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for sheet_name in [
            "Descriptive_Stats", "Macro_Friedman", "Macro_Friedman_Tier1",
            "Micro_Tests", "Assumptions", "Best_Solutions", "Raw_Data",
        ]:
            df = results_dict.get(sheet_name)
            if df is not None and len(df) > 0:
                df.to_excel(writer, sheet_name=sheet_name, index=False)
    print(f"[SAVED] Excel: {out_path}")


def plot_convergence_grid(conv_dir: str, suite: str, problems: list, dim: int, algos: list, title: str, out_base: str) -> None:
    """Plot a multi-panel grid of median convergence curves with MixFHO IQR bands."""
    ncols = 3
    nrows = int(np.ceil(len(problems) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.0 * nrows), dpi=300)
    axes = np.atleast_1d(axes).ravel()

    for ax_idx, prob in enumerate(problems):
        ax = axes[ax_idx]
        for algo in algos:
            pattern = (
                os.path.join(conv_dir, f"conv_{suite}_{prob}_D*_{algo}.npz")
                if dim is None
                else os.path.join(conv_dir, f"conv_{suite}_{prob}_D{dim}_{algo}.npz")
            )
            matches = glob.glob(pattern)
            if not matches:
                continue
            data = np.load(matches[0])
            fe_grid, curves = data["fe_grid"], data["curves"]
            med = np.median(curves, axis=0)
            q25, q75 = np.percentile(curves, [25, 75], axis=0)
            lw = 2.4 if algo == "MixFHO" else 1.3
            ls = "-" if algo == "MixFHO" else "--"
            ax.plot(fe_grid, np.maximum(med, 1e-12), label=algo, linewidth=lw, linestyle=ls)
            if algo == "MixFHO":
                ax.fill_between(fe_grid, np.maximum(q25, 1e-12), np.maximum(q75, 1e-12), alpha=0.18)

        ax.set_yscale("log")
        ax.set_title(prob.upper(), fontsize=11, fontweight="bold")
        ax.set_xlabel("Function Evaluations (FEs)")
        ax.set_ylabel("Median Fitness (log)")
        ax.grid(True, linestyle=":", alpha=0.5)
        if ax_idx == 0:
            ax.legend(fontsize=8, loc="best")

    for j in range(len(problems), len(axes)):
        axes[j].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_base + ".png", dpi=300)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"[SAVED] Figure: {out_base}.png/.pdf")


def plot_boxplots(df_sub: pd.DataFrame, problems: list, dim: int, algos: list, title: str, out_base: str) -> None:
    """Plot final-fitness distribution boxplots on a log scale."""
    ncols = 3
    nrows = int(np.ceil(len(problems) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.0 * nrows), dpi=300)
    axes = np.atleast_1d(axes).ravel()

    for ax_idx, prob in enumerate(problems):
        ax = axes[ax_idx]
        sub = df_sub[df_sub["problem"] == prob]
        if dim is not None:
            sub = sub[sub["dim"] == dim]

        box_data = [np.maximum(sub[sub["algorithm"] == a]["best_fitness"].values, 1e-12) for a in algos]
        ax.boxplot(box_data, showfliers=True)
        ax.set_xticks(range(1, len(algos) + 1))
        ax.set_xticklabels(algos)
        ax.set_yscale("log")
        ax.set_title(prob.upper(), fontsize=11, fontweight="bold")
        ax.set_ylabel("Final Fitness (log)")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    for j in range(len(problems), len(axes)):
        axes[j].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_base + ".png", dpi=300)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"[SAVED] Figure: {out_base}.png/.pdf")


def plot_ecdf_rld(conv_dir: str, problems: list, dim: int, algos: list, out_base: str) -> None:
    """Plot aggregated Empirical Cumulative Distribution Function / Run-Length Distribution."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)

    targets_per_prob = {}
    fe_grid_ref = None
    for prob in problems:
        all_finals = []
        for algo in algos:
            path = os.path.join(conv_dir, f"conv_tier1_mvop_{prob}_D{dim}_{algo}.npz")
            if os.path.exists(path):
                d = np.load(path)
                fe_grid_ref = d["fe_grid"]
                all_finals.append(d["curves"][:, -1])
        if all_finals:
            flat = np.concatenate(all_finals)
            lo = max(1e-6, float(np.percentile(flat, 10)))
            hi = max(lo * 10.0, float(np.percentile(flat, 80)))
            targets_per_prob[prob] = np.geomspace(lo, hi, 10)

    if fe_grid_ref is None:
        return

    for algo in algos:
        solved_fracs = []
        for prob in problems:
            path = os.path.join(conv_dir, f"conv_tier1_mvop_{prob}_D{dim}_{algo}.npz")
            if not os.path.exists(path) or prob not in targets_per_prob:
                continue
            curves = np.load(path)["curves"]
            targets = targets_per_prob[prob]
            hit = (curves[:, :, None] <= targets[None, None, :]).mean(axis=(0, 2))
            solved_fracs.append(hit)

        if solved_fracs:
            ecdf = np.mean(solved_fracs, axis=0)
            lw = 2.5 if algo == "MixFHO" else 1.4
            ls = "-" if algo == "MixFHO" else "--"
            ax.plot(fe_grid_ref, ecdf, label=algo, linewidth=lw, linestyle=ls)

    ax.set_title(f"Relative ECDF / Run-Length Distribution (D={dim}, 6 MVOPs)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Function Evaluations (FEs)")
    ax.set_ylabel("Proportion of Solved Targets")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_base + ".png", dpi=300)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"[SAVED] Figure: {out_base}.png/.pdf")


def plot_cd_diagram(cd_info: dict, title: str, out_base: str) -> None:
    """Plot Friedman-Nemenyi Critical Difference (CD) diagram (Demsar, 2006)."""
    if cd_info is None:
        return
    algos = cd_info["algos"]
    ranks = cd_info["avg_ranks"]
    cd = cd_info["cd"]

    order = np.argsort(ranks)
    s_algos = [algos[i] for i in order]
    s_ranks = ranks[order]
    k = len(s_algos)

    fig, ax = plt.subplots(figsize=(8.0, 3.6), dpi=300)
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    y_axis = 0.72
    ax.hlines(y_axis, 1, k, color="black", linewidth=1.2)
    for r in range(1, k + 1):
        ax.vlines(r, y_axis - 0.025, y_axis + 0.025, color="black", linewidth=1.0)
        ax.text(r, y_axis + 0.045, str(r), ha="center", va="bottom", fontsize=9)

    ax.hlines(0.90, 1.0, 1.0 + cd, color="red", linewidth=2.0)
    ax.vlines([1.0, 1.0 + cd], 0.88, 0.92, color="red", linewidth=1.5)
    ax.text(
        1.0 + cd / 2.0, 0.93,
        f"CD = {cd:.2f} (N={cd_info['n_cases']}, p={cd_info['friedman_p']:.2e})",
        ha="center", va="bottom", fontsize=9, color="red", fontweight="bold",
    )

    half = (k + 1) // 2
    for idx in range(half):
        y_pos = 0.56 - idx * 0.12
        ax.plot([s_ranks[idx], s_ranks[idx], 0.7], [y_axis, y_pos, y_pos], color="black", linewidth=0.9)
        weight = "bold" if s_algos[idx] == "MixFHO" else "normal"
        ax.text(0.65, y_pos, f"{s_algos[idx]} ({s_ranks[idx]:.2f})", ha="right", va="center", fontsize=9, fontweight=weight)

    for idx in range(half, k):
        y_pos = 0.56 - (k - 1 - idx) * 0.12
        ax.plot([s_ranks[idx], s_ranks[idx], k + 0.3], [y_axis, y_pos, y_pos], color="black", linewidth=0.9)
        weight = "bold" if s_algos[idx] == "MixFHO" else "normal"
        ax.text(k + 0.35, y_pos, f"{s_algos[idx]} ({s_ranks[idx]:.2f})", ha="left", va="center", fontsize=9, fontweight=weight)

    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and (s_ranks[j + 1] - s_ranks[i]) <= cd:
            j += 1
        if j > i:
            if not cliques or j > cliques[-1][1]:
                cliques.append((i, j))

    for c_idx, (i, j) in enumerate(cliques):
        y_c = y_axis - 0.06 - c_idx * 0.045
        ax.hlines(y_c, s_ranks[i], s_ranks[j], color="navy", linewidth=3.0)

    ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
    fig.tight_layout()
    fig.savefig(out_base + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(out_base + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Figure: {out_base}.png/.pdf")


def main():
    parser = argparse.ArgumentParser(
        description="Tier 1 & Tier 2 Statistical Analysis (KW + Dunn-Holm + A12 + Friedman) and 300-DPI Plotting"
    )
    parser.add_argument(
        "--in-dir", type=str, default="outputs_benchmarks",
        help="Input directory produced by run_benchmarks.py (default: outputs_benchmarks)",
    )
    args = parser.parse_args()

    raw_files = sorted(glob.glob(os.path.join(args.in_dir, "results_raw", "*.csv")))
    if not raw_files:
        raise FileNotFoundError(f"No CSV result files found in '{args.in_dir}/results_raw/'.")

    df_master = pd.concat([pd.read_csv(f) for f in raw_files], ignore_index=True)
    master_csv = os.path.join(args.in_dir, "Master_Results.csv")
    df_master.to_csv(master_csv, index=False)
    print(f"[MERGED] {len(raw_files)} files -> {len(df_master)} rows ({master_csv})")

    fig_dir = os.path.join(args.in_dir, "figures")
    conv_dir = os.path.join(args.in_dir, "convergence_raw")
    os.makedirs(fig_dir, exist_ok=True)

    # 1. Internal Ablation Study (Tier 1: D=20 & D=30, 6 FHO variants)
    df_t1 = df_master[df_master["suite"] == "tier1_mvop"]
    res_abl = run_statistical_suite(df_t1, ABLATION_ALGOS, control="MixFHO")
    save_excel_report(res_abl, os.path.join(args.in_dir, "Results_Ablation.xlsx"))

    # 2. External Comparative Study (Tier 1 + Tier 2, 7 algorithms)
    res_comp = run_statistical_suite(df_master, COMPARATIVE_ALGOS, control="MixFHO")
    res_comp_t1 = run_statistical_suite(df_t1, COMPARATIVE_ALGOS, control="MixFHO")
    res_comp["Macro_Friedman_Tier1"] = res_comp_t1["Macro_Friedman"]
    save_excel_report(res_comp, os.path.join(args.in_dir, "Results_Comparative.xlsx"))

    # 3. Generate all 300-DPI publication figures (PNG + PDF)
    for d in [20, 30]:
        plot_convergence_grid(
            conv_dir, "tier1_mvop", TIER1_ORDER, d, ABLATION_ALGOS,
            f"Ablation Study Convergence (D={d})", os.path.join(fig_dir, f"conv_ablation_D{d}"),
        )
        plot_convergence_grid(
            conv_dir, "tier1_mvop", TIER1_ORDER, d, COMPARATIVE_ALGOS,
            f"Comparative Study Convergence (D={d})", os.path.join(fig_dir, f"conv_comparative_D{d}"),
        )
        plot_boxplots(
            df_t1, TIER1_ORDER, d, COMPARATIVE_ALGOS,
            f"Final Fitness Distribution (D={d})", os.path.join(fig_dir, f"boxplot_comparative_D{d}"),
        )
        plot_ecdf_rld(conv_dir, TIER1_ORDER, d, COMPARATIVE_ALGOS, os.path.join(fig_dir, f"ecdf_comparative_D{d}"))

    df_t2 = df_master[df_master["suite"] == "tier2_eng"]
    if len(df_t2) > 0:
        plot_convergence_grid(
            conv_dir, "tier2_eng", TIER2_ORDER, None, COMPARATIVE_ALGOS,
            "Engineering MVOPs Convergence", os.path.join(fig_dir, "conv_engineering"),
        )
        plot_boxplots(
            df_t2, TIER2_ORDER, None, COMPARATIVE_ALGOS,
            "Engineering MVOPs Distribution", os.path.join(fig_dir, "boxplot_engineering"),
        )

    plot_cd_diagram(
        res_abl["cd_info"], "Critical Difference Diagram — Ablation Study (alpha=0.05)",
        os.path.join(fig_dir, "cd_diagram_ablation"),
    )
    plot_cd_diagram(
        res_comp["cd_info"], "Critical Difference Diagram — Comparative Study (alpha=0.05)",
        os.path.join(fig_dir, "cd_diagram_comparative"),
    )

    print("\n=== DONE: All Tier 1 & Tier 2 Excel reports and 300-DPI figures generated ===")


if __name__ == "__main__":
    main()
