"""
Tier 1 & Tier 2 Benchmark Experiment Runner for MixFHO.

Executes the full 141-task experimental matrix covering:
  - Tier 1 (Artificial MVOPs, D=20 and D=30): 6 functions x 10 unique algorithms (120 tasks),
    spanning both the 6-variant internal ablation ladder and 7-algorithm external comparison.
  - Tier 2 (Constrained Engineering MVOPs): 3 problems (PVD-D, CSD, WBD-B) x 7 algorithms (21 tasks).

Designed for standard multi-core workstations and personal computers with built-in
parallel execution (`--n-workers`), strict FE-budget clamping, and automatic resume
(completed tasks are skipped unless `--overwrite` is passed).

Author / Contact:
    Abduh Riski (riski.fmipa@unej.ac.id, abduhriski@gmail.com)
"""

import os
import json
import time
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from mealpy import FloatVar

from mvop_benchmarks import MVOPBenchmark, OHEBenchmarkWrapper, BENCHMARK_DOMAINS
from engineering_benchmarks import EngineeringMVOP, EngOHEWrapper
from competitors import get_ablation_algos, get_comparative_algos


class EvalTracker:
    """
    Objective wrapper recording best-so-far fitness strictly within `<= max_fes`.

    Enables fair convergence-curve and ECDF interpolation across algorithms with
    different per-epoch evaluation counts.
    """

    def __init__(self, obj_func, max_fes: int) -> None:
        self.obj_func = obj_func
        self.max_fes = int(max_fes)
        self.fe_count = 0
        self.best_val = np.inf
        self.best_sol = None
        self.fe_marks = []
        self.val_marks = []

    def __call__(self, x: np.ndarray) -> float:
        val = float(self.obj_func(x))
        self.fe_count += 1
        # Strictly clamp best-so-far tracking to <= max_fes (prevents end-of-epoch overshoot bias)
        if self.fe_count <= self.max_fes and val < self.best_val:
            self.best_val = val
            self.best_sol = np.asarray(x, dtype=float).copy()
            self.fe_marks.append(self.fe_count)
            self.val_marks.append(val)
        return val

    def interpolate_curve(self, fe_grid: np.ndarray) -> np.ndarray:
        """Interpolate the step-wise best-so-far convergence trajectory onto `fe_grid`."""
        if not self.fe_marks:
            return np.full_like(fe_grid, np.inf, dtype=float)
        marks = np.asarray(self.fe_marks, dtype=float)
        vals = np.asarray(self.val_marks, dtype=float)
        idx = np.searchsorted(marks, fe_grid, side="right") - 1
        idx = np.clip(idx, 0, len(vals) - 1)
        return vals[idx]


def build_task_manifest() -> list:
    """
    Construct the deduplicated list of 141 Tier 1 and Tier 2 benchmark tasks:
      - Tier 1 (D=20 & D=30): 6 functions x 10 unique algorithms = 120 tasks.
      - Tier 2 (Engineering): 3 problems x 7 comparative algorithms = 21 tasks.
    """
    tasks = []

    tier1_configs = [
        {"dim": 20, "n_real": 10, "n_ord": 5, "n_cat": 5, "n_levels": 10, "max_fes": 50_000},
        {"dim": 30, "n_real": 15, "n_ord": 8, "n_cat": 7, "n_levels": 10, "max_fes": 50_000},
    ]
    tier1_algos = [
        "MixFHO", "MixFHO-NumDist", "MixFHO-RandTerr", "FHO-SI-Round",
        "FHO-Round", "FHO-OHE", "GA", "PSO", "GWO", "DEmv",
    ]
    for cfg in tier1_configs:
        for fname in BENCHMARK_DOMAINS.keys():
            for algo in tier1_algos:
                tasks.append({
                    "suite": "tier1_mvop",
                    "problem": fname,
                    "dim": cfg["dim"],
                    "n_real": cfg["n_real"],
                    "n_ord": cfg["n_ord"],
                    "n_cat": cfg["n_cat"],
                    "n_levels": cfg["n_levels"],
                    "max_fes": cfg["max_fes"],
                    "pop_size": 30,
                    "algorithm": algo,
                })

    eng_configs = [
        {"problem": "pvd_d", "max_fes": 30_000},
        {"problem": "csd",   "max_fes": 20_000},
        {"problem": "wbd_b", "max_fes": 20_000},
    ]
    tier2_algos = ["MixFHO", "FHO-Round", "FHO-OHE", "GA", "PSO", "GWO", "DEmv"]
    for ecfg in eng_configs:
        for algo in tier2_algos:
            tasks.append({
                "suite": "tier2_eng",
                "problem": ecfg["problem"],
                "dim": -1,  # Populated dynamically from EngineeringMVOP
                "n_real": -1,
                "n_ord": -1,
                "n_cat": -1,
                "n_levels": -1,
                "max_fes": ecfg["max_fes"],
                "pop_size": 30,
                "algorithm": algo,
            })

    return tasks


def get_algo_builder(algo_name: str, var_types: list, pop_size: int):
    """Look up an optimizer builder and its OHE flag across ablation and comparative registries."""
    all_algos = {}
    all_algos.update(get_ablation_algos(var_types, pop_size=pop_size))
    all_algos.update(get_comparative_algos(var_types, pop_size=pop_size))
    if algo_name not in all_algos:
        raise ValueError(f"Unknown algorithm: '{algo_name}'.")
    return all_algos[algo_name]


def execute_task(
    task_id: int,
    task: dict,
    out_dir: str,
    n_runs: int = 30,
    override_max_fes: int = None,
    overwrite: bool = False,
) -> str:
    """Execute `n_runs` independent seeded runs for a single benchmark task and save CSV + NPZ."""
    raw_dir = os.path.join(out_dir, "results_raw")
    conv_dir = os.path.join(out_dir, "convergence_raw")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(conv_dir, exist_ok=True)

    max_fes = override_max_fes if override_max_fes is not None else task["max_fes"]
    pop_size = task["pop_size"]
    algo_name = task["algorithm"]

    if task["suite"] == "tier1_mvop":
        bench = MVOPBenchmark(
            func_name=task["problem"],
            n_real=task["n_real"],
            n_ord=task["n_ord"],
            n_cat=task["n_cat"],
            n_levels=task["n_levels"],
            instance_seed=2026,
        )
        ohe_bench = OHEBenchmarkWrapper(bench)
        var_types = bench.var_types
        dim_actual = bench.dim
        n_real, n_ord, n_cat, n_levels = bench.n_real, bench.n_ord, bench.n_cat, bench.n_levels
        eval_std, lb_std, ub_std = bench.evaluate, bench.lb, bench.ub
        eval_ohe, lb_ohe, ub_ohe = ohe_bench.evaluate, ohe_bench.lb, ohe_bench.ub
    else:
        eng = EngineeringMVOP(task["problem"])
        ohe_eng = EngOHEWrapper(eng)
        var_types = eng.var_types
        dim_actual = eng.dim
        n_real = sum(1 for t in var_types if t == "real")
        n_ord = sum(1 for t in var_types if t == "ordinal")
        n_cat = sum(1 for t in var_types if t == "categorical")
        n_levels = -1
        eval_std, lb_std, ub_std = eng.evaluate, eng.lb, eng.ub
        eval_ohe, lb_ohe, ub_ohe = ohe_eng.evaluate, ohe_eng.lb, ohe_eng.ub

    csv_path = os.path.join(raw_dir, f"task_{task_id:03d}_{task['problem']}_D{dim_actual}_{algo_name}.csv")
    npz_path = os.path.join(conv_dir, f"conv_{task['suite']}_{task['problem']}_D{dim_actual}_{algo_name}.npz")

    # Auto-resume: skip if outputs for this task already exist
    if (not overwrite) and os.path.exists(csv_path) and os.path.exists(npz_path):
        return (
            f"[SKIP] Task {task_id:03d} | {task['suite']} | {task['problem']} (D={dim_actual}) | "
            f"{algo_name:15s} (already completed)"
        )

    builder, use_ohe = get_algo_builder(algo_name, var_types, pop_size=pop_size)
    base_eval = eval_ohe if use_ohe else eval_std
    lb = lb_ohe if use_ohe else lb_std
    ub = ub_ohe if use_ohe else ub_std

    fe_grid = np.linspace(pop_size, max_fes, 100, dtype=int)
    curves = np.zeros((n_runs, len(fe_grid)), dtype=float)
    records = []

    for run_id in range(1, n_runs + 1):
        tracker = EvalTracker(base_eval, max_fes=max_fes)
        prob = {
            "obj_func": tracker,
            "bounds": FloatVar(lb=lb, ub=ub),
            "minmax": "min",
            "log_to": None,
        }

        t0 = time.perf_counter()
        model = builder()
        best = model.solve(prob, termination={"max_fe": max_fes}, seed=run_id)
        elapsed = time.perf_counter() - t0

        sol = tracker.best_sol if tracker.best_sol is not None else np.asarray(best.solution, dtype=float)
        best_fit = float(tracker.best_val) if np.isfinite(tracker.best_val) else float(best.target.fitness)

        if task["suite"] == "tier2_eng":
            raw_obj, cv, is_feas = (
                ohe_eng.evaluate_detailed(sol) if use_ohe else eng.evaluate_detailed(sol)
            )
            decoded_sol = ohe_eng.decode(sol) if use_ohe else sol
        else:
            raw_obj = best_fit
            cv = 0.0
            is_feas = True
            decoded_sol = ohe_bench.decode(sol) if use_ohe else sol

        curves[run_id - 1] = tracker.interpolate_curve(fe_grid)
        records.append({
            "task_id": task_id,
            "suite": task["suite"],
            "problem": task["problem"],
            "dim": dim_actual,
            "n_real": n_real,
            "n_ord": n_ord,
            "n_cat": n_cat,
            "n_levels": n_levels,
            "max_fes": max_fes,
            "pop_size": pop_size,
            "algorithm": algo_name,
            "run_id": run_id,
            "seed": run_id,
            "best_fitness": best_fit,
            "raw_obj": float(raw_obj),
            "cv": float(cv),
            "is_feasible": int(is_feas),
            "runtime_sec": float(elapsed),
            "actual_fes": int(min(tracker.fe_count, max_fes)),
            "raw_fes": int(tracker.fe_count),
            "best_solution_json": json.dumps([round(float(v), 6) for v in decoded_sol]),
        })

    pd.DataFrame(records).to_csv(csv_path, index=False)
    np.savez_compressed(npz_path, fe_grid=fe_grid, curves=curves)

    return (
        f"[DONE] Task {task_id:03d} | {task['suite']} | {task['problem']} (D={dim_actual}) | "
        f"{algo_name:15s} | Median={np.median([r['best_fitness'] for r in records]):.6g} | "
        f"AvgTime={np.mean([r['runtime_sec'] for r in records]):.2f}s"
    )


def _worker_run_task(cfg: dict) -> str:
    """Multiprocessing worker restricting BLAS to 1 thread per process to prevent contention."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    return execute_task(
        task_id=cfg["task_id"],
        task=cfg["task"],
        out_dir=cfg["out_dir"],
        n_runs=cfg["n_runs"],
        override_max_fes=cfg["override_max_fes"],
        overwrite=cfg["overwrite"],
    )


def run_task_batch(
    task_indices: list,
    tasks: list,
    out_dir: str,
    n_runs: int,
    n_workers: int = 1,
    override_max_fes: int = None,
    overwrite: bool = False,
) -> None:
    """Run a batch of benchmark tasks sequentially or across `n_workers` spawned processes."""
    total = len(task_indices)
    t_start = time.perf_counter()
    print(
        f"[START] Running {total} tasks | Runs={n_runs} | Workers={n_workers} | Out={out_dir}",
        flush=True,
    )

    if n_workers <= 1 or total <= 1:
        for done_cnt, tid in enumerate(task_indices, start=1):
            msg = execute_task(
                tid, tasks[tid], out_dir=out_dir, n_runs=n_runs,
                override_max_fes=override_max_fes, overwrite=overwrite,
            )
            print(f"[{done_cnt:03d}/{total:03d}] {msg}", flush=True)
    else:
        cfgs = [
            {
                "task_id": tid,
                "task": tasks[tid],
                "out_dir": out_dir,
                "n_runs": n_runs,
                "override_max_fes": override_max_fes,
                "overwrite": overwrite,
            }
            for tid in task_indices
        ]
        ctx = mp.get_context("spawn")
        done_cnt = 0
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futures = {ex.submit(_worker_run_task, c): c["task_id"] for c in cfgs}
            for fut in as_completed(futures):
                done_cnt += 1
                tid = futures[fut]
                try:
                    msg = fut.result()
                    print(f"[{done_cnt:03d}/{total:03d}] {msg}", flush=True)
                except Exception as exc:
                    print(f"[{done_cnt:03d}/{total:03d}] [ERROR] Task {tid:03d} failed: {exc}", flush=True)

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    print(f"[FINISHED] {total} tasks completed in {elapsed_min:.2f} min.", flush=True)


def main():
    default_workers = max(1, min(4, (os.cpu_count() or 2) - 1))
    parser = argparse.ArgumentParser(
        description="Tier 1 & Tier 2 Benchmark Runner for MixFHO (Synthetic MVOPs & Engineering Designs)"
    )
    parser.add_argument("--list-tasks", action="store_true", help="List all 141 benchmark tasks and exit")
    parser.add_argument("--task-id", type=int, default=None, help="Run a single task by index (0..140)")
    parser.add_argument("--task-start", type=int, default=None, help="Start task index (inclusive)")
    parser.add_argument("--task-end", type=int, default=None, help="End task index (inclusive)")
    parser.add_argument("--all", action="store_true", help="Run all 141 Tier 1 & Tier 2 benchmark tasks")
    parser.add_argument("--smoke-test", action="store_true", help="Quick local smoke test (2 runs, 2000 FEs on all tasks)")
    parser.add_argument("--n-runs", type=int, default=30, help="Number of independent seeded runs (default: 30)")
    parser.add_argument(
        "--n-workers", type=int, default=default_workers,
        help=f"Number of parallel CPU workers (default: {default_workers})",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing results instead of auto-resuming")
    parser.add_argument("--out-dir", type=str, default="outputs_benchmarks", help="Output directory (default: outputs_benchmarks)")
    args = parser.parse_args()

    tasks = build_task_manifest()
    if args.list_tasks:
        print(f"Total tasks: {len(tasks)} (indices: 0-{len(tasks) - 1})")
        for idx, t in enumerate(tasks):
            print(f"{idx:03d}: {t['suite']:10s} | {t['problem']:10s} | D={t['dim']:2d} | {t['algorithm']}")
        return

    if args.smoke_test:
        print("=== SMOKE TEST MODE (2 runs, MaxFEs=2,000) ===", flush=True)
        run_task_batch(
            list(range(len(tasks))), tasks,
            out_dir=args.out_dir + "_smoke", n_runs=2,
            n_workers=args.n_workers, override_max_fes=2000, overwrite=args.overwrite,
        )
        return

    if args.task_id is not None:
        msg = execute_task(
            args.task_id, tasks[args.task_id], out_dir=args.out_dir,
            n_runs=args.n_runs, overwrite=args.overwrite,
        )
        print(msg, flush=True)
    elif args.task_start is not None or args.task_end is not None:
        start = 0 if args.task_start is None else max(0, args.task_start)
        end = len(tasks) - 1 if args.task_end is None else min(len(tasks) - 1, args.task_end)
        run_task_batch(
            list(range(start, end + 1)), tasks,
            out_dir=args.out_dir, n_runs=args.n_runs,
            n_workers=args.n_workers, overwrite=args.overwrite,
        )
    elif args.all:
        run_task_batch(
            list(range(len(tasks))), tasks,
            out_dir=args.out_dir, n_runs=args.n_runs,
            n_workers=args.n_workers, overwrite=args.overwrite,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
