"""
Tier 3 Real-World LSTM Hyperparameter Optimization (HPO) Runner for MixFHO.

Optimizes a 6-dimensional mixed-variable LSTM daily rainfall forecasting pipeline on
the BMKG Malang meteorological dataset (`bmkg_processed/bmkg_malang_2015_2026_clean_lstm.csv`):
  - x0 (real)        : log10(learning_rate) in [-4.0, -1.0] -> lr in [1e-4, 1e-1]
  - x1 (real)        : dropout rate in [0.0, 0.5]
  - x2 (ordinal)     : LSTM hidden units in {4, 5, ..., 128}
  - x3 (ordinal)     : batch size in {16, 32, 64, 128}
  - x4 (categorical) : 12 nominal activation functions (including Elliott family
                       from Farzad et al., 2019)
  - x5 (categorical) : 8 nominal Keras optimizers (12 x 8 = 96 categorical combinations;
                       24D for the One-Hot Encoded `FHO-OHE` baseline)

Uses an asymmetric hydrological composite objective:
    F_comp = 0.2 * NRMSE_b + 0.3 * ((1 - rho) / 2) + 0.5 * (1 - NNSE)
with scale- and shift-invariant Bounded NRMSE (`RMSE / (RMSE + sigma_y)`), Spearman
rank correlation (`rho`), and Normalized Nash-Sutcliffe Efficiency (`NNSE`).

Each independent run executes inside an isolated spawned OS process that exits
immediately after saving its CSV and NPZ artifacts, returning all TensorFlow memory
to the OS and preventing out-of-memory failures on general-purpose machines.

Author / Contact:
    Abduh Riski (riski.fmipa@unej.ac.id, abduhriski@gmail.com)
"""

import os
import gc
import json
import time
import queue
import argparse
import warnings
from collections import deque
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

FEATURE_COLS = ["TAVG", "RH_AVG", "RR", "SS", "FF_AVG"]
TARGET_COL = "RR"
BATCH_SIZES = [16, 32, 64, 128]

# 12 interleaved nominal activation functions (no ordinal ordering), including the
# Elliott & sigmoidal family from Farzad, Mashayekhi, & Hassanpour (2019),
# Neural Computing and Applications 31:2507-2521 (Table 1: #8, #14, #15, #22).
ACTIVATIONS = [
    "sigmoid",
    "relu",
    "elliott",
    "tanh",
    "elu",
    "modified_elliott",
    "softplus",
    "selu",
    "softsign",
    "swish",
    "rootsig",
    "gelu",
]

# 8 interleaved universal Keras optimizers (compatible with TF 2.x and Keras 3.x)
OPTIMIZERS = [
    "sgd",
    "adam",
    "adagrad",
    "rmsprop",
    "adadelta",
    "nadam",
    "ftrl",
    "adamax",
]

TIER3_ALGOS = ["MixFHO", "DEmv", "GA", "PSO", "GWO", "FHO-Round", "FHO-OHE"]


def calc_maape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact MAAPE (Kim & Kim, 2016) using arctan2 (well-defined at y_true == 0 without epsilon)."""
    y_true = np.asarray(y_true, dtype=float).flatten()
    y_pred = np.asarray(y_pred, dtype=float).flatten()
    return float(np.mean(np.arctan2(np.abs(y_true - y_pred), np.abs(y_true))))


def compute_hydro_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights=(0.2, 0.3, 0.5),
    apply_rain_threshold: bool = True,
) -> dict:
    """
    Compute hydrological evaluation metrics and the bounded composite fitness in [0, 1]:
        F_comp = alpha * NRMSE_b + beta * ((1 - rho) / 2) + gamma * (1 - NNSE)

    where:
      - NRMSE_b = RMSE / (RMSE + sigma_y) = RSR / (1 + RSR) in [0, 1), derived from
        Moriasi et al. (2007) RSR = RMSE / sigma_y (scale- and shift-invariant).
      - rho is Spearman's rank correlation coefficient.
      - NNSE = 1 / (2 - NSE) is Normalized Nash-Sutcliffe Efficiency (Nossent & Bauwens, 2012).
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if apply_rain_threshold:
        # BMKG dry-day / trace rainfall threshold (< 0.1 mm -> 0.0 mm)
        y_pred = np.where(y_pred < 0.1, 0.0, y_pred)

    if not np.all(np.isfinite(y_pred)):
        return {
            "fitness": 1.0, "nrmse": 1.0, "rsr": 999.0, "maape": float(np.pi / 2),
            "spearman": -1.0, "nse": -999.0, "nnse": 0.0, "rmse": 999.0, "mae": 999.0,
        }

    # 1. Scale- and shift-invariant Bounded NRMSE based on RSR
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    sigma_y = float(np.std(y_true))
    if sigma_y > 1e-12:
        rsr = float(rmse / sigma_y)
        nrmse = float(rmse / (rmse + sigma_y))
    else:
        rsr = 0.0 if rmse < 1e-12 else 999.0
        nrmse = 0.0 if rmse < 1e-12 else 1.0
    c_nrmse = float(np.clip(nrmse, 0.0, 1.0))

    # Secondary diagnostic metric (excluded from fitness to avoid zero-collapse bias)
    maape = calc_maape(y_true, y_pred)

    # 2. Spearman rank correlation rho in [-1, 1] -> cost in [0, 1]
    if np.std(y_pred) < 1e-12 or sigma_y < 1e-12:
        rho = 0.0
        c_rho = 1.0  # Full penalty for constant-prediction collapse
    else:
        rho_val, _ = stats.spearmanr(y_true, y_pred)
        rho = 0.0 if np.isnan(rho_val) else float(rho_val)
        c_rho = float(np.clip((1.0 - rho) / 2.0, 0.0, 1.0))

    # 3. Nash-Sutcliffe Efficiency (NSE) and Normalized NSE (NNSE)
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    num = float(np.sum((y_true - y_pred) ** 2))
    nse = float(1.0 - num / denom) if denom > 0 else -10.0
    nnse = float(1.0 / (2.0 - min(nse, 1.0)))
    c_nnse = float(np.clip(1.0 - nnse, 0.0, 1.0))

    w1, w2, w3 = weights
    fitness = float(w1 * c_nrmse + w2 * c_rho + w3 * c_nnse)

    return {
        "fitness": fitness, "nrmse": nrmse, "rsr": rsr, "maape": maape,
        "spearman": rho, "nse": nse, "nnse": nnse, "rmse": rmse, "mae": mae,
    }


def load_and_window_bmkg(csv_path: str, time_steps: int = 14) -> dict:
    """
    Load the cleaned BMKG Malang dataset, fit MinMaxScaler strictly on the training
    partition (preventing data leakage), and build sliding windows that never cross
    long missing-data gaps.
    """
    df = pd.read_csv(csv_path, parse_dates=["TANGGAL"]).sort_values("TANGGAL").reset_index(drop=True)

    train_valid = (df["split"] == "train") & (df["is_long_gap"] == 0)
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    scaler_X.fit(df.loc[train_valid, FEATURE_COLS].values)
    scaler_y.fit(df.loc[train_valid, [TARGET_COL]].values)

    X_all = np.full((len(df), len(FEATURE_COLS)), np.nan, dtype=np.float32)
    y_all = np.full((len(df),), np.nan, dtype=np.float32)
    valid_mask = (df["is_long_gap"] == 0) & df[FEATURE_COLS].notna().all(axis=1)

    X_all[valid_mask] = scaler_X.transform(df.loc[valid_mask, FEATURE_COLS].values)
    y_all[valid_mask] = scaler_y.transform(df.loc[valid_mask, [TARGET_COL]].values).ravel()
    y_raw = df[TARGET_COL].values.astype(np.float32)
    splits = df["split"].values
    dates = df["TANGGAL"].dt.strftime("%Y-%m-%d").values

    out = {}
    for sp in ["train", "val", "test"]:
        X_list, y_list, y_raw_list, d_list = [], [], [], []
        for t in range(time_steps, len(df)):
            if splits[t] != sp:
                continue
            if not valid_mask.iloc[t] or not valid_mask.iloc[t - time_steps : t].all():
                continue
            X_list.append(X_all[t - time_steps : t])
            y_list.append(y_all[t])
            y_raw_list.append(y_raw[t])
            d_list.append(dates[t])

        out[sp] = {
            "X": np.asarray(X_list, dtype=np.float32),
            "y": np.asarray(y_list, dtype=np.float32),
            "y_raw": np.asarray(y_raw_list, dtype=np.float32),
            "dates": np.asarray(d_list),
        }

    out["scaler_y"] = scaler_y
    return out


def decode_ohe_vector(x_ohe: np.ndarray) -> np.ndarray:
    """Decode a 24D One-Hot Encoded vector (4 + |ACTIVATIONS| + |OPTIMIZERS|) to 6D."""
    x_ohe = np.asarray(x_ohe, dtype=float)
    n_act = len(ACTIVATIONS)
    n_opt = len(OPTIMIZERS)
    act_idx = float(np.argmax(x_ohe[4 : 4 + n_act]))
    opt_idx = float(np.argmax(x_ohe[4 + n_act : 4 + n_act + n_opt]))
    return np.concatenate([x_ohe[:4], [act_idx, opt_idx]])


def decode_hparams_vector(x: np.ndarray) -> dict:
    """Decode a 6D mixed-variable decision vector into an LSTM hyperparameter dictionary."""
    x = np.asarray(x, dtype=float)
    return {
        "learning_rate": float(10.0 ** np.clip(x[0], -4.0, -1.0)),
        "dropout": float(np.clip(x[1], 0.0, 0.5)),
        "units": int(np.clip(np.rint(x[2]), 4, 128)),
        "batch_size": BATCH_SIZES[int(np.clip(np.rint(x[3]), 0, len(BATCH_SIZES) - 1))],
        "activation": ACTIVATIONS[int(np.clip(np.rint(x[4]), 0, len(ACTIVATIONS) - 1))],
        "optimizer": OPTIMIZERS[int(np.clip(np.rint(x[5]), 0, len(OPTIMIZERS) - 1))],
    }


def _get_activation_callable(name: str, tf):
    """
    Return a built-in Keras activation name or a pure-TensorFlow callable.

    Elliott & sigmoidal activations follow Farzad et al. (2019), Table 1:
      - elliott          (#8)  : f(x) = 0.5*x / (1 + |x|) + 0.5, range [0, 1]
      - modified_elliott (#14) : f(x) = x / sqrt(1 + x^2) + 0.5, range [-0.5, 1.5]
      - rootsig          (#15) : f(x) = x / (1 + sqrt(1 + x^2)) + 0.5, range [-0.5, 1.5]
    """
    if name == "elliott":
        return lambda x: 0.5 * x / (1.0 + tf.math.abs(x)) + 0.5
    if name == "modified_elliott":
        return lambda x: x / tf.math.sqrt(1.0 + tf.math.square(x)) + 0.5
    if name == "rootsig":
        return lambda x: x / (1.0 + tf.math.sqrt(1.0 + tf.math.square(x))) + 0.5
    if name == "swish":
        return lambda x: x * tf.math.sigmoid(x)
    if name == "gelu":
        # Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))) using tf.math.erf for broad TF 2.x safety
        return lambda x: 0.5 * x * (1.0 + tf.math.erf(x * 0.7071067811865475))
    return name


def _build_optimizer(name: str, lr: float):
    """Instantiate a universal Keras optimizer with gradient clipping (`clipnorm=1.0`)."""
    from tensorflow.keras.optimizers import (
        SGD, Adam, Adagrad, RMSprop, Adadelta, Nadam, Ftrl, Adamax,
    )

    if name == "sgd":
        return SGD(learning_rate=lr, momentum=0.9, clipnorm=1.0)
    if name == "adam":
        return Adam(learning_rate=lr, clipnorm=1.0)
    if name == "adagrad":
        return Adagrad(learning_rate=lr, clipnorm=1.0)
    if name == "rmsprop":
        return RMSprop(learning_rate=lr, clipnorm=1.0)
    if name == "adadelta":
        return Adadelta(learning_rate=lr, clipnorm=1.0)
    if name == "nadam":
        return Nadam(learning_rate=lr, clipnorm=1.0)
    if name == "ftrl":
        return Ftrl(learning_rate=lr, clipnorm=1.0)
    if name == "adamax":
        return Adamax(learning_rate=lr, clipnorm=1.0)
    raise ValueError(f"Unknown optimizer: '{name}'.")


def _output_paths(out_dir: str, algo_name: str, run_id: int) -> tuple:
    raw_dir = os.path.join(out_dir, "results_raw")
    conv_dir = os.path.join(out_dir, "convergence_raw")
    csv_path = os.path.join(raw_dir, f"lstm_{algo_name}_run{run_id:02d}.csv")
    npz_path = os.path.join(conv_dir, f"lstm_conv_{algo_name}_run{run_id:02d}.npz")
    return raw_dir, conv_dir, csv_path, npz_path


def run_single_worker(cfg: dict) -> str:
    """
    Execute one independent HPO run inside an isolated spawned OS process so all
    TensorFlow / oneDNN memory is released back to the OS upon completion.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["OMP_NUM_THREADS"] = str(cfg["threads_per_worker"])
    os.environ["OPENBLAS_NUM_THREADS"] = str(cfg["threads_per_worker"])
    os.environ["MKL_NUM_THREADS"] = str(cfg["threads_per_worker"])

    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Input, LSTM, Dropout, Dense
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.losses import Huber
    from mealpy import FloatVar
    from competitors import get_comparative_algos

    tf.config.threading.set_intra_op_parallelism_threads(cfg["threads_per_worker"])
    tf.config.threading.set_inter_op_parallelism_threads(1)

    algo_name = cfg["algorithm"]
    run_id = cfg["run_id"]
    out_dir = cfg["out_dir"]
    raw_dir, conv_dir, csv_path, npz_path = _output_paths(out_dir, algo_name, run_id)
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(conv_dir, exist_ok=True)

    # Auto-resume: skip if results for this run already exist
    if os.path.exists(csv_path) and os.path.exists(npz_path):
        return f"[SKIP] {algo_name:10s} | Run {run_id:02d} (already exists)"

    data = load_and_window_bmkg(cfg["data_csv"], time_steps=cfg["time_steps"])

    n_act = len(ACTIVATIONS)
    n_opt = len(OPTIMIZERS)
    var_types = ["real", "real", "ordinal", "ordinal", "categorical", "categorical"]
    # Interior-optimum bounds: lr in [1e-4, 1e-1] (log10 in [-4, -1]) and units in [4, 128]
    lb = np.array([-4.0, 0.0, 4.0, 0.0, 0.0, 0.0], dtype=float)
    ub = np.array(
        [-1.0, 0.5, 128.0, float(len(BATCH_SIZES) - 1), float(n_act - 1), float(n_opt - 1)],
        dtype=float,
    )
    lb_ohe = np.concatenate([lb[:4], np.zeros(n_act + n_opt, dtype=float)])
    ub_ohe = np.concatenate([ub[:4], np.ones(n_act + n_opt, dtype=float)])

    eval_seed = 1000 + run_id
    # Asymmetric hydrological risk weights: alpha=0.2 (NRMSE_b), beta=0.3 (rho), gamma=0.5 (NNSE)
    weights = (0.2, 0.3, 0.5)
    state = {
        "fe_count": 0, "best_val": np.inf, "best_sol": None,
        "fe_marks": [], "val_marks": [],
    }

    def build_and_train(hp: dict, return_test: bool = False) -> dict:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(eval_seed)

        n_steps = data["train"]["X"].shape[1]
        n_feats = data["train"]["X"].shape[2]

        opt = _build_optimizer(hp["optimizer"], hp["learning_rate"])
        act_fn = _get_activation_callable(hp["activation"], tf)

        model = Sequential([
            Input(shape=(n_steps, n_feats)),
            LSTM(units=hp["units"], activation=act_fn),
            Dropout(rate=hp["dropout"]),
            Dense(1, activation="linear"),
        ])
        # Huber loss (delta=0.1 on [0, 1] scaled target) preserves linear sensitivity to extreme rainfall
        model.compile(optimizer=opt, loss=Huber(delta=0.1))

        es = EarlyStopping(
            monitor="val_loss",
            patience=cfg["patience"],
            restore_best_weights=True,
            verbose=0,
        )
        model.fit(
            data["train"]["X"], data["train"]["y"],
            validation_data=(data["val"]["X"], data["val"]["y"]),
            epochs=cfg["max_epochs"],
            batch_size=hp["batch_size"],
            callbacks=[es],
            shuffle=True,
            verbose=0,
        )

        scaler_y = data["scaler_y"]
        # Direct call with training=False avoids tf.function retracing overhead from model.predict()
        val_pred_sc = model(data["val"]["X"], training=False).numpy()
        val_pred = scaler_y.inverse_transform(val_pred_sc).ravel()
        val_metrics = compute_hydro_metrics(data["val"]["y_raw"], val_pred, weights=weights)

        res = {"val": val_metrics}
        if return_test:
            test_pred_sc = model(data["test"]["X"], training=False).numpy()
            test_pred = scaler_y.inverse_transform(test_pred_sc).ravel()
            test_pred = np.where(test_pred < 0.1, 0.0, test_pred)
            test_metrics = compute_hydro_metrics(data["test"]["y_raw"], test_pred, weights=weights)
            res["test"] = test_metrics
            res["y_test_pred"] = test_pred.astype(np.float32)

        del model
        tf.keras.backend.clear_session()
        gc.collect()
        return res

    def eval_std(x: np.ndarray) -> float:
        state["fe_count"] += 1
        # Enforce strict FE budget cap across all algorithms
        if state["fe_count"] > cfg["max_fes"]:
            return 1.0
        hp = decode_hparams_vector(x)
        try:
            fit = build_and_train(hp, return_test=False)["val"]["fitness"]
        except Exception:
            fit = 1.0
        if fit < state["best_val"]:
            state["best_val"] = float(fit)
            state["best_sol"] = np.asarray(x, dtype=float).copy()
            state["fe_marks"].append(state["fe_count"])
            state["val_marks"].append(float(fit))
        return float(fit)

    def eval_ohe(x_ohe: np.ndarray) -> float:
        return eval_std(decode_ohe_vector(x_ohe))

    algos = get_comparative_algos(var_types, pop_size=cfg["pop_size"], max_epoch=10000)
    builder, use_ohe = algos[algo_name]

    prob = {
        "obj_func": eval_ohe if use_ohe else eval_std,
        "bounds": FloatVar(lb=lb_ohe if use_ohe else lb, ub=ub_ohe if use_ohe else ub),
        "minmax": "min",
        "log_to": None,
    }

    t0 = time.perf_counter()
    best_agent = builder().solve(prob, termination={"max_fe": cfg["max_fes"]}, seed=run_id)
    elapsed = time.perf_counter() - t0

    # Select best candidate strictly evaluated within <= max_fes
    if state["best_sol"] is not None:
        best_sol = state["best_sol"]
    else:
        best_sol = (
            decode_ohe_vector(best_agent.solution)
            if use_ohe
            else np.asarray(best_agent.solution, dtype=float)
        )
    best_hp = decode_hparams_vector(best_sol)

    final_eval = build_and_train(best_hp, return_test=True)
    val_m = final_eval["val"]
    test_m = final_eval["test"]

    fe_grid = np.linspace(cfg["pop_size"], cfg["max_fes"], 50, dtype=int)
    if state["fe_marks"]:
        marks = np.asarray(state["fe_marks"], dtype=float)
        vals = np.asarray(state["val_marks"], dtype=float)
        idx = np.clip(np.searchsorted(marks, fe_grid, side="right") - 1, 0, len(vals) - 1)
        curve = vals[idx]
    else:
        curve = np.ones_like(fe_grid, dtype=float)

    record = {
        "algorithm": algo_name,
        "run_id": run_id,
        "seed": run_id,
        "pop_size": cfg["pop_size"],
        "max_fes": cfg["max_fes"],
        "actual_fes": min(state["fe_count"], cfg["max_fes"]),
        "raw_fes": state["fe_count"],
        "val_fitness": val_m["fitness"],
        "val_nrmse": val_m["nrmse"],
        "val_rsr": val_m["rsr"],
        "val_maape": val_m["maape"],
        "val_spearman": val_m["spearman"],
        "val_nse": val_m["nse"],
        "val_nnse": val_m["nnse"],
        "val_rmse": val_m["rmse"],
        "val_mae": val_m["mae"],
        "test_fitness": test_m["fitness"],
        "test_nrmse": test_m["nrmse"],
        "test_rsr": test_m["rsr"],
        "test_maape": test_m["maape"],
        "test_spearman": test_m["spearman"],
        "test_nse": test_m["nse"],
        "test_nnse": test_m["nnse"],
        "test_rmse": test_m["rmse"],
        "test_mae": test_m["mae"],
        "runtime_sec": elapsed,
        "best_hparams_json": json.dumps(best_hp),
    }

    pd.DataFrame([record]).to_csv(csv_path, index=False)
    np.savez_compressed(
        npz_path,
        fe_grid=fe_grid,
        curve=curve,
        y_test_true=data["test"]["y_raw"],
        y_test_pred=final_eval["y_test_pred"],
        test_dates=data["test"]["dates"],
    )

    return (
        f"[DONE] {algo_name:10s} | Run {run_id:02d} | "
        f"ValFit={val_m['fitness']:.4f} | TestFit={test_m['fitness']:.4f} "
        f"(NRMSE={test_m['nrmse']:.4f}, RMSE={test_m['rmse']:.2f}, rho={test_m['spearman']:.4f}, NSE={test_m['nse']:.4f}) | "
        f"HP=({best_hp['activation']}/{best_hp['optimizer']}) | Time={elapsed:.1f}s"
    )


def _isolated_worker_entry(cfg: dict, result_queue) -> None:
    """Picklable entry point for spawning one isolated OS process per independent run."""
    try:
        msg = run_single_worker(cfg)
        result_queue.put(("ok", cfg["run_id"], msg))
    except Exception as exc:
        result_queue.put(("err", cfg["run_id"], f"{type(exc).__name__}: {exc}"))


def _run_isolated_supervisor(cfgs: list, n_workers: int, max_retries: int = 1) -> tuple:
    """
    Fault-isolated process supervisor (Python 3.9+ compatible across Windows and Linux):
      - Spawns one fresh OS process per run so TensorFlow memory is completely reclaimed.
      - Checks existing outputs in the parent process before spawning (instant auto-resume).
      - Automatically retries failed runs up to `max_retries` times without aborting siblings.
    """
    ctx = mp.get_context("spawn")
    res_queue = ctx.Queue()

    pending = deque()
    skipped = 0
    for c in cfgs:
        _, _, csv_p, npz_p = _output_paths(c["out_dir"], c["algorithm"], c["run_id"])
        if os.path.exists(csv_p) and os.path.exists(npz_p):
            print(f"[SKIP] {c['algorithm']:10s} | Run {c['run_id']:02d} (already exists)", flush=True)
            skipped += 1
        else:
            pending.append((c, 0))

    active = {}    # run_id -> (proc, cfg, attempt)
    messages = {}  # run_id -> (status, text)
    succeeded = skipped
    failed = 0

    def drain_queue():
        while True:
            try:
                status, rid, text = res_queue.get_nowait()
                messages[rid] = (status, text)
            except queue.Empty:
                break

    while pending or active:
        while pending and len(active) < n_workers:
            cfg, attempt = pending.popleft()
            proc = ctx.Process(target=_isolated_worker_entry, args=(cfg, res_queue))
            proc.start()
            active[cfg["run_id"]] = (proc, cfg, attempt)

        drain_queue()

        finished_ids = [rid for rid, (proc, _, _) in active.items() if not proc.is_alive()]
        for rid in finished_ids:
            proc, cfg, attempt = active.pop(rid)
            proc.join()
            drain_queue()

            _, _, csv_p, npz_p = _output_paths(cfg["out_dir"], cfg["algorithm"], rid)
            msg_info = messages.pop(rid, None)

            if os.path.exists(csv_p) and os.path.exists(npz_p) and proc.exitcode == 0:
                if msg_info is not None:
                    print(msg_info[1], flush=True)
                else:
                    print(f"[DONE] {cfg['algorithm']:10s} | Run {rid:02d}", flush=True)
                succeeded += 1
            else:
                reason = (
                    msg_info[1]
                    if msg_info is not None
                    else f"exitcode={proc.exitcode} (possible OOM/termination)"
                )
                if attempt < max_retries:
                    print(
                        f"[RETRY] {cfg['algorithm']:10s} | Run {rid:02d} failed ({reason}); "
                        f"rescheduling attempt {attempt + 2}/{max_retries + 1}",
                        flush=True,
                    )
                    pending.append((cfg, attempt + 1))
                else:
                    print(
                        f"[ERROR] {cfg['algorithm']:10s} | Run {rid:02d} permanently failed ({reason})",
                        flush=True,
                    )
                    failed += 1

        if active:
            time.sleep(0.5)

    res_queue.close()
    res_queue.join_thread()
    return succeeded, failed


def main():
    parser = argparse.ArgumentParser(
        description="Tier 3 LSTM Hyperparameter Optimization Runner (BMKG Malang Daily Rainfall)"
    )
    parser.add_argument("--algo", type=str, default=None, choices=TIER3_ALGOS, help="Single algorithm to run")
    parser.add_argument("--all-algos", action="store_true", help="Run all 7 comparative algorithms sequentially")
    parser.add_argument(
        "--data-csv", type=str,
        default=os.path.join("bmkg_processed", "bmkg_malang_2015_2026_clean_lstm.csv"),
        help="Path to the preprocessed BMKG dataset CSV",
    )
    parser.add_argument("--out-dir", type=str, default="outputs_lstm", help="Output directory (default: outputs_lstm)")
    parser.add_argument("--n-runs", type=int, default=30, help="Number of independent seeded runs (default: 30)")
    parser.add_argument(
        "--pop-size", type=int, default=16,
        help="Population size; must be an even integer >= 10 (required by Mealpy BaseGA)",
    )
    parser.add_argument("--max-fes", type=int, default=500, help="Function evaluation budget per run (default: 500)")
    parser.add_argument("--max-epochs", type=int, default=40, help="Maximum LSTM training epochs per FE (default: 40)")
    parser.add_argument("--patience", type=int, default=6, help="EarlyStopping patience on val_loss (default: 6)")
    parser.add_argument("--time-steps", type=int, default=14, help="Sliding window length in days (default: 14)")
    parser.add_argument("--n-workers", type=int, default=2, help="Number of concurrent isolated run processes (default: 2)")
    parser.add_argument("--threads-per-worker", type=int, default=2, help="TensorFlow CPU threads per worker (default: 2)")
    parser.add_argument("--max-retries", type=int, default=1, help="Automatic retries per run on crash/OOM (default: 1)")
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="Quick local smoke test across all 7 algorithms (1 run, pop=10, 20 FEs, 2 epochs)",
    )
    args = parser.parse_args()

    if args.pop_size < 10 or args.pop_size % 2 != 0:
        parser.error(
            f"--pop-size must be an even integer >= 10 (received: {args.pop_size}) for Mealpy BaseGA compatibility."
        )

    data_check = load_and_window_bmkg(args.data_csv, time_steps=args.time_steps)
    print(
        f"[DATA] Train={len(data_check['train']['X'])}, Val={len(data_check['val']['X'])}, "
        f"Test={len(data_check['test']['X'])} windows (time_steps={args.time_steps})",
        flush=True,
    )
    print(
        f"[SPACE] Categoricals: {len(ACTIVATIONS)} Activations x {len(OPTIMIZERS)} Optimizers = "
        f"{len(ACTIVATIONS) * len(OPTIMIZERS)} combinations | StdDim=6, OHEDim={4 + len(ACTIVATIONS) + len(OPTIMIZERS)}",
        flush=True,
    )

    if args.smoke_test:
        print("=== TIER 3 LSTM SMOKE TEST (All 7 Algorithms, 1 run, pop=10, 20 FEs, 2 epochs) ===", flush=True)
        for algo in TIER3_ALGOS:
            cfg = {
                "algorithm": algo, "run_id": 1, "data_csv": args.data_csv,
                "out_dir": args.out_dir + "_smoke",
                "pop_size": 10, "max_fes": 20, "max_epochs": 2, "patience": 1,
                "time_steps": args.time_steps, "threads_per_worker": args.threads_per_worker,
            }
            print(run_single_worker(cfg), flush=True)
        return

    if args.all_algos:
        target_algos = TIER3_ALGOS
    elif args.algo is not None:
        target_algos = [args.algo]
    else:
        parser.error("Please specify --algo <name>, --all-algos, or --smoke-test.")

    for algo in target_algos:
        cfgs = [
            {
                "algorithm": algo, "run_id": r, "data_csv": args.data_csv,
                "out_dir": args.out_dir, "pop_size": args.pop_size, "max_fes": args.max_fes,
                "max_epochs": args.max_epochs, "patience": args.patience,
                "time_steps": args.time_steps, "threads_per_worker": args.threads_per_worker,
            }
            for r in range(1, args.n_runs + 1)
        ]

        t_start = time.perf_counter()
        print(
            f"[START] Algo={algo} | Runs={args.n_runs} | Workers={args.n_workers} (isolated 1-proc/run) "
            f"| Threads/Worker={args.threads_per_worker} | MaxFEs={args.max_fes}",
            flush=True,
        )
        succeeded, failed = _run_isolated_supervisor(
            cfgs, n_workers=args.n_workers, max_retries=args.max_retries
        )
        total_min = (time.perf_counter() - t_start) / 60.0
        print(
            f"[FINISHED] Algo={algo} | Succeeded={succeeded}/{args.n_runs} | Failed={failed} | Time={total_min:.2f} min.",
            flush=True,
        )


if __name__ == "__main__":
    main()
