# MixFHO: Mixed Fire Hawk Optimizer for Mixed-Variable Optimization Problems

Official reference implementation and full 3-tier experimental reproducibility suite for **MixFHO (Mixed Fire Hawk Optimizer)**, supporting continuous (`real`), discrete ordered (`ordinal`), and unordered nominal (`categorical`) decision variables natively.

## Highlights

- **Static-Range Gower Distance:** Forms mixed-space Fire Hawk territories without imposing artificial ordinal topology on nominal categories.
- **Dual-Mechanism Position Update:**
  - *Numerical subspace (`real`, `ordinal`):* Shift-invariant differential updates with functional stochastic step ranges and FE-annealed Gaussian perturbation.
  - *Categorical subspace (`categorical`):* Probabilistic inheritance from Global Best, Fire Hawk leaders, and discrete categorical modes (*Safe Places*) with FE-annealed uniform mutation.
- **Individual (1-to-1) Elitist Replacement:** Preserves categorical niche diversity and prevents premature categorical takeover.
- **Three-Tier Validation Protocol:**
  - **Tier 1 (Synthetic MVOPs):** 6 shifted & orthogonally rotated benchmarks (`Sphere`, `Ellipsoid`, `Rosenbrock`, `Ackley`, `Rastrigin`, `Griewank`) at $D=20$ and $D=30$ (ablation ladder of 6 FHO variants + 7-algorithm external comparison).
  - **Tier 2 (Constrained Engineering MVOPs):** Pressure Vessel Design (`PVD-D`), Coil Spring Design (`CSD`), and Welded Beam Design (`WBD-B`).
  - **Tier 3 (Real-World LSTM HPO):** Daily rainfall forecasting on BMKG Malang meteorological data (`2015–2026`) optimizing 6 mixed hyperparameters with **12 activation functions × 8 optimizers = 96 categorical combinations** (including the Elliott activation family).

---

## Repository Structure

```text
.
├── mix_fho.py                      # Core MixFHO optimizer (Mealpy-compatible)
├── RFHOasFHO.py                    # Baseline Rectified FHO (for FHO-Round & FHO-OHE)
├── competitors.py                  # FHO_SI, DEmv (Lin et al., 2018), & algorithm registries
├── mvop_benchmarks.py              # Tier 1 shifted/rotated synthetic MVOPs & OHE wrapper
├── engineering_benchmarks.py       # Tier 2 constrained engineering MVOPs & OHE wrapper
├── run_benchmarks.py               # Tier 1 & Tier 2 parallel benchmark runner
├── run_lstm_hpo.py                 # Tier 3 BMKG Malang LSTM HPO runner (process-isolated)
├── analyze_and_plot.py             # Tier 1 & Tier 2 statistical tests (Excel) & 300-DPI plots
├── analyze_lstm.py                 # Tier 3 LSTM statistical tests (Excel) & 300-DPI plots
├── plot_mixfho_concept.py          # Generates Fig. 1 (MixFHO architecture diagram)
├── plot_benchmark_landscapes.py    # Generates Fig. S0 (Tier 1 2D base landscapes)
├── plot_lstm_cell_mixfho.py        # Generates Fig. S8 (MixFHO-LSTM cell & pipeline)
├── prepare_manuscript_figures.py   # Combines & curates main/supplementary figure panels
├── bmkg_processed/
│   └── bmkg_malang_2015_2026_clean_lstm.csv   # Preprocessed BMKG Malang dataset (Tier 3)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation

Python **3.9+** is recommended. Create a virtual environment (or Conda environment) and install dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** Tier 1 and Tier 2 benchmarks only require NumPy, SciPy, Pandas, Mealpy, Matplotlib, OpenPyXL, and Pillow. TensorFlow and scikit-learn are additionally required for Tier 3 (`run_lstm_hpo.py`).

---

## Minimal Usage Example

```python
import numpy as np
from mealpy import FloatVar
from mix_fho import MixFHO
from mvop_benchmarks import MVOPBenchmark

bench = MVOPBenchmark("rastrigin", n_real=10, n_ord=5, n_cat=5, n_levels=10, instance_seed=2026)

problem = {
    "obj_func": bench.evaluate,
    "bounds": FloatVar(lb=bench.lb, ub=bench.ub),
    "minmax": "min",
    "log_to": None,
}

optimizer = MixFHO(epoch=10000, pop_size=30, var_types=bench.var_types, fh_ratio=0.20, distance_mode="gower")
best = optimizer.solve(problem, termination={"max_fe": 50000}, seed=1)
print(f"Best fitness: {best.target.fitness:.6e}")
```

---

## Reproducing Paper Experiments

All runners support **automatic resume** (re-running skips completed tasks/runs cleanly) and run on standard multi-core personal computers or workstations.

### 1. Quick Local Smoke Tests
Verify your installation before running full 30-run experiments:

```bash
# Tier 1 & Tier 2 quick test (2 runs, 2,000 FEs across all 141 tasks)
python run_benchmarks.py --smoke-test --n-workers 4

# Tier 3 LSTM quick test (all 7 algorithms, 1 run, pop=10, 20 FEs, 2 epochs)
python run_lstm_hpo.py --smoke-test
```

### 2. Full Tier 1 & Tier 2 Benchmarks (141 Tasks × 30 Runs)
Adjust `--n-workers` to match your available CPU cores:

```bash
python run_benchmarks.py --all --n-runs 30 --n-workers 4 --out-dir outputs_benchmarks
python analyze_and_plot.py --in-dir outputs_benchmarks
```

This generates `outputs_benchmarks/Master_Results.csv`, `Results_Ablation.xlsx`, `Results_Comparative.xlsx`, and 300-DPI PNG/PDF figures in `outputs_benchmarks/figures/`.

### 3. Full Tier 3 LSTM HPO (7 Algorithms × 30 Runs, 500 FEs)
You can run all 7 algorithms sequentially with `--all-algos`, or run one algorithm at a time with `--algo`:

```bash
# Option A: Run all 7 algorithms sequentially
python run_lstm_hpo.py --all-algos --n-runs 30 --pop-size 16 --max-fes 500 --n-workers 2 --out-dir outputs_lstm

# Option B: Run a single algorithm (MixFHO, DEmv, GA, PSO, GWO, FHO-Round, or FHO-OHE)
python run_lstm_hpo.py --algo MixFHO --n-runs 30 --pop-size 16 --max-fes 500 --n-workers 2 --out-dir outputs_lstm

# Aggregate results, run nonparametric tests, and generate Tier 3 figures
python analyze_lstm.py --in-dir outputs_lstm
```

Each independent run executes inside a dedicated spawned process so TensorFlow memory is reclaimed after every run. Adjust `--n-workers` according to available RAM (roughly 2–4 GB per worker).

### 4. Generate & Curate Manuscript Figures
```bash
python plot_mixfho_concept.py
python plot_benchmark_landscapes.py
python plot_lstm_cell_mixfho.py
python prepare_manuscript_figures.py \
    --tier12-dir outputs_benchmarks/figures \
    --tier3-dir outputs_lstm/figures \
    --out-dir manuscript_figures
```

---

## Tier 3 LSTM Hyperparameter Search Space

| Parameter | Type | Encoding | Search Space |
| :--- | :---: | :--- | :--- |
| Learning rate ($\eta$) | `real` | $\eta = 10^{x_0},\; x_0 \in [-4.0, -1.0]$ | $[10^{-4},\; 10^{-1}]$ |
| Dropout rate | `real` | $x_1 \in [0.0, 0.5]$ | $[0.0,\; 0.5]$ |
| LSTM hidden units | `ordinal` | $\operatorname{rint}(x_2) \in [4, 128]$ | $\{4, 5, \dots, 128\}$ (125 levels) |
| Batch size | `ordinal` | Index $\{0, 1, 2, 3\}$ | $\{16, 32, 64, 128\}$ (4 levels) |
| Activation function | `categorical` | Nominal index $\{0..11\}$ (12D OHE) | `sigmoid`, `relu`, `elliott`, `tanh`, `elu`, `modified_elliott`, `softplus`, `selu`, `softsign`, `swish`, `rootsig`, `gelu` |
| Optimizer | `categorical` | Nominal index $\{0..7\}$ (8D OHE) | `sgd`, `adam`, `adagrad`, `rmsprop`, `adadelta`, `nadam`, `ftrl`, `adamax` |

---

## License

This project is released under the **MIT License** — see [LICENSE](LICENSE) for details.

## Contact

For questions, bug reports, or collaboration inquiries, please contact:

- **Abduh Riski**  
  Email: [riski.fmipa@unej.ac.id](mailto:riski.fmipa@unej.ac.id) | [abduhriski@gmail.com](mailto:abduhriski@gmail.com)
