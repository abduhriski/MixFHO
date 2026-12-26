"""
Tier 1 Artificial Mixed-Variable Optimization Problem (MVOP) Benchmarks.

Implements shifted and orthogonally rotated synthetic MVOP benchmarks combining
continuous (`real`), ordered discrete (`ordinal`), and unordered nominal
(`categorical`) variables (3rd setting), following the experimental protocols of
Liao et al. (2014), Lin et al. (2018), and Gan et al. (2024).

Author / Contact:
    Abduh Riski (riski.fmipa@unej.ac.id, abduhriski@gmail.com)
"""

import numpy as np


BENCHMARK_DOMAINS = {
    "sphere":     (-100.0, 100.0),
    "ellipsoid":  (-100.0, 100.0),
    "rosenbrock": (-100.0, 100.0),
    "ackley":     (-32.0,  32.0),
    "rastrigin":  (-5.12,  5.12),
    "griewank":   (-600.0, 600.0),
}


class MVOPBenchmark:
    """
    Shifted and rotated Mixed-Variable Benchmark Function (Real + Ordinal + Categorical).

    Each nominal dimension uses a fixed random permutation of the discrete level grid
    so that integer category indices carry no ordinal relationship. The global optimum
    `s_star_encoded` is guaranteed to be reachable with `f(s_star_encoded) = 0.0`.
    """

    def __init__(
        self,
        func_name: str,
        n_real: int = 10,
        n_ord: int = 5,
        n_cat: int = 5,
        n_levels: int = 10,
        instance_seed: int = 2026,
    ) -> None:
        func_name = func_name.lower()
        if func_name not in BENCHMARK_DOMAINS:
            raise ValueError(
                f"Unknown benchmark function: '{func_name}'. Choose from {list(BENCHMARK_DOMAINS.keys())}."
            )

        self.func_name = func_name
        self.n_real = n_real
        self.n_ord = n_ord
        self.n_cat = n_cat
        self.dim = n_real + n_ord + n_cat
        self.n_levels = n_levels
        self.low, self.high = BENCHMARK_DOMAINS[func_name]

        # Variable types and search bounds exposed to the optimizer
        self.var_types = (
            ["real"] * n_real
            + ["ordinal"] * n_ord
            + ["categorical"] * n_cat
        )
        self.lb = np.array(
            [self.low] * n_real + [0.0] * n_ord + [0.0] * n_cat, dtype=float
        )
        self.ub = np.array(
            [self.high] * n_real + [float(n_levels - 1)] * n_ord + [float(n_levels - 1)] * n_cat,
            dtype=float,
        )

        # Deterministic instance RNG so all algorithms solve the exact same M, S*, and lookup tables
        rng = np.random.default_rng(instance_seed)

        # 1. Uniform discrete grid for ordinal and categorical variables
        self.ord_grid = np.linspace(self.low, self.high, n_levels)

        # 2. Hidden permuted lookup table per categorical dimension (destroys ordinal topology)
        self.cat_lookups = np.array(
            [rng.permutation(self.ord_grid) for _ in range(n_cat)], dtype=float
        )

        # 3. Reachable shift vector S* (interior continuous values + valid discrete indices)
        s_real = rng.uniform(0.8 * self.low, 0.8 * self.high, size=n_real)
        s_ord_idx = rng.integers(0, n_levels, size=n_ord)
        s_cat_idx = rng.integers(0, n_levels, size=n_cat)

        self.s_star_encoded = np.concatenate([s_real, s_ord_idx.astype(float), s_cat_idx.astype(float)])
        self.s_star_eff = self._decode_to_effective(self.s_star_encoded)

        # 4. Orthogonal rotation matrix M (D x D) via QR decomposition
        raw_mat = rng.standard_normal((self.dim, self.dim))
        Q, R = np.linalg.qr(raw_mat)
        self.M = Q @ np.diag(np.sign(np.diag(R)))

        # Verify exact zero global optimum at S*
        opt_val = self.evaluate(self.s_star_encoded)
        assert abs(opt_val) < 1e-9, f"Benchmark construction error for {func_name}: f(S*) = {opt_val}"

    def _decode_to_effective(self, x: np.ndarray) -> np.ndarray:
        """
        Map an optimizer decision vector to its effective numerical values:
          - Real: passed directly.
          - Ordinal: rounded to nearest integer index and mapped to ordered `ord_grid`.
          - Categorical: rounded to symbol index {0..t-1} and mapped via random `cat_lookups`.
        """
        x = np.asarray(x, dtype=float)
        x_real = x[: self.n_real]

        parts = [x_real]
        if self.n_ord > 0:
            ord_idx = np.clip(
                np.rint(x[self.n_real : self.n_real + self.n_ord]).astype(int),
                0,
                self.n_levels - 1,
            )
            parts.append(self.ord_grid[ord_idx])

        if self.n_cat > 0:
            cat_idx = np.clip(
                np.rint(x[self.n_real + self.n_ord :]).astype(int),
                0,
                self.n_levels - 1,
            )
            cat_eff = self.cat_lookups[np.arange(self.n_cat), cat_idx]
            parts.append(cat_eff)

        return np.concatenate(parts)

    def evaluate(self, x: np.ndarray) -> float:
        """Evaluate the shifted and rotated objective value at candidate vector `x`."""
        x_eff = self._decode_to_effective(x)
        z = self.M @ (x_eff - self.s_star_eff)
        D = self.dim

        if self.func_name == "sphere":
            return float(np.sum(z ** 2))

        if self.func_name == "ellipsoid":
            exponents = np.arange(D) / max(1, D - 1)
            weights = (1e6) ** exponents
            return float(np.sum(weights * (z ** 2)))

        if self.func_name == "rosenbrock":
            z_r = z + 1.0
            return float(np.sum(100.0 * (z_r[1:] - z_r[:-1] ** 2) ** 2 + (z_r[:-1] - 1.0) ** 2))

        if self.func_name == "ackley":
            term1 = -20.0 * np.exp(-0.2 * np.sqrt(np.mean(z ** 2)))
            term2 = -np.exp(np.mean(np.cos(2.0 * np.pi * z)))
            return float(term1 + term2 + 20.0 + np.e)

        if self.func_name == "rastrigin":
            return float(10.0 * D + np.sum(z ** 2 - 10.0 * np.cos(2.0 * np.pi * z)))

        if self.func_name == "griewank":
            sum_sq = np.sum(z ** 2) / 4000.0
            prod_cos = np.prod(np.cos(z / np.sqrt(np.arange(1, D + 1))))
            return float(sum_sq - prod_cos + 1.0)

        raise RuntimeError(f"Unsupported benchmark function: {self.func_name}")


class OHEBenchmarkWrapper:
    """
    One-Hot Encoding wrapper for Tier 1 MVOPs (used by the `FHO-OHE` baseline).

    Each nominal variable with `t` levels is expanded into `t` continuous coordinates
    in [0, 1]; the selected category is decoded via `argmax` within each block.
    """

    def __init__(self, bench: MVOPBenchmark) -> None:
        self.bench = bench
        self.n_num = bench.n_real + bench.n_ord
        self.n_cat = bench.n_cat
        self.n_levels = bench.n_levels

        self.lb = np.concatenate([bench.lb[: self.n_num], np.zeros(self.n_cat * self.n_levels)])
        self.ub = np.concatenate([bench.ub[: self.n_num], np.ones(self.n_cat * self.n_levels)])
        self.dim = len(self.lb)

    def decode(self, x_ohe: np.ndarray) -> np.ndarray:
        """Decode an OHE continuous vector back to the standard mixed-variable representation."""
        x_ohe = np.asarray(x_ohe, dtype=float)
        x_num = x_ohe[: self.n_num]
        cat_blocks = x_ohe[self.n_num :].reshape(self.n_cat, self.n_levels)
        cat_idx = np.argmax(cat_blocks, axis=1).astype(float)
        return np.concatenate([x_num, cat_idx])

    def evaluate(self, x_ohe: np.ndarray) -> float:
        """Evaluate the underlying benchmark after decoding the OHE vector."""
        return self.bench.evaluate(self.decode(x_ohe))
