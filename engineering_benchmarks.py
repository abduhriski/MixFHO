"""
Tier 2 Constrained Real-World Engineering MVOP Benchmarks.

Implements three classical mixed-variable constrained engineering design benchmarks
following Liao et al. (2014):
  - `pvd_d` : Pressure Vessel Design Case D (2 continuous + 2 discrete ordinal).
  - `csd`   : Coil Spring Design (1 continuous + 1 ordinal + 1 categorical wire diameter).
  - `wbd_b` : Welded Beam Design Case B (1 continuous + 3 ordinal + 2 categorical).

Author / Contact:
    Abduh Riski (riski.fmipa@unej.ac.id, abduhriski@gmail.com)
"""

import numpy as np


# 42 standard wire diameters [inch] for Coil Spring Design (Liao et al., 2014, Table XV)
CSD_WIRE_DIAMETERS = np.array([
    0.0090, 0.0095, 0.0104, 0.0118, 0.0128, 0.0132,
    0.0140, 0.0150, 0.0162, 0.0173, 0.0180, 0.0200,
    0.0230, 0.0250, 0.0280, 0.0320, 0.0350, 0.0410,
    0.0470, 0.0540, 0.0630, 0.0720, 0.0800, 0.0920,
    0.1050, 0.1200, 0.1350, 0.1480, 0.1620, 0.1770,
    0.1920, 0.2070, 0.2250, 0.2440, 0.2630, 0.2830,
    0.3070, 0.3310, 0.3620, 0.3940, 0.4375, 0.5000,
], dtype=float)

# Material properties table for Welded Beam Design Case B (Liao et al., 2014, Table XIII)
# Format: (S [psi], E [psi], G [psi], c1, c2)
WBD_MATERIALS = [
    (30e3, 30e6, 12e6, 0.1047, 0.0481),  # 0: Steel
    ( 8e3, 14e6,  6e6, 0.0489, 0.0224),  # 1: Cast Iron
    ( 5e3, 10e6,  4e6, 0.5235, 0.2405),  # 2: Aluminum
    ( 8e3, 16e6,  6e6, 0.5584, 0.2566),  # 3: Brass
]


class EngineeringMVOP:
    """
    Constrained mixed-variable engineering design problem with static penalty handling.

    Parameters
    ----------
    problem_name : {'pvd_d', 'csd', 'wbd_b'}
        Benchmark problem identifier.
    penalty_base : float, default=1e5
        Fixed penalty offset applied to infeasible solutions.
    penalty_scale : float, default=1e6
        Linear multiplier on total constraint violation `cv`.
    """

    def __init__(self, problem_name: str, penalty_base: float = 1e5, penalty_scale: float = 1e6) -> None:
        self.name = problem_name.lower()
        self.penalty_base = float(penalty_base)
        self.penalty_scale = float(penalty_scale)

        if self.name == "pvd_d":
            # x = [R (real), L (real), k_Ts (ordinal 1..1600 -> *0.0625), k_Th (ordinal 1..1600 -> *0.0625)]
            self.var_types = ["real", "real", "ordinal", "ordinal"]
            self.lb = np.array([10.0, 10.0, 1.0, 1.0], dtype=float)
            self.ub = np.array([200.0, 200.0, 1600.0, 1600.0], dtype=float)
            self.cat_cardinalities = []
            self.best_known = 6059.7143

        elif self.name == "csd":
            # x = [D (real), N (ordinal 1..70), d_idx (categorical 0..41 -> CSD_WIRE_DIAMETERS)]
            self.var_types = ["real", "ordinal", "categorical"]
            self.lb = np.array([0.5, 1.0, 0.0], dtype=float)
            self.ub = np.array([3.0, 70.0, float(len(CSD_WIRE_DIAMETERS) - 1)], dtype=float)
            self.cat_cardinalities = [len(CSD_WIRE_DIAMETERS)]
            self.best_known = 2.65856

        elif self.name == "wbd_b":
            # x = [x2 (real: l), k_x1 (ord: h), k_x3 (ord: t), k_x4 (ord: b), mat (cat: 0..3), weld (cat: 0..1)]
            # x1, x4 are multiples of 0.0625 in [0.125, 2.0] -> k in [2, 32]
            # x3 is a multiple of 0.0625 in [0.125, 10.0]    -> k in [2, 160]
            self.var_types = ["real", "ordinal", "ordinal", "ordinal", "categorical", "categorical"]
            self.lb = np.array([0.1, 2.0, 2.0, 2.0, 0.0, 0.0], dtype=float)
            self.ub = np.array([10.0, 32.0, 160.0, 32.0, 3.0, 1.0], dtype=float)
            self.cat_cardinalities = [4, 2]
            self.best_known = 1.6211

        else:
            raise ValueError(
                f"Unknown engineering problem: '{problem_name}'. Choose from: 'pvd_d', 'csd', 'wbd_b'."
            )

        self.dim = len(self.var_types)
        self.num_idx = [i for i, t in enumerate(self.var_types) if t in ("real", "ordinal")]
        self.cat_idx = [i for i, t in enumerate(self.var_types) if t == "categorical"]

    def evaluate_detailed(self, x: np.ndarray) -> tuple:
        """Return `(raw_objective, total_constraint_violation, is_feasible)`."""
        x = np.asarray(x, dtype=float)

        if self.name == "pvd_d":
            R = float(x[0])
            L = float(x[1])
            Ts = int(np.clip(np.rint(x[2]), 1, 1600)) * 0.0625
            Th = int(np.clip(np.rint(x[3]), 1, 1600)) * 0.0625

            f = (
                0.6224 * Ts * R * L
                + 1.7781 * Th * (R ** 2)
                + 3.1661 * (Ts ** 2) * L
                + 19.84 * (Ts ** 2) * R
            )
            g1 = -Ts + 0.0193 * R
            g2 = -Th + 0.00954 * R
            g3 = -np.pi * (R ** 2) * L - (4.0 / 3.0) * np.pi * (R ** 3) + 1296000.0
            g4 = L - 240.0
            gs = [g1, g2, g3, g4]

        elif self.name == "csd":
            D = float(x[0])
            N = int(np.clip(np.rint(x[1]), 1, 70))
            d_idx = int(np.clip(np.rint(x[2]), 0, len(CSD_WIRE_DIAMETERS) - 1))
            d = float(CSD_WIRE_DIAMETERS[d_idx])

            F_max, F_p, S, G = 1000.0, 300.0, 189000.0, 11.5e6
            l_max, d_min, D_max, delta_pm, delta_w = 14.0, 0.2, 3.0, 6.0, 1.25

            f = (np.pi ** 2) * D * (d ** 2) * (N + 2) / 4.0
            ratio = D / d
            if ratio <= 1.0001:
                return f, 1e3 + (1.1 - ratio), False

            Cf = (4.0 * ratio - 1.0) / (4.0 * ratio - 4.0) + (0.615 * d) / D
            K = (G * (d ** 4)) / (8.0 * N * (D ** 3))
            delta_p = F_p / K
            l_f = (F_max / K) + 1.05 * (N + 2) * d

            g1 = (8.0 * Cf * F_max * D) / (np.pi * (d ** 3)) - S
            g2 = l_f - l_max
            g3 = d_min - d
            g4 = D - D_max
            g5 = 3.0 - ratio
            g6 = delta_p - delta_pm
            g7 = delta_p + (F_max - F_p) / K + 1.05 * (N + 2) * d - l_f
            g8 = delta_w - (F_max - F_p) / K
            gs = [g1, g2, g3, g4, g5, g6, g7, g8]

        elif self.name == "wbd_b":
            x2 = float(x[0])
            x1 = int(np.clip(np.rint(x[1]), 2, 32)) * 0.0625
            x3 = int(np.clip(np.rint(x[2]), 2, 160)) * 0.0625
            x4 = int(np.clip(np.rint(x[3]), 2, 32)) * 0.0625
            mat_idx = int(np.clip(np.rint(x[4]), 0, 3))
            weld_idx = int(np.clip(np.rint(x[5]), 0, 1))  # 0: two-sided, 1: four-sided

            S, E, G, c1, c2 = WBD_MATERIALS[mat_idx]
            P, L, delta_max = 6000.0, 14.0, 0.25
            tau_max = 0.577 * S

            M = P * (L + x2 / 2.0)
            R = np.sqrt((x2 ** 2) / 4.0 + ((x1 + x3) / 2.0) ** 2)

            if weld_idx == 0:
                # Two-sided horizontal fillet weld (total length 2*l)
                f = (1.0 + c1) * (x1 ** 2) * x2 + c2 * x3 * x4 * (14.0 + x2)
                tau_p = P / (np.sqrt(2.0) * x1 * x2)
                J = 2.0 * (np.sqrt(2.0) * x1 * x2 * ((x2 ** 2) / 12.0 + ((x1 + x3) / 2.0) ** 2))
            else:
                # Four-sided rectangular fillet weld (2 horizontal of length l + 2 vertical of length t)
                f = (1.0 + c1) * (x1 ** 2) * (x2 + x3) + c2 * x3 * x4 * (14.0 + x2)
                tau_p = P / (np.sqrt(2.0) * x1 * (x2 + x3))
                J = 2.0 * np.sqrt(2.0) * x1 * (
                    x2 * ((x2 ** 2) / 12.0 + ((x1 + x3) / 2.0) ** 2)
                    + x3 * ((x3 ** 2) / 12.0 + ((x1 + x2) / 2.0) ** 2)
                )

            tau_pp = M * R / J
            tau = np.sqrt(tau_p ** 2 + 2.0 * tau_p * tau_pp * (x2 / (2.0 * R)) + tau_pp ** 2)
            sigma = (6.0 * P * L) / (x4 * (x3 ** 2))
            delta = (4.0 * P * (L ** 3)) / (E * (x3 ** 3) * x4)
            Pc = (4.013 * E * np.sqrt((x3 ** 2) * (x4 ** 6) / 36.0) / (L ** 2)) * (
                1.0 - (x3 / (2.0 * L)) * np.sqrt(E / (4.0 * G))
            )

            g1 = tau - tau_max
            g2 = sigma - S
            g3 = x1 - x4
            g4 = c1 * (x1 ** 2) + c2 * x3 * x4 * (14.0 + x2) - 5.0
            g5 = 0.125 - x1
            g6 = delta - delta_max
            g7 = P - Pc
            gs = [g1, g2, g3, g4, g5, g6, g7]

        else:
            raise RuntimeError(f"Unsupported engineering problem: {self.name}")

        cv = float(sum(max(0.0, g) for g in gs))
        is_feasible = (cv <= 1e-6)
        return float(f), cv, is_feasible

    def evaluate(self, x: np.ndarray) -> float:
        """Return raw objective if feasible, otherwise penalized objective."""
        f, cv, is_feasible = self.evaluate_detailed(x)
        if is_feasible:
            return f
        return f + self.penalty_base + self.penalty_scale * cv


class EngOHEWrapper:
    """
    One-Hot Encoding wrapper for Tier 2 engineering problems (`FHO-OHE` baseline).

    Automatically passes through unchanged when the problem has no categorical
    variables (such as `pvd_d`).
    """

    def __init__(self, eng: EngineeringMVOP) -> None:
        self.eng = eng
        self.n_num = len(eng.num_idx)
        self.cat_cards = eng.cat_cardinalities

        lb_parts = [eng.lb[eng.num_idx]]
        ub_parts = [eng.ub[eng.num_idx]]
        for c in self.cat_cards:
            lb_parts.append(np.zeros(c, dtype=float))
            ub_parts.append(np.ones(c, dtype=float))

        self.lb = np.concatenate(lb_parts)
        self.ub = np.concatenate(ub_parts)
        self.dim = len(self.lb)

    def decode(self, x_ohe: np.ndarray) -> np.ndarray:
        """Decode an OHE continuous vector back to the standard engineering representation."""
        x_ohe = np.asarray(x_ohe, dtype=float)
        if not self.cat_cards:
            return x_ohe.copy()

        x_full = np.empty(self.eng.dim, dtype=float)
        x_full[self.eng.num_idx] = x_ohe[: self.n_num]

        cursor = self.n_num
        for idx_in_full, card in zip(self.eng.cat_idx, self.cat_cards):
            block = x_ohe[cursor : cursor + card]
            x_full[idx_in_full] = float(np.argmax(block))
            cursor += card
        return x_full

    def evaluate(self, x_ohe: np.ndarray) -> float:
        return self.eng.evaluate(self.decode(x_ohe))

    def evaluate_detailed(self, x_ohe: np.ndarray) -> tuple:
        return self.eng.evaluate_detailed(self.decode(x_ohe))


if __name__ == "__main__":
    # Self-check against known literature optima
    pvd = EngineeringMVOP("pvd_d")
    f_pvd, cv_pvd, ok_pvd = pvd.evaluate_detailed([42.0984456, 176.6365958, 13, 7])
    print(f"PVD-D check: f={f_pvd:.4f} (target 6059.7143), cv={cv_pvd:.2e}, feasible={ok_pvd}")

    csd = EngineeringMVOP("csd")
    d_idx_283 = int(np.where(np.isclose(CSD_WIRE_DIAMETERS, 0.283))[0][0])
    f_csd, cv_csd, ok_csd = csd.evaluate_detailed([1.223041, 9, d_idx_283])
    print(f"CSD   check: f={f_csd:.5f} (target 2.65856),   cv={cv_csd:.2e}, feasible={ok_csd}")

    wbd = EngineeringMVOP("wbd_b")
    f_wbd, cv_wbd, ok_wbd = wbd.evaluate_detailed([0.7714, 2, 132, 4, 0, 1])
    print(f"WBD-B check: f={f_wbd:.4f} (target ~1.6211),  cv={cv_wbd:.2e}, feasible={ok_wbd}")
