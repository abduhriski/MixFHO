"""
Mixed Fire Hawk Optimizer (MixFHO) for Mixed-Variable Optimization Problems (MVOPs).

This module implements the MixFHO metaheuristic built on top of the Mealpy
Optimizer interface. It supports continuous (`real`), discrete ordered (`ordinal`),
and unordered nominal (`categorical`) decision variables natively through:
  1. Static-range Gower distance for mixed-space Fire Hawk territory allocation.
  2. Dual-mechanism position updates:
     - Numerical subspace (real & ordinal): shift-invariant differential update
       with functional stochastic step ranges and decaying Gaussian perturbation.
     - Categorical subspace (nominal): probabilistic inheritance from Global Best,
       Fire Hawk leaders, and discrete categorical modes (Safe Places) coupled with
       FE-annealed uniform mutation.
  3. Individual (1-to-1) elitist replacement to preserve categorical niche diversity.

Author / Contact:
    Abduh Riski (riski.fmipa@unej.ac.id, abduhriski@gmail.com)
"""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class MixFHO(Optimizer):
    """
    Mixed Fire Hawk Optimizer (MixFHO) for Mixed-Variable Optimization Problems.

    Parameters
    ----------
    epoch : int, default=1000
        Maximum number of optimization epochs (overridden when `max_fe` termination
        is supplied to `.solve()`).
    pop_size : int, default=50
        Total population size (Fire Hawks + Preys).
    var_types : list of str, optional
        Variable type for each dimension: `'real'`, `'ordinal'`, or `'categorical'`.
        Defaults to all `'real'` if omitted.
    fh_ratio : float, default=0.20
        Fraction of the population designated as Fire Hawks (`n = max(2, int(fh_ratio * pop_size))`).
    p_gb : float, default=0.60
        Probability of inheriting a nominal category from the Global Best during Fire Hawk updates.
    p_mut_init : float, default=0.30
        Initial categorical mutation rate at progress = 0.
    p_mut_final : float, default=0.05
        Final categorical mutation rate at progress = 1.
    distance_mode : {'gower', 'numeric_only', 'random'}, default='gower'
        Territory assignment distance metric (supports internal ablation studies).
    """

    OPT_INFO = OptInfo(
        name="Mixed Fire Hawk Optimizer (MixFHO)",
        year=2026,
        difficulty="medium",
        kind="variant",
        scientific_status="normal",
    )

    def __init__(
        self,
        epoch: int = 1000,
        pop_size: int = 50,
        var_types: list = None,
        fh_ratio: float = 0.20,
        p_gb: float = 0.60,
        p_mut_init: float = 0.30,
        p_mut_final: float = 0.05,
        distance_mode: str = "gower",
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 1000000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.var_types = var_types
        self.fh_ratio = float(fh_ratio)
        self.p_gb = float(p_gb)
        self.p_mut_init = float(p_mut_init)
        self.p_mut_final = float(p_mut_final)

        if distance_mode not in ("gower", "numeric_only", "random"):
            raise ValueError("distance_mode must be one of: 'gower', 'numeric_only', 'random'.")
        self.distance_mode = distance_mode

        self.set_parameters([
            "epoch", "pop_size", "fh_ratio", "p_gb",
            "p_mut_init", "p_mut_final", "distance_mode",
        ])
        self.sort_flag = False

    def initialization(self) -> None:
        """Initialize variable index partitions, static domain ranges, and initial population."""
        dim = self.problem.n_dims

        if self.var_types is None:
            self.var_types = ["real"] * dim
        if len(self.var_types) != dim:
            raise ValueError(
                f"Length of var_types ({len(self.var_types)}) does not match problem dimension ({dim})."
            )

        self.num_idx = np.array(
            [i for i, t in enumerate(self.var_types) if t in ("real", "ordinal")], dtype=int
        )
        self.cat_idx = np.array(
            [i for i, t in enumerate(self.var_types) if t == "categorical"], dtype=int
        )

        lb = np.asarray(self.problem.lb, dtype=float)
        ub = np.asarray(self.problem.ub, dtype=float)
        raw_ranges = ub - lb
        self.num_ranges = (
            np.where(raw_ranges[self.num_idx] > 0, raw_ranges[self.num_idx], 1.0)
            if len(self.num_idx) > 0
            else np.array([])
        )

        if len(self.cat_idx) > 0:
            self.cat_lb = np.rint(lb[self.cat_idx]).astype(int)
            self.cat_ub = np.rint(ub[self.cat_idx]).astype(int)

        # Initialize nominal dimensions directly as valid integer indices (avoids wasted FEs)
        if self.pop is None:
            self.pop = []
            for _ in range(self.pop_size):
                pos = np.empty(dim, dtype=float)
                if len(self.num_idx) > 0:
                    pos[self.num_idx] = self.generator.uniform(lb[self.num_idx], ub[self.num_idx])
                if len(self.cat_idx) > 0:
                    pos[self.cat_idx] = self.generator.integers(self.cat_lb, self.cat_ub + 1)
                agent = self.generate_empty_agent(pos)
                if self.mode not in self.AVAILABLE_MODES:
                    agent.target = self.get_target(pos)
                self.pop.append(agent)

            if self.mode in self.AVAILABLE_MODES:
                self.pop = self.update_target_for_population(self.pop)

    def _get_progress(self, epoch: int) -> float:
        """Compute normalized optimization progress in [0, 1] based on FEs (fallback: epoch)."""
        max_fe = getattr(getattr(self, "termination", None), "max_fe", None)
        if max_fe is not None and max_fe > 0:
            nfe = getattr(self, "nfe_counter", 0)
            return float(np.clip(nfe / max_fe, 0.0, 1.0))
        return float(np.clip(epoch / max(1, self.epoch), 0.0, 1.0))

    def _compute_territories(self, FH: np.ndarray, PR: np.ndarray) -> np.ndarray:
        """Assign each Prey to its nearest Fire Hawk according to `distance_mode`."""
        n, m = FH.shape[0], PR.shape[0]
        D = FH.shape[1]

        if self.distance_mode == "random":
            return self.generator.integers(0, n, size=m)

        if self.distance_mode == "numeric_only":
            if len(self.num_idx) == 0:
                return self.generator.integers(0, n, size=m)
            diff_num = FH[:, np.newaxis, self.num_idx] - PR[np.newaxis, :, self.num_idx]
            dist = np.linalg.norm(diff_num, axis=2)
            return np.argmin(dist, axis=0)

        # Default: full static-range Gower distance in the mixed-variable space
        dist_sum = np.zeros((n, m), dtype=float)
        if len(self.num_idx) > 0:
            num_dissim = np.abs(FH[:, np.newaxis, self.num_idx] - PR[np.newaxis, :, self.num_idx]) / self.num_ranges
            dist_sum += np.sum(num_dissim, axis=2)

        if len(self.cat_idx) > 0:
            cat_dissim = (FH[:, np.newaxis, self.cat_idx] != PR[np.newaxis, :, self.cat_idx]).astype(float)
            dist_sum += np.sum(cat_dissim, axis=2)

        gower_dist = dist_sum / D
        return np.argmin(gower_dist, axis=0)

    def _categorical_mode(self, cat_matrix: np.ndarray) -> np.ndarray:
        """Compute column-wise categorical mode with uniform random tie-breaking."""
        n_cat = cat_matrix.shape[1]
        modes = np.empty(n_cat, dtype=float)
        for j in range(n_cat):
            vals, counts = np.unique(cat_matrix[:, j], return_counts=True)
            max_count = np.max(counts)
            tied_vals = vals[counts == max_count]
            modes[j] = self.generator.choice(tied_vals)
        return modes

    def _random_categories(self, n_rows: int) -> np.ndarray:
        """Sample a matrix of uniformly random valid nominal category indices."""
        n_cat = len(self.cat_idx)
        out = np.empty((n_rows, n_cat), dtype=float)
        for j in range(n_cat):
            out[:, j] = self.generator.integers(self.cat_lb[j], self.cat_ub[j] + 1, size=n_rows)
        return out

    def evolve(self, epoch: int) -> None:
        """Execute one full MixFHO iteration (territory formation, dual update, elitist selection)."""
        n = max(2, int(self.fh_ratio * self.pop_size))
        m = self.pop_size - n
        n_cat = len(self.cat_idx)
        n_num = len(self.num_idx)

        progress = self._get_progress(epoch)
        p_mut = self.p_mut_init - progress * (self.p_mut_init - self.p_mut_final)

        _, sorted_indices = self.get_sorted_population(self.pop, self.problem.minmax)
        fh_agents = [self.pop[idx] for idx in sorted_indices[:n]]
        pr_agents = [self.pop[idx] for idx in sorted_indices[n:]]

        FH = np.array([a.solution for a in fh_agents], dtype=float)
        PR = np.array([a.solution for a in pr_agents], dtype=float)
        g_best_pos = np.asarray(self.g_best.solution, dtype=float)

        # 1. Mixed-space territory partitioning
        territory_assignments = self._compute_territories(FH, PR)

        rand_offsets = self.generator.integers(1, n, size=n)
        near_indices = (np.arange(n) + rand_offsets) % n
        FH_near = FH[near_indices]

        FH_assigned = FH[territory_assignments]
        alt_offsets = self.generator.integers(1, n, size=m)
        alter_indices = (territory_assignments + alt_offsets) % n
        FH_alter = FH[alter_indices]

        new_FH = np.empty_like(FH)
        new_PR1 = np.empty_like(PR)
        new_PR2 = np.empty_like(PR)

        # 2A. Numerical subspace update (shift-invariant differential + decaying Gaussian noise)
        if n_num > 0:
            FH_num = FH[:, self.num_idx]
            PR_num = PR[:, self.num_idx]
            gb_num = g_best_pos[self.num_idx]

            # Fire Hawk update: extrapolative pull toward GB + zero-mean peer perturbation
            r1 = self.generator.uniform(0.0, 1.5, size=(n, n_num))
            r2 = self.generator.uniform(-0.5, 0.5, size=(n, n_num))
            new_FH[:, self.num_idx] = (
                FH_num
                + r1 * (gb_num - FH_num)
                + r2 * (FH_num - FH_near[:, self.num_idx])
            )

            # Global and local Safe Places (centroids in numerical subspace)
            SP_global_num = np.mean(PR_num, axis=0)
            SP_local_num = np.zeros_like(PR_num)
            for l_idx in range(n):
                mask = (territory_assignments == l_idx)
                if np.any(mask):
                    SP_local_num[mask] = np.mean(PR_num[mask], axis=0)

            # Prey 1 (within-territory exploitation)
            r3 = self.generator.uniform(0.0, 1.5, size=(m, n_num))
            r4 = self.generator.uniform(0.0, 1.0, size=(m, n_num))
            new_PR1[:, self.num_idx] = (
                PR_num
                + r3 * (FH_assigned[:, self.num_idx] - PR_num)
                + r4 * (SP_local_num - PR_num)
            )

            # Prey 2 (cross-territory exploration + decaying Gaussian micro-perturbation)
            r5 = self.generator.uniform(0.0, 1.5, size=(m, n_num))
            r6 = self.generator.uniform(-0.5, 0.5, size=(m, n_num))
            sigma = 0.05 * self.num_ranges * ((1.0 - progress) ** 2)
            noise = self.generator.normal(0.0, sigma, size=(m, n_num))
            new_PR2[:, self.num_idx] = (
                PR_num
                + r5 * (FH_alter[:, self.num_idx] - PR_num)
                + r6 * (SP_global_num - PR_num)
                + noise
            )

        # 2B. Categorical subspace update (probabilistic inheritance + annealed mutation)
        if n_cat > 0:
            gb_cat = np.broadcast_to(g_best_pos[self.cat_idx], (n, n_cat))
            FH_near_cat = FH_near[:, self.cat_idx]
            FH_assigned_cat = FH_assigned[:, self.cat_idx]
            FH_alter_cat = FH_alter[:, self.cat_idx]

            # Fire Hawk categorical update (dominant exploitation)
            p_mut_fh = 0.5 * p_mut
            p_near_thresh = max(self.p_gb, 1.0 - p_mut_fh)
            u_fh = self.generator.random((n, n_cat))
            mut_fh = self._random_categories(n)
            new_FH[:, self.cat_idx] = np.where(
                u_fh < self.p_gb,
                gb_cat,
                np.where(u_fh < p_near_thresh, FH_near_cat, mut_fh),
            )

            # Global and local Safe Places (discrete categorical modes)
            PR_cat = PR[:, self.cat_idx]
            SP_global_cat = np.broadcast_to(self._categorical_mode(PR_cat), (m, n_cat))
            SP_local_cat = np.empty_like(PR_cat)
            for l_idx in range(n):
                mask = (territory_assignments == l_idx)
                if np.any(mask):
                    SP_local_cat[mask] = self._categorical_mode(PR_cat[mask])

            # Prey 1 categorical update (within-territory exploitation)
            p_mut_pr1 = 0.5 * p_mut
            u_pr1 = self.generator.random((m, n_cat))
            mut_pr1 = self._random_categories(m)
            half_keep_pr1 = (1.0 - p_mut_pr1) / 2.0
            new_PR1[:, self.cat_idx] = np.where(
                u_pr1 < half_keep_pr1,
                FH_assigned_cat,
                np.where(u_pr1 < (1.0 - p_mut_pr1), SP_local_cat, mut_pr1),
            )

            # Prey 2 categorical update (cross-territory exploration)
            p_mut_pr2 = p_mut
            u_pr2 = self.generator.random((m, n_cat))
            mut_pr2 = self._random_categories(m)
            half_keep_pr2 = (1.0 - p_mut_pr2) / 2.0
            new_PR2[:, self.cat_idx] = np.where(
                u_pr2 < half_keep_pr2,
                FH_alter_cat,
                np.where(u_pr2 < (1.0 - p_mut_pr2), SP_global_cat, mut_pr2),
            )

        # 3. Recombine candidates and clip numerical dimensions to domain bounds
        candidates_matrix = np.vstack((new_FH, new_PR1, new_PR2))
        if n_num > 0:
            lb_num = np.asarray(self.problem.lb, dtype=float)[self.num_idx]
            ub_num = np.asarray(self.problem.ub, dtype=float)[self.num_idx]
            candidates_matrix[:, self.num_idx] = np.clip(
                candidates_matrix[:, self.num_idx], lb_num, ub_num
            )

        # 4. Evaluate offspring population
        pop_offspring = []
        for pos in candidates_matrix:
            agent = self.generate_empty_agent(pos)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos)
            pop_offspring.append(agent)

        if self.mode in self.AVAILABLE_MODES:
            pop_offspring = self.update_target_for_population(pop_offspring)

        # 5. Individual (1-to-1) elitist replacement to prevent categorical takeover
        off_fh = pop_offspring[:n]
        off_pr1 = pop_offspring[n : n + m]
        off_pr2 = pop_offspring[n + m :]

        is_min = (self.problem.minmax == "min")
        pick_best = (
            (lambda group: min(group, key=lambda a: a.target.fitness))
            if is_min
            else (lambda group: max(group, key=lambda a: a.target.fitness))
        )

        new_pop = []
        for i in range(n):
            new_pop.append(pick_best([fh_agents[i], off_fh[i]]))
        for j in range(m):
            new_pop.append(pick_best([pr_agents[j], off_pr1[j], off_pr2[j]]))

        self.pop = new_pop
