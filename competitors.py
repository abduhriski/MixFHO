"""
Comparative Algorithms and Internal Ablation Registries for MixFHO Experiments.

Contains:
  - `FHO_SI`: Shift-Invariant FHO with individual elitist selection (without Gower
    distance or categorical operators), used in the internal ablation ladder.
  - `DEmv`: Faithful implementation of Hybrid Differential Evolution for Mixed-Variable
    Optimization Problems (Lin et al., 2018, Information Sciences 466, 170-188).
  - `get_ablation_algos`: Registry of the 6 internal FHO variants (Group A).
  - `get_comparative_algos`: Registry of the 7 comparative algorithms (Group B).

Author / Contact:
    Abduh Riski (riski.fmipa@unej.ac.id, abduhriski@gmail.com)
"""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo
from mealpy.evolutionary_based.GA import BaseGA
from mealpy.swarm_based.PSO import OriginalPSO
from mealpy.swarm_based.GWO import OriginalGWO

from RFHOasFHO import FHO
from mix_fho import MixFHO


class FHO_SI(Optimizer):
    """
    Shift-Invariant Fire Hawk Optimizer (`FHO-SI-Round`) with individual elitist
    selection, Euclidean territory distance, and no categorical operators.

    Used in the internal ablation study to isolate the contribution of numerical
    shift-invariance from the Gower distance and dual-mechanism updates of MixFHO.
    """

    OPT_INFO = OptInfo(
        name="Shift-Invariant Fire Hawk Optimizer (FHO-SI)",
        year=2026,
        difficulty="medium",
        kind="variant",
        scientific_status="normal",
    )

    def __init__(
        self,
        epoch: int = 1000,
        pop_size: int = 30,
        fh_ratio: float = 0.20,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 1000000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.fh_ratio = float(fh_ratio)
        self.set_parameters(["epoch", "pop_size", "fh_ratio"])
        self.sort_flag = False

    def initialization(self) -> None:
        super().initialization()
        lb = np.asarray(self.problem.lb, dtype=float)
        ub = np.asarray(self.problem.ub, dtype=float)
        raw_ranges = ub - lb
        self.ranges = np.where(raw_ranges > 0, raw_ranges, 1.0)

    def _get_progress(self, epoch: int) -> float:
        max_fe = getattr(getattr(self, "termination", None), "max_fe", None)
        if max_fe is not None and max_fe > 0:
            nfe = getattr(self, "nfe_counter", 0)
            return float(np.clip(nfe / max_fe, 0.0, 1.0))
        return float(np.clip(epoch / max(1, self.epoch), 0.0, 1.0))

    def evolve(self, epoch: int) -> None:
        n = max(2, int(self.fh_ratio * self.pop_size))
        m = self.pop_size - n
        dim = self.problem.n_dims
        progress = self._get_progress(epoch)

        _, sorted_indices = self.get_sorted_population(self.pop, self.problem.minmax)
        fh_agents = [self.pop[idx] for idx in sorted_indices[:n]]
        pr_agents = [self.pop[idx] for idx in sorted_indices[n:]]

        FH = np.array([a.solution for a in fh_agents], dtype=float)
        PR = np.array([a.solution for a in pr_agents], dtype=float)
        g_best_pos = np.asarray(self.g_best.solution, dtype=float)

        # Full Euclidean distance across all dimensions (categories treated numerically)
        dist = np.linalg.norm(FH[:, np.newaxis, :] - PR[np.newaxis, :, :], axis=2)
        territory_assignments = np.argmin(dist, axis=0)

        rand_offsets = self.generator.integers(1, n, size=n)
        near_indices = (np.arange(n) + rand_offsets) % n
        FH_near = FH[near_indices]

        FH_assigned = FH[territory_assignments]
        alt_offsets = self.generator.integers(1, n, size=m)
        alter_indices = (territory_assignments + alt_offsets) % n
        FH_alter = FH[alter_indices]

        # Shift-invariant differential update across all dimensions
        r1 = self.generator.uniform(0.0, 1.5, size=(n, dim))
        r2 = self.generator.uniform(-0.5, 0.5, size=(n, dim))
        new_FH = FH + r1 * (g_best_pos - FH) + r2 * (FH - FH_near)

        SP_global = np.mean(PR, axis=0)
        SP_local = np.zeros_like(PR)
        for l_idx in range(n):
            mask = (territory_assignments == l_idx)
            if np.any(mask):
                SP_local[mask] = np.mean(PR[mask], axis=0)

        r3 = self.generator.uniform(0.0, 1.5, size=(m, dim))
        r4 = self.generator.uniform(0.0, 1.0, size=(m, dim))
        new_PR1 = PR + r3 * (FH_assigned - PR) + r4 * (SP_local - PR)

        r5 = self.generator.uniform(0.0, 1.5, size=(m, dim))
        r6 = self.generator.uniform(-0.5, 0.5, size=(m, dim))
        sigma = 0.05 * self.ranges * ((1.0 - progress) ** 2)
        noise = self.generator.normal(0.0, sigma, size=(m, dim))
        new_PR2 = PR + r5 * (FH_alter - PR) + r6 * (SP_global - PR) + noise

        candidates_matrix = np.vstack((new_FH, new_PR1, new_PR2))
        candidates_matrix = np.clip(candidates_matrix, self.problem.lb, self.problem.ub)

        pop_offspring = []
        for pos in candidates_matrix:
            agent = self.generate_empty_agent(pos)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos)
            pop_offspring.append(agent)

        if self.mode in self.AVAILABLE_MODES:
            pop_offspring = self.update_target_for_population(pop_offspring)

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


class DEmv(Optimizer):
    """
    Hybrid Differential Evolution for Mixed-Variable Optimization Problems (DE_MV).

    Faithful implementation of Lin et al. (2018), Information Sciences 466, 170-188
    (Algorithms 2 & 3):
      - Continuous & ordinal (relaxed): classic DE/rand/1/bin.
      - Categorical (nominal): set-based DE/rand/1/bin (Eqs. 6-9).
      - Selection: greedy individual replacement (Eq. 3).
    """

    OPT_INFO = OptInfo(
        name="Hybrid Differential Evolution for MVOPs (DEmv)",
        year=2018,
        difficulty="medium",
        kind="variant",
        scientific_status="normal",
    )

    def __init__(
        self,
        epoch: int = 1000,
        pop_size: int = 30,
        var_types: list = None,
        wf: float = 0.5,
        cr: float = 0.5,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 1000000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.var_types = var_types
        self.wf = float(wf)
        self.cr = float(cr)
        self.set_parameters(["epoch", "pop_size", "wf", "cr"])
        self.sort_flag = False

    def initialization(self) -> None:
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
        if len(self.cat_idx) > 0:
            self.cat_lb = np.rint(lb[self.cat_idx]).astype(int)
            self.cat_ub = np.rint(ub[self.cat_idx]).astype(int)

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

    def evolve(self, epoch: int) -> None:
        np_size = self.pop_size
        n_num = len(self.num_idx)
        n_cat = len(self.cat_idx)

        pop_pos = np.array([a.solution for a in self.pop], dtype=float)
        lb = np.asarray(self.problem.lb, dtype=float)
        ub = np.asarray(self.problem.ub, dtype=float)

        trials = np.empty_like(pop_pos)

        for i in range(np_size):
            # Sample 3 mutually distinct indices r1, r2, r3 != i
            pool = np.delete(np.arange(np_size), i)
            r1, r2, r3 = self.generator.choice(pool, size=3, replace=False)

            x_i = pop_pos[i]
            x_r1, x_r2, x_r3 = pop_pos[r1], pop_pos[r2], pop_pos[r3]
            u_i = x_i.copy()

            # 1. Continuous & ordinal: classic DE/rand/1/bin
            if n_num > 0:
                v_num = x_r1[self.num_idx] + self.wf * (x_r2[self.num_idx] - x_r3[self.num_idx])
                v_num = np.clip(v_num, lb[self.num_idx], ub[self.num_idx])
                j_rand_num = self.generator.integers(0, n_num)
                mask_num = self.generator.random(n_num) < self.cr
                mask_num[j_rand_num] = True
                u_i[self.num_idx] = np.where(mask_num, v_num, x_i[self.num_idx])

            # 2. Categorical: set-based DE/rand/1/bin (Lin et al., 2018, Eqs. 6-9)
            if n_cat > 0:
                c_r1 = x_r1[self.cat_idx]
                c_r2 = x_r2[self.cat_idx]
                c_r3 = x_r3[self.cat_idx]

                diff_nonempty = (c_r2 != c_r3)
                take_diff = diff_nonempty & (self.generator.random(n_cat) < self.wf)
                v_cat = np.where(take_diff, c_r2, c_r1)

                j_rand_cat = self.generator.integers(0, n_cat)
                mask_cat = self.generator.random(n_cat) < self.cr
                mask_cat[j_rand_cat] = True
                u_i[self.cat_idx] = np.where(mask_cat, v_cat, x_i[self.cat_idx])

            trials[i] = u_i

        # Evaluate all trial vectors
        pop_offspring = []
        for pos in trials:
            agent = self.generate_empty_agent(pos)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos)
            pop_offspring.append(agent)

        if self.mode in self.AVAILABLE_MODES:
            pop_offspring = self.update_target_for_population(pop_offspring)

        # Greedy individual selection (Eq. 3)
        is_min = (self.problem.minmax == "min")
        for i in range(np_size):
            if is_min:
                if pop_offspring[i].target.fitness < self.pop[i].target.fitness:
                    self.pop[i] = pop_offspring[i]
            else:
                if pop_offspring[i].target.fitness > self.pop[i].target.fitness:
                    self.pop[i] = pop_offspring[i]


def get_ablation_algos(var_types: list, pop_size: int = 30, max_epoch: int = 100000) -> dict:
    """
    Group A: Internal ablation ladder of 6 FHO variants (free of confounding factors).

    Returns a mapping `{name: (builder_callable, use_ohe_problem)}`.
    """
    return {
        "FHO-Round":       (lambda: FHO(epoch=max_epoch, pop_size=pop_size), False),
        "FHO-OHE":         (lambda: FHO(epoch=max_epoch, pop_size=pop_size), True),
        "FHO-SI-Round":    (lambda: FHO_SI(epoch=max_epoch, pop_size=pop_size, fh_ratio=0.20), False),
        "MixFHO-RandTerr": (lambda: MixFHO(epoch=max_epoch, pop_size=pop_size, var_types=var_types, fh_ratio=0.20, distance_mode="random"), False),
        "MixFHO-NumDist":  (lambda: MixFHO(epoch=max_epoch, pop_size=pop_size, var_types=var_types, fh_ratio=0.20, distance_mode="numeric_only"), False),
        "MixFHO":          (lambda: MixFHO(epoch=max_epoch, pop_size=pop_size, var_types=var_types, fh_ratio=0.20, distance_mode="gower"), False),
    }


def get_comparative_algos(var_types: list, pop_size: int = 30, max_epoch: int = 100000) -> dict:
    """
    Group B: External comparative suite (7 algorithms: MixFHO vs FHO baselines, GA, PSO, GWO, DEmv).

    Returns a mapping `{name: (builder_callable, use_ohe_problem)}`.
    """
    return {
        "MixFHO":    (lambda: MixFHO(epoch=max_epoch, pop_size=pop_size, var_types=var_types, fh_ratio=0.20, distance_mode="gower"), False),
        "FHO-Round": (lambda: FHO(epoch=max_epoch, pop_size=pop_size), False),
        "FHO-OHE":   (lambda: FHO(epoch=max_epoch, pop_size=pop_size), True),
        "GA":        (lambda: BaseGA(epoch=max_epoch, pop_size=pop_size), False),
        "PSO":       (lambda: OriginalPSO(epoch=max_epoch, pop_size=pop_size), False),
        "GWO":       (lambda: OriginalGWO(epoch=max_epoch, pop_size=pop_size), False),
        "DEmv":      (lambda: DEmv(epoch=max_epoch, pop_size=pop_size, var_types=var_types, wf=0.5, cr=0.5), False),
    }
