"""
Rectified Fire Hawk Optimizer (FHO) Baseline.

Implements the standard continuous Fire Hawk Optimizer formulation with invariant
Fire Hawk allocation (20% of population), vectorized Euclidean Voronoi territory
partitioning, and strict (mu + lambda) elitist truncation selection. Used as the
base optimizer for the `FHO-Round` and `FHO-OHE` comparative baselines.

Author / Contact:
    Abduh Riski (riski.fmipa@unej.ac.id, abduhriski@gmail.com)
"""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class FHO(Optimizer):
    """
    Rectified Fire Hawk Optimizer (FHO) baseline for continuous search spaces.

    Key properties:
      1. Invariant Fire Hawk allocation: `n = max(2, int(0.20 * pop_size))`.
      2. Vectorized Euclidean Voronoi territory partitioning.
      3. Strict (mu + lambda) elitist truncation selection.
    """

    OPT_INFO = OptInfo(
        name="Rectified Fire Hawk Optimizer (FHO)",
        year=2026,
        difficulty="medium",
        kind="variant",
        scientific_status="normal",
    )

    def __init__(self, epoch: int = 1000, pop_size: int = 50, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.set_parameters(["epoch", "pop_size"])
        self.sort_flag = False

    def evolve(self, epoch: int) -> None:
        """Execute one iteration of standard FHO position updates and truncation selection."""
        n = max(2, int(0.20 * self.pop_size))
        m = self.pop_size - n

        _, sorted_indices = self.get_sorted_population(self.pop, self.problem.minmax)
        pos_list = np.array([agent.solution for agent in self.pop])
        FH = pos_list[sorted_indices[:n]]
        PR = pos_list[sorted_indices[n:]]
        g_best_pos = self.g_best.solution

        dist = np.linalg.norm(FH[:, np.newaxis, :] - PR[np.newaxis, :, :], axis=2)
        territory_assignments = np.argmin(dist, axis=0)

        r1 = self.generator.random((n, 1))
        r2 = self.generator.random((n, 1))
        rand_offsets = self.generator.integers(1, n, size=n)
        near_indices = (np.arange(n) + rand_offsets) % n
        new_FH = FH + (r1 * g_best_pos - r2 * FH[near_indices])

        SP_global = np.mean(PR, axis=0)
        SP_local_matrix = np.zeros_like(PR)
        for l_idx in range(n):
            mask = (territory_assignments == l_idx)
            if np.any(mask):
                SP_local_matrix[mask] = np.mean(PR[mask], axis=0)

        FH_assigned = FH[territory_assignments]
        r3 = self.generator.random((m, 1))
        r4 = self.generator.random((m, 1))
        new_PR1 = PR + (r3 * FH_assigned - r4 * SP_local_matrix)

        alt_offsets = self.generator.integers(1, n, size=m)
        alter_indices = (territory_assignments + alt_offsets) % n
        FH_alter = FH[alter_indices]

        r5 = self.generator.random((m, 1))
        r6 = self.generator.random((m, 1))
        new_PR2 = PR + (r5 * FH_alter - r6 * SP_global)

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

        combined_pool = self.pop + pop_offspring
        _, sorted_pool_indices = self.get_sorted_population(combined_pool, self.problem.minmax)
        self.pop = [combined_pool[idx] for idx in sorted_pool_indices[: self.pop_size]]
