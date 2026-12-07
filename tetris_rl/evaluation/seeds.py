"""
Central registry of every seed range used in the project, plus the held-out
TEST_SEEDS used ONLY for final reporting (scripts/run_test_evaluation.py).

Rule: test seeds are never used to pick models, checkpoints or hyper-parameters.
Model selection uses VALIDATION_SEEDS (train_dqn) only.

Why a new range? The historical "test" seeds 0..99 (``TEST_SEED_BASE = 0``)
overlap the from-scratch DQN training episodes (``--seed 42`` -> episode seeds
43, 44, ...), so they are not held out. TEST_SEEDS below is a fresh range that
is asserted disjoint from everything else at import time.
"""

from __future__ import annotations

from typing import Iterable

from tetris_rl.training.demos import DEMO_TRAIN_SEEDS, DEMO_VAL_SEEDS
from tetris_rl.training.diagnostics import DIAG_HEURISTIC_SEEDS, DIAG_RANDOM_SEEDS
from tetris_rl.training.train_dqn import VALIDATION_SEEDS

# Held-out test games: 200 seeds, final reporting only.
TEST_SEEDS: tuple[int, ...] = tuple(range(1_000_000, 1_000_200))

# Each RL training run uses episode seeds base + k (k = 1, 2, ...). We reserve
# 100k seeds per base, far more than any run's episode count.
TRAIN_SEED_SPAN = 100_000
TRAIN_SEED_BASES: dict[str, int] = {
    # imitation-regularised DQN (scripts/run_imitation_experiment.py)
    "imitreg_seed42": 400_000,
    "imitreg_seed43": 500_000,
    "imitreg_seed44": 600_000,
    "imitreg_seed45": 700_000,
    # PPO (tetris_rl/training/train_ppo.py): base + 20_000 * ((seed - 42) mod 5),
    # five 20k blocks shared by all PPO variants (common random numbers).
    "ppo": 800_000,
    # Score-optimization runs (score-aligned reward / features; scripts/run_score_experiment.py).
    "score_seed42": 1_100_000,
    "score_seed43": 1_200_000,
    "score_seed44": 1_300_000,
    "score_seed45": 1_400_000,
}
# Heuristic weight tuning (CEM, scripts/tune_heuristic_cem.py) — never used for evaluation.
TUNING_SEEDS: tuple[int, ...] = tuple(range(900_000, 900_100))

# From-scratch DQN runs used ``--seed S`` with episode seeds S+1 .. S+episodes
# (S = 42, <= ~5000 episodes); bound it generously.
FROM_SCRATCH_TRAIN_SEEDS: tuple[int, ...] = tuple(range(0, 20_000))
# Historical evaluation range (compare.py / compare_ab.py --seed 0).
LEGACY_EVAL_SEEDS: tuple[int, ...] = tuple(range(0, 100))


def _ranges() -> dict[str, set[int]]:
    out: dict[str, set[int]] = {
        "validation": set(VALIDATION_SEEDS),
        "diag_heuristic": set(DIAG_HEURISTIC_SEEDS),
        "diag_random": set(DIAG_RANDOM_SEEDS),
        "demo_train": set(DEMO_TRAIN_SEEDS),
        "demo_val": set(DEMO_VAL_SEEDS),
        "tuning": set(TUNING_SEEDS),
        "from_scratch_train": set(FROM_SCRATCH_TRAIN_SEEDS),
    }
    for name, base in TRAIN_SEED_BASES.items():
        out[f"train_{name}"] = set(range(base, base + TRAIN_SEED_SPAN))
    return out


def overlapping(seeds: Iterable[int]) -> dict[str, int]:
    """Number of ``seeds`` that fall in each registered non-test range."""
    s = set(int(x) for x in seeds)
    return {name: len(s & r) for name, r in _ranges().items() if s & r}


def assert_test_seeds_disjoint(seeds: Iterable[int] = TEST_SEEDS) -> None:
    """Raise AssertionError if any test seed is in a training / selection range."""
    bad = overlapping(seeds)
    assert not bad, f"test seeds overlap other seed ranges: {bad}"


def assert_train_ranges_disjoint() -> None:
    """All registered training / tuning / selection ranges are pairwise disjoint
    (the legacy 0..99 eval range is a subset of the from-scratch block on purpose)."""
    items = list(_ranges().items())
    for i, (na, ra) in enumerate(items):
        for nb, rb in items[i + 1 :]:
            assert not (ra & rb), f"seed ranges {na} and {nb} overlap"


assert_test_seeds_disjoint()
assert_train_ranges_disjoint()

__all__ = [
    "TEST_SEEDS",
    "TRAIN_SEED_BASES",
    "TRAIN_SEED_SPAN",
    "TUNING_SEEDS",
    "assert_test_seeds_disjoint",
    "assert_train_ranges_disjoint",
    "overlapping",
]
