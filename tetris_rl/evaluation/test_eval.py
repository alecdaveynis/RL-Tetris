"""
Held-out test evaluation: game runner, per-game records and statistics.

Used by ``scripts/run_test_evaluation.py``. Kept free of experiment-specific
paths so the same file can run on another machine (e.g. slow agents evaluated separately) and
produce per-game CSV rows in exactly the same schema, on the same TEST_SEEDS.

Per game we record: score, lines, pieces placed, whether the game topped out
before the piece cap, the number of 1/2/3/4-line clears, and wall time.

Statistics:
  * percentile bootstrap CIs (default 10k resamples) for mean / median;
  * for agents trained with several seeds, a two-level bootstrap (resample
    training seeds, then test games) so the CI includes training-seed variance;
  * paired comparisons on the per-game difference (games are paired by test
    seed): paired bootstrap CI + Wilcoxon signed-rank test.
"""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from tetris_rl.engine import LINE_SCORES
from tetris_rl.environment import TetrisEnv


# --------------------------------------------------------------------------- games


@dataclass
class TestGame:
    agent: str          # display / grouping name, e.g. "lam0.1"
    train_seed: int     # training seed of the model (-1 for non-learned agents)
    max_pieces: int     # piece cap of this setting
    seed: int           # test game seed
    score: int
    lines: int
    pieces: int
    topped_out: int     # 1 = game over before reaching the cap
    clears_1: int
    clears_2: int
    clears_3: int
    clears_4: int
    seconds: float

    @classmethod
    def field_names(cls) -> list[str]:
        return [f.name for f in fields(cls)]


def play_test_game(
    agent,
    seed: int,
    max_pieces: int,
    *,
    agent_name: str = "agent",
    train_seed: int = -1,
) -> TestGame:
    """Greedy game on ``seed`` up to ``max_pieces`` placements."""
    env = TetrisEnv(seed=int(seed))
    _, info = env.reset(seed=int(seed))
    clears = [0, 0, 0, 0]
    t0 = time.perf_counter()
    terminated = False
    while not terminated and env.engine.pieces_placed < max_pieces:
        if info["n_legal"] == 0:
            terminated = True
            break
        action = agent.select_action(env, explore=False)
        _, _, terminated, _, info = env.step(action)
        n = int(info.get("lines_cleared", 0))
        if n:
            clears[n - 1] += 1
    eng = env.engine
    # Score must be fully explained by the clear counts (engine pays LINE_SCORES).
    assert eng.score == sum(c * LINE_SCORES[i + 1] for i, c in enumerate(clears))
    return TestGame(
        agent=agent_name,
        train_seed=int(train_seed),
        max_pieces=int(max_pieces),
        seed=int(seed),
        score=int(eng.score),
        lines=int(eng.lines_cleared_total),
        pieces=int(eng.pieces_placed),
        topped_out=int(bool(eng.game_over) and eng.pieces_placed < max_pieces),
        clears_1=clears[0],
        clears_2=clears[1],
        clears_3=clears[2],
        clears_4=clears[3],
        seconds=time.perf_counter() - t0,
    )


def play_test_games(
    agent_factory: Callable[[int], object],
    seeds: Sequence[int],
    max_pieces: int,
    *,
    agent_name: str,
    train_seed: int = -1,
) -> list[TestGame]:
    """``agent_factory(game_seed)`` builds a fresh agent per game, so results do
    not depend on game order / chunking (tie-breaking RNGs are re-seeded)."""
    return [
        play_test_game(agent_factory(int(s)), int(s), max_pieces,
                       agent_name=agent_name, train_seed=train_seed)
        for s in seeds
    ]


def write_games_csv(path: str | Path, games: Iterable[TestGame], append: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or not append
    with path.open("a" if append else "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TestGame.field_names())
        if new:
            w.writeheader()
        for g in games:
            w.writerow(asdict(g))


def read_games_csv(path: str | Path) -> list[TestGame]:
    out = []
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            out.append(TestGame(
                agent=row["agent"], train_seed=int(row["train_seed"]),
                max_pieces=int(row["max_pieces"]), seed=int(row["seed"]),
                score=int(row["score"]), lines=int(row["lines"]), pieces=int(row["pieces"]),
                topped_out=int(row["topped_out"]),
                clears_1=int(row["clears_1"]), clears_2=int(row["clears_2"]),
                clears_3=int(row["clears_3"]), clears_4=int(row["clears_4"]),
                seconds=float(row["seconds"]),
            ))
    return out


# --------------------------------------------------------------------------- stats


def bootstrap_ci(
    x: np.ndarray,
    stat: Callable[[np.ndarray], np.ndarray] = lambda a: a.mean(axis=-1),
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI of ``stat`` over the last axis of resampled ``x``."""
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    vals = stat(x[idx])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def two_level_bootstrap_ci(
    mat: np.ndarray,
    stat: str = "mean",
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """
    CI for an agent trained with several seeds. ``mat`` has shape
    (n_train_seeds, n_games), paired by test game. Each replicate resamples
    training seeds (rows) and test games (columns) with replacement, then takes
    the statistic of the per-game seed-averaged score.
    """
    mat = np.asarray(mat, dtype=np.float64)
    k, n = mat.shape
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        rows = rng.integers(0, k, size=k)
        cols = rng.integers(0, n, size=n)
        per_game = mat[np.ix_(rows, cols)].mean(axis=0)
        out[b] = per_game.mean() if stat == "mean" else np.median(per_game)
    lo, hi = np.quantile(out, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def wilcoxon_signed_rank(d: np.ndarray) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank test on paired differences ``d``.
    Returns (statistic, p-value). Uses scipy when available (zero differences
    dropped, 'wilcox' method), else a tie-corrected normal approximation."""
    d = np.asarray(d, dtype=np.float64)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0, 1.0
    try:
        from scipy.stats import wilcoxon

        res = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except ImportError:  # pragma: no cover - fallback
        from math import erf, sqrt

        a = np.abs(d)
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty(len(a))
        sa = a[order]
        i = 0
        tie_term = 0.0
        while i < len(a):
            j = i
            while j + 1 < len(a) and sa[j + 1] == sa[i]:
                j += 1
            ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
            t = j - i + 1
            tie_term += t ** 3 - t
            i = j + 1
        w_plus = ranks[d > 0].sum()
        w_minus = ranks[d < 0].sum()
        n = len(d)
        mu = n * (n + 1) / 4
        sigma = sqrt(n * (n + 1) * (2 * n + 1) / 24 - tie_term / 48)
        z = (min(w_plus, w_minus) - mu) / sigma if sigma > 0 else 0.0
        p = 2 * 0.5 * (1 + erf(z / sqrt(2)))
        return float(min(w_plus, w_minus)), float(min(1.0, p))


def summarize_games(games: Sequence[TestGame], n_boot: int = 10_000, seed: int = 0) -> dict:
    """Metrics for one (agent, train_seed, cap) set of games."""
    score = np.array([g.score for g in games], dtype=np.float64)
    lines = np.array([g.lines for g in games], dtype=np.float64)
    clears = np.array([[g.clears_1, g.clears_2, g.clears_3, g.clears_4] for g in games], dtype=np.float64)
    tot_lines = float(lines.sum())
    return {
        "n_games": len(games),
        "mean_score": float(score.mean()),
        "mean_ci": bootstrap_ci(score, n_boot=n_boot, seed=seed),
        "median_score": float(np.median(score)),
        "median_ci": bootstrap_ci(score, stat=lambda a: np.median(a, axis=-1), n_boot=n_boot, seed=seed),
        "std_score": float(score.std(ddof=1)) if len(score) > 1 else 0.0,
        "mean_lines": float(lines.mean()),
        "top_out_rate": float(np.mean([g.topped_out for g in games])),
        "mean_pieces": float(np.mean([g.pieces for g in games])),
        "clears_per_game": clears.mean(axis=0).tolist(),
        # share of cleared LINES that came from 1/2/3/4-line clears
        "line_share": ((clears * np.arange(1, 5)).sum(axis=0) / tot_lines).tolist()
        if tot_lines > 0 else [0.0] * 4,
        "points_per_line": float(score.sum() / tot_lines) if tot_lines > 0 else 0.0,
        "sec_per_game": float(np.mean([g.seconds for g in games])),
        "ms_per_piece": float(1000 * sum(g.seconds for g in games) / max(1, sum(g.pieces for g in games))),
    }


def score_matrix(games: Sequence[TestGame], seeds: Sequence[int], value: str = "score") -> tuple[list[int], np.ndarray]:
    """(train_seeds, matrix[train_seed, test_game]) aligned to ``seeds``. Raises if
    any (train_seed, test seed) is missing."""
    by: dict[int, dict[int, float]] = {}
    for g in games:
        by.setdefault(g.train_seed, {})[g.seed] = float(getattr(g, value))
    tss = sorted(by)
    mat = np.array([[by[t][s] for s in seeds] for t in tss], dtype=np.float64)
    return tss, mat


def paired_comparison(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict:
    """
    Paired comparison A - B. ``a``/``b`` are (k_a, n) / (k_b, n) score matrices
    over the same n test games (k = training seeds; 1 for a single model).
    When both have the same k the training seeds are paired (seed s vs seed s).
    CI: two-level bootstrap if either side has k > 1, else plain paired bootstrap.
    Wilcoxon: on the per-game difference of seed-averaged scores.
    """
    a = np.atleast_2d(np.asarray(a, dtype=np.float64))
    b = np.atleast_2d(np.asarray(b, dtype=np.float64))
    n = a.shape[1]
    assert b.shape[1] == n
    d_game = a.mean(axis=0) - b.mean(axis=0)
    rng = np.random.default_rng(seed)
    if a.shape[0] == 1 and b.shape[0] == 1:
        lo, hi = bootstrap_ci(d_game, n_boot=n_boot, seed=seed)
        method = "paired bootstrap over test games"
    else:
        paired_seeds = a.shape[0] == b.shape[0] and a.shape[0] > 1
        reps = np.empty(n_boot)
        for i in range(n_boot):
            cols = rng.integers(0, n, size=n)
            ra = rng.integers(0, a.shape[0], size=a.shape[0])
            rb = ra if paired_seeds else rng.integers(0, b.shape[0], size=b.shape[0])
            reps[i] = (a[np.ix_(ra, cols)].mean() - b[np.ix_(rb, cols)].mean())
        lo, hi = (float(v) for v in np.quantile(reps, [0.025, 0.975]))
        method = ("two-level bootstrap (training seeds paired, test games)" if paired_seeds
                  else "two-level bootstrap (training seeds, test games)")
    w, p = wilcoxon_signed_rank(d_game)
    return {
        "mean_diff": float(d_game.mean()),
        "ci": (float(lo), float(hi)),
        "median_game_diff": float(np.median(d_game)),
        "frac_games_a_better": float(np.mean(d_game > 0)),
        "wilcoxon_stat": w,
        "wilcoxon_p": p,
        "ci_method": method,
        "k_a": int(a.shape[0]),
        "k_b": int(b.shape[0]),
        "n_games": int(n),
    }


__all__ = [
    "TestGame",
    "bootstrap_ci",
    "paired_comparison",
    "play_test_game",
    "play_test_games",
    "read_games_csv",
    "score_matrix",
    "summarize_games",
    "two_level_bootstrap_ci",
    "wilcoxon_signed_rank",
    "write_games_csv",
]
