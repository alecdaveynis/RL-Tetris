#!/usr/bin/env python3
"""
Tune the linear heuristic's weights for game SCORE with the noisy
cross-entropy method (Szita & Lőrincz, 2006).

Parameters: one weight per tetris_rl.agents.tuned_heuristic.HEURISTIC_FEATURES
(lines, aggregate height, holes, bumpiness, well depths, row/column transitions,
Tetris-ready, score gained, max height). The heuristic is scale-invariant, so
the search starts at the default weights (0.76, -0.51, -0.36, -0.18, 0, ...).

Each iteration: sample N weight vectors from a diagonal Gaussian, score each by
the mean game score over K games (500-piece cap) on the dedicated TUNING_SEEDS
(900,000+; never used for evaluation) -- the same K games for every candidate
in an iteration (common random numbers), new games each iteration -- keep the
top rho*N, refit mean / variance and add decreasing noise Z_t to the variance.

Final weights = the last mean. They are then compared with the default weights
on the VALIDATION seeds (score + clear breakdown).

    python scripts/tune_heuristic_cem.py --iters 15 --pop 40 --games 8 --workers 6
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tetris_rl.agents.tuned_heuristic import DEFAULT_HEURISTIC_WEIGHTS, HEURISTIC_FEATURES  # noqa: E402
from tetris_rl.evaluation.seeds import TUNING_SEEDS  # noqa: E402
from tetris_rl.training.train_dqn import VALIDATION_SEEDS  # noqa: E402


def _games(vec: np.ndarray, seeds: list[int], max_pieces: int) -> list[dict]:
    from tetris_rl.agents.tuned_heuristic import TunedHeuristic
    from tetris_rl.evaluation.test_eval import play_test_game

    out = []
    for s in seeds:
        g = play_test_game(TunedHeuristic.from_vector(vec, seed=s), s, max_pieces)
        out.append({"seed": s, "score": g.score, "lines": g.lines, "pieces": g.pieces, "topped_out": g.topped_out,
                    "c": [g.clears_1, g.clears_2, g.clears_3, g.clears_4]})
    return out


def _fitness(args) -> float:
    vec, seeds, max_pieces = args
    return float(np.mean([g["score"] for g in _games(vec, seeds, max_pieces)]))


def summarize(games: list[dict]) -> dict:
    sc = np.array([g["score"] for g in games], float)
    ln = np.array([g["lines"] for g in games], float)
    c = np.array([g["c"] for g in games], float)
    return {"mean_score": float(sc.mean()), "median_score": float(np.median(sc)), "mean_lines": float(ln.mean()),
            "top_out_rate": float(np.mean([g["topped_out"] for g in games])),
            "mean_pieces": float(np.mean([g["pieces"] for g in games])),
            "clears_per_game": c.mean(axis=0).tolist(),
            "points_per_line": float(sc.sum() / ln.sum()) if ln.sum() else 0.0, "n_games": len(games)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--pop", type=int, default=40)
    ap.add_argument("--elite-frac", type=float, default=0.25)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--max-pieces", type=int, default=500)
    ap.add_argument("--init-std", type=float, default=0.5)
    ap.add_argument("--noise", type=float, default=0.1, help="Z_0 added to the variance; decays linearly to 0")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-games", type=int, default=50)
    ap.add_argument("--out-dir", default="results/cem")
    ap.add_argument("--max-wall-minutes", type=float, default=80.0)
    args = ap.parse_args()

    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    d = len(HEURISTIC_FEATURES)
    default = np.array([DEFAULT_HEURISTIC_WEIGHTS.get(k, 0.0) for k in HEURISTIC_FEATURES])
    mu = default.copy()
    var = np.full(d, args.init_std ** 2)
    n_elite = max(2, int(round(args.elite_frac * args.pop)))
    hist_f = (out / "history.csv").open("w", newline="")
    hw = csv.writer(hist_f)
    hw.writerow(["iter", "seeds", "best", "elite_mean", "pop_mean", "mean_vec_fitness", "wall_s", *[f"mu_{k}" for k in HEURISTIC_FEATURES],
                 *[f"sd_{k}" for k in HEURISTIC_FEATURES]])
    t0 = time.time()
    seed_pool = list(TUNING_SEEDS)
    best_overall = (-1.0, mu.copy())
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for it in range(args.iters):
            ti = time.time()
            seeds = [seed_pool[(it * args.games + j) % len(seed_pool)] for j in range(args.games)]
            pop = mu + rng.standard_normal((args.pop, d)) * np.sqrt(var)
            pop[0] = mu  # also score the current mean on the same games
            fit = np.array(list(ex.map(_fitness, [(v, seeds, args.max_pieces) for v in pop])))
            order = np.argsort(-fit)
            elite = pop[order[:n_elite]]
            if fit[order[0]] > best_overall[0]:
                best_overall = (float(fit[order[0]]), pop[order[0]].copy())
            noise = max(0.0, args.noise * (1 - it / max(1, args.iters - 1)))
            mu_fit = float(fit[0])
            mu = elite.mean(axis=0)
            var = elite.var(axis=0) + noise
            row = [it, f"{seeds[0]}-{seeds[-1]}", float(fit.max()), float(fit[order[:n_elite]].mean()), float(fit.mean()),
                   mu_fit, time.time() - ti, *mu.tolist(), *np.sqrt(var).tolist()]
            hw.writerow(row)
            hist_f.flush()
            print(f"iter {it:2d}: best={fit.max():8.0f} elite={fit[order[:n_elite]].mean():8.0f} "
                  f"pop={fit.mean():8.0f} prev-mean-vec={mu_fit:8.0f} ({time.time() - ti:.0f}s) "
                  f"mu={np.round(mu, 2).tolist()}", flush=True)
            json.dump({"weights": dict(zip(HEURISTIC_FEATURES, mu.tolist())), "iter": it},
                      (out / "weights_latest.json").open("w"), indent=2)
            if (time.time() - t0) / 60 > args.max_wall_minutes:
                print("wall-clock limit reached; stopping", flush=True)
                break
        hist_f.close()
        final = dict(zip(HEURISTIC_FEATURES, mu.tolist()))
        (out / "weights.json").write_text(json.dumps({"weights": final, "iters_done": it + 1,
                                                      "tuning_seconds": time.time() - t0}, indent=2))
        # validation comparison (default vs tuned), split over workers
        vs = list(VALIDATION_SEEDS)[: args.val_games]
        chunks = [vs[i::args.workers] for i in range(args.workers)]
        res = {}
        for name, vec in (("default", default), ("tuned", mu)):
            gs = [g for part in ex.map(_games, [vec] * len(chunks), chunks, [args.max_pieces] * len(chunks)) for g in part]
            res[name] = summarize(gs)
    (out / "validation.json").write_text(json.dumps(res, indent=2))
    lines = ["# CEM-tuned heuristic\n",
             f"Noisy CEM: {it + 1} iterations × {args.pop} candidates × {args.games} games (500-piece cap) on tuning "
             f"seeds {TUNING_SEEDS[0]}+; elite {n_elite}; initial sd {args.init_std}, noise {args.noise} → 0. "
             f"Wall {time.time() - t0:.0f}s.\n",
             "| Feature | Default | Tuned |", "|---|---:|---:|"]
    for k, a, b in zip(HEURISTIC_FEATURES, default, mu):
        lines.append(f"| {k} | {a:+.3f} | {b:+.3f} |")
    lines += ["", f"Validation ({args.val_games} games, seeds 100000+):\n",
              "| Weights | Mean score | Median | Lines | Top-out | Clears/game 1/2/3/4 | Pts/line |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in res.items():
        c = r["clears_per_game"]
        lines.append(f"| {name} | {r['mean_score']:,.0f} | {r['median_score']:,.0f} | {r['mean_lines']:.1f} | "
                     f"{100 * r['top_out_rate']:.0f}% | {c[0]:.1f} / {c[1]:.1f} / {c[2]:.2f} / {c[3]:.2f} | {r['points_per_line']:.1f} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
