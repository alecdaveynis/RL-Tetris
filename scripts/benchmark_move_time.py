#!/usr/bin/env python3
"""
Per-move decision time of base agents vs their two-move-lookahead wrappers,
measured single-process on the validation seeds (run on an otherwise idle machine).

    python scripts/benchmark_move_time.py --games 3 --pieces 150 \
        --agent heuristic=heuristic: --agent la_heuristic=lookahead-heuristic: \
        --agent lam0.1=dqn:PATH --agent la_lam0.1=lookahead-dqn:PATH@delta

Writes docs/results/lookahead_move_time.md (and .json).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tetris_rl.agents.heuristic_agent import HeuristicAgent  # noqa: E402
from tetris_rl.agents.lookahead import make_agent  # noqa: E402
from tetris_rl.environment import TetrisEnv  # noqa: E402
from tetris_rl.training.train_dqn import VALIDATION_SEEDS  # noqa: E402


def build(kind: str, path: str):
    if kind == "heuristic":
        return HeuristicAgent(seed=0)
    if kind == "dqn":
        from tetris_rl.agents.dqn_agent import DQNAgent

        return DQNAgent.from_checkpoint(path, device="cpu", explore=False)
    ag = make_agent(kind, path or None)
    if ag is None:
        raise SystemExit(f"unknown kind {kind}")
    return ag


def time_agent(agent, seeds, pieces: int) -> dict:
    times, score = [], 0
    for s in seeds:
        env = TetrisEnv()
        env.reset(seed=int(s))
        if hasattr(agent, "rng"):
            agent.rng = np.random.default_rng(int(s))
        for _ in range(pieces):
            if env.engine.game_over:
                break
            t0 = time.perf_counter()
            a = agent.select_action(env, explore=False)
            times.append(time.perf_counter() - t0)
            _, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
        score += env.engine.score
    t = np.array(times) * 1000
    return {"moves": int(t.size), "ms_mean": float(t.mean()), "ms_median": float(np.median(t)),
            "ms_p95": float(np.quantile(t, 0.95)), "mean_score": score / len(seeds)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", action="append", required=True, help="name=kind:path")
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--pieces", type=int, default=150)
    ap.add_argument("--out", default="docs/results/lookahead_move_time.md")
    args = ap.parse_args()
    torch.set_num_threads(1)
    seeds = list(VALIDATION_SEEDS)[: args.games]
    rows = {}
    for spec in args.agent:
        name, _, kp = spec.partition("=")
        kind, _, path = kp.partition(":")
        rows[name] = time_agent(build(kind, path), seeds, args.pieces)
        print(name, rows[name], flush=True)
    L = ["# Per-move decision time: base agents vs two-move lookahead\n",
         f"Single process, 1 thread, {args.games} validation games × up to {args.pieces} pieces, "
         "time spent inside `select_action` only.\n",
         "| Agent | Moves | Mean ms/move | Median | p95 |", "|---|---:|---:|---:|---:|"]
    for n, r in rows.items():
        L.append(f"| {n} | {r['moves']} | {r['ms_mean']:.2f} | {r['ms_median']:.2f} | {r['ms_p95']:.2f} |")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    print("\n".join(L))


if __name__ == "__main__":
    main()
