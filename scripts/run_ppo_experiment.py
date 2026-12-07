#!/usr/bin/env python3
"""
Masked PPO, two variants x training seeds, run in parallel.

  scratch : random init, actor lr 3e-4, entropy 0.01
  bc      : actor initialised from the behaviour clone of the same seed
            (models/exp_guided/B_bc/seed<S>/dqn_best.pt), last layer x4 (softmax
            temperature 1/4, so sampled play ~= greedy play), 8192-step critic
            warm-up with the policy frozen, entropy 0.001, actor lr from the
            seed-42 validation pilot (--bc-actor-lr)
  bc_imit : as bc + CE toward the heuristic on demo states (weight --imit-weight),
            mirroring lambda in the DQN (optional)

Same shaped reward (delta) as the DQN runs; validation protocol identical to
train_dqn (50 VALIDATION_SEEDS games, 500-piece cap). Matched-budget points
for the DQN comparison (10k / 20k env steps) are always in the eval schedule.

    python scripts/run_ppo_experiment.py --variants scratch,bc --seeds 42,43,44,45 --parallel 8
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO_TRAIN = ROOT / "results" / "exp_demos" / "heuristic_demos_train.npz"


def build_cmd(variant: str, seed: int, args) -> list[str]:
    ck = ROOT / "models" / args.tag / variant / f"seed{seed}"
    lg = ROOT / "results" / args.tag / variant / f"seed{seed}"
    steps = args.scratch_steps if variant == "scratch" else args.bc_steps
    sched = sorted({10_000, 20_000, *range(args.eval_every, steps + 1, args.eval_every), steps})
    cmd = [sys.executable, "-u", "-m", "tetris_rl.training.train_ppo", "--seed", str(seed),
           "--max-steps", str(steps), "--eval-at-steps", ",".join(map(str, sched)), "--eval-at-start",
           "--eval-games", "50", "--max-pieces", "500", "--max-wall-minutes", str(args.max_wall_minutes),
           "--checkpoint-dir", str(ck), "--log-dir", str(lg)]
    if variant == "scratch":
        cmd += ["--actor-lr", "3e-4", "--entropy-coef", "0.01"]
    else:
        bc = ROOT / "models" / "exp_guided" / "B_bc" / f"seed{seed}" / "dqn_best.pt"
        if not bc.is_file():
            raise SystemExit(f"missing clone {bc}")
        cmd += ["--init-actor", str(bc), "--init-logit-scale", "4", "--critic-warmup-steps", "8192",
                "--entropy-coef", "0.001", "--actor-lr", str(args.bc_actor_lr)]
        if variant == "bc_imit":
            cmd += ["--imitation-weight", str(args.imit_weight), "--demo-path", str(DEMO_TRAIN)]
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="exp_ppo")
    ap.add_argument("--variants", default="scratch,bc")
    ap.add_argument("--seeds", default="42,43,44,45")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--scratch-steps", type=int, default=500_000)
    ap.add_argument("--bc-steps", type=int, default=200_000)
    ap.add_argument("--eval-every", type=int, default=25_000)
    ap.add_argument("--bc-actor-lr", type=float, default=3e-5)
    ap.add_argument("--imit-weight", type=float, default=0.1)
    ap.add_argument("--max-wall-minutes", type=float, default=85.0)
    args = ap.parse_args()
    variants = [v for v in args.variants.split(",") if v]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    plan = []
    for seed in seeds:
        for v in variants:
            for d in (ROOT / "models" / args.tag / v / f"seed{seed}", ROOT / "results" / args.tag / v / f"seed{seed}"):
                if d.exists() and any(d.iterdir()):
                    raise SystemExit(f"non-empty output dir {d}")
            plan.append((v, seed, build_cmd(v, seed, args)))
    res_root = ROOT / "results" / args.tag
    res_root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    summary = {"tag": args.tag, "args": vars(args), "runs": []}
    t_all = time.time()
    pending, running = list(plan), []
    while pending or running:
        while pending and len(running) < args.parallel:
            v, seed, cmd = pending.pop(0)
            lg = Path(cmd[cmd.index("--log-dir") + 1])
            lg.mkdir(parents=True, exist_ok=True)
            (lg / "command.txt").write_text(" ".join(cmd) + "\n")
            f = (lg / "stdout.log").open("w")
            running.append((v, seed, subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env), f, time.time()))
            print(f"launched {v} seed{seed}", flush=True)
        time.sleep(5)
        for item in list(running):
            v, seed, proc, f, t0 = item
            rc = proc.poll()
            if rc is None:
                continue
            f.close()
            running.remove(item)
            summary["runs"].append({"variant": v, "seed": seed, "returncode": rc, "wall_s": time.time() - t0})
            (res_root / "run_summary.json").write_text(json.dumps(summary, indent=2))
            print(f"  done {v} seed{seed} rc={rc} ({time.time() - t0:.0f}s)", flush=True)
    summary["total_wall_s"] = time.time() - t_all
    (res_root / "run_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
