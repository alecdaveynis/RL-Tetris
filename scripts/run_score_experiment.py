#!/usr/bin/env python3
"""
Score-aligned reward and/or score features, through the full pipeline
    demos (teacher) -> behaviour clone (3000 BC steps) -> imitation-regularised
    Double DQN (lambda = 0.1, 10k RL steps, eps = 0.05)
with exactly the recipe of scripts/run_guided_experiment.py --bc-only and
scripts/run_imitation_experiment.py (the v1/delta baseline = the lambda=0.1 runs of the imitation experiment).

Arms (ablation):
  reward   : features v1, --reward-mode score
  features : features v2, --reward-mode delta
  both     : features v2, --reward-mode score
Optional teacher override (CEM-tuned heuristic): --teacher-weights W.json --tag exp_score_tuned
(then also an arm "v1delta" = features v1, delta, i.e. only the teacher changes).

Training-episode seeds: 1,100,000 + 100,000 * (seed - 42) for seeds 42-45; see
tetris_rl/evaluation/seeds.py. Model selection: validation mean (dqn_best.pt).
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
ARMS = {"reward": ("v1", "score"), "features": ("v2", "delta"), "both": ("v2", "score"),
        "v1delta": ("v1", "delta")}
TRAIN_SEED_BASE = {42: 1_100_000, 43: 1_200_000, 44: 1_300_000, 45: 1_400_000}
EVAL_STEPS = "1000,2500,5000,7500,10000"


def run(cmd: list[str], log: Path, env: dict) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    (log.parent / "command.txt").write_text(" ".join(cmd) + "\n")
    with log.open("w") as f:
        return subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env).returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="exp_score")
    ap.add_argument("--arms", default="reward,features,both")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=10_000)
    ap.add_argument("--imitation-weight", type=float, default=0.1)
    ap.add_argument("--teacher-weights", default=None)
    ap.add_argument("--eval-at-steps", default=EVAL_STEPS)
    args = ap.parse_args()
    arms = [a for a in args.arms.split(",") if a]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    py = sys.executable
    demo_root = ROOT / "results" / f"{args.tag}_demos"
    res_root = ROOT / "results" / args.tag
    mod_root = ROOT / "models" / args.tag
    res_root.mkdir(parents=True, exist_ok=True)
    summ_path = res_root / f"run_summary_arms-{','.join(arms)}_seeds-{','.join(map(str, seeds))}.json"
    summary = {"tag": args.tag, "arms": {a: ARMS[a] for a in arms}, "seeds": seeds,
               "teacher_weights": args.teacher_weights, "imitation_weight": args.imitation_weight,
               "max_steps": args.max_steps, "runs": []}
    t_all = time.time()

    # 1) demos per (feature set, reward mode)
    needed = sorted({ARMS[a] for a in arms})
    procs = []
    for fs, rm in needed:
        d = demo_root / f"{fs}_{rm}"
        if (d / "heuristic_demos_val.npz").exists():
            continue
        cmd = [py, "-u", "scripts/collect_heuristic_demos.py", "--out-dir", str(d), "--feature-set", fs,
               "--reward-mode", rm]
        if args.teacher_weights:
            cmd += ["--teacher-weights", args.teacher_weights]
        d.mkdir(parents=True, exist_ok=True)
        procs.append((fs, rm, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=(d / "collect.log").open("w"),
                                               stderr=subprocess.STDOUT), time.time()))
    for fs, rm, p, t0 in procs:
        rc = p.wait()
        summary["runs"].append({"stage": "demos", "fs": fs, "reward": rm, "rc": rc, "wall_s": time.time() - t0})
        if rc != 0:
            raise SystemExit(f"demo collection failed for {fs}/{rm}")
    summ_path.write_text(json.dumps(summary, indent=2))

    # 2) per (arm, seed): BC clone then imitation fine-tuning
    def pipeline(arm: str, seed: int) -> list[list[str]]:
        fs, rm = ARMS[arm]
        d = demo_root / f"{fs}_{rm}"
        demo = ["--demo-path", str(d / "heuristic_demos_train.npz"),
                "--demo-val-path", str(d / "heuristic_demos_val.npz"), "--demo-prefill"]
        common = ["--preset", "improved", "--reward-mode", rm, "--feature-set", fs, "--seed", str(seed),
                  "--eval-games", "50", "--max-pieces", "500", "--device", "cpu", "--no-tb"]
        bc_ck, bc_lg = mod_root / arm / "bc" / f"seed{seed}", res_root / arm / "bc" / f"seed{seed}"
        ft_ck, ft_lg = mod_root / arm / "lam" / f"seed{seed}", res_root / arm / "lam" / f"seed{seed}"
        bc = [py, "-u", "-m", "tetris_rl.training.train_dqn", *common, *demo,
              "--bc-pretrain-steps", "3000", "--eval-at-start",
              "--max-steps", "1", "--eval-at-steps", str(10**9), "--save-every-steps", str(10**9),
              "--checkpoint-dir", str(bc_ck), "--log-dir", str(bc_lg)]
        ft = [py, "-u", "-m", "tetris_rl.training.train_dqn", *common, *demo,
              "--train-seed-base", str(TRAIN_SEED_BASE[seed]), "--init-from", str(bc_ck / "dqn_best.pt"),
              "--epsilon-start", "0.05", "--epsilon-end", "0.05", "--max-steps", str(args.max_steps),
              "--eval-at-steps", args.eval_at_steps, "--eval-at-start",
              "--imitation-weight", str(args.imitation_weight), "--imitation-batch-size", "64",
              "--grad-diag-every", "50", "--checkpoint-dir", str(ft_ck), "--log-dir", str(ft_lg)]
        for p in (bc_ck, ft_ck):
            if p.exists() and any(p.iterdir()):
                raise SystemExit(f"non-empty output dir {p}")
        return [bc, ft]

    jobs = [(a, s) for s in seeds for a in arms]
    plans = {j: pipeline(*j) for j in jobs}
    pending = list(jobs)
    running: dict = {}
    while pending or running:
        while pending and len(running) < args.parallel:
            j = pending.pop(0)
            running[j] = {"stage": 0, "proc": None}
        for j in list(running):
            st = running[j]
            arm, seed = j
            if st["proc"] is None:
                cmd = plans[j][st["stage"]]
                lg = Path(cmd[cmd.index("--log-dir") + 1])
                lg.mkdir(parents=True, exist_ok=True)
                (lg / "command.txt").write_text(" ".join(cmd) + "\n")
                st["f"] = (lg / "stdout.log").open("w")
                st["proc"] = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=st["f"], stderr=subprocess.STDOUT)
                st["t0"] = time.time()
                print(f"launched {arm} seed{seed} stage {st['stage']}", flush=True)
                continue
            rc = st["proc"].poll()
            if rc is None:
                continue
            st["f"].close()
            stage_name = ["bc", "finetune"][st["stage"]]
            summary["runs"].append({"stage": stage_name, "arm": arm, "seed": seed, "rc": rc,
                                    "wall_s": time.time() - st["t0"]})
            summ_path.write_text(json.dumps(summary, indent=2))
            print(f"  done {arm} seed{seed} {stage_name} rc={rc} ({time.time() - st['t0']:.0f}s)", flush=True)
            if stage_name == "bc" and rc == 0:
                final = Path(plans[j][0][plans[j][0].index("--checkpoint-dir") + 1]) / "dqn_final.pt"
                if final.exists():
                    final.unlink()
            if rc != 0 or st["stage"] == 1:
                del running[j]
            else:
                st["stage"] += 1
                st["proc"] = None
        time.sleep(2)
    summary["total_wall_s"] = time.time() - t_all
    summ_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
