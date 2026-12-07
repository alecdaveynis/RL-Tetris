#!/usr/bin/env python3
"""
Heuristic-guided DQN experiment (reward fixed = delta). Sequential runs:

  A_mix : heuristic mixed into action selection, p 0.5 -> 0 over 15k env steps
  B_bc  : heuristic demos pre-fill the replay buffer + 3000-step behaviour-cloning pretrain

Same preset / epsilon schedule / 20k-step budget / validation protocol as
exp_reward_extended (whose `delta` runs are the controls). Refuses protected paths
and non-empty output dirs; verifies protected hashes and a model-file manifest.

``--bc-only`` regenerates just the behaviour clones that the imitation experiment
starts from: the B_bc recipe (demo pre-fill + 3000 BC steps, same seed) with the
RL budget cut to a single step and no later validation, so ``dqn_best.pt`` is the
step-0 (post-BC) network and nothing else overwrites it. The 850 MB
``dqn_final.pt`` (replay buffer) is deleted in this mode.

Protected-checkpoint hashes are skipped (with a note) for files that do not exist
in this checkout (e.g. the gitignored ``models/frozen`` checkpoint).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "models" / "frozen" / "dqn_best_val1320.pt"
IMPROVED = ROOT / "models" / "improved" / "dqn_best.pt"
FORBIDDEN = (ROOT / "models" / "frozen", ROOT / "models" / "improved")
DEMO_TRAIN = ROOT / "results" / "exp_demos" / "heuristic_demos_train.npz"
DEMO_VAL = ROOT / "results" / "exp_demos" / "heuristic_demos_val.npz"

METHODS = {
    "A_mix": ["--heuristic-mix-start", "0.5", "--heuristic-mix-steps", "15000"],
    "B_bc": ["--demo-path", str(DEMO_TRAIN), "--demo-val-path", str(DEMO_VAL), "--demo-prefill",
             "--bc-pretrain-steps", "3000", "--eval-at-start"],
}
ORDER = [("B_bc", 42), ("A_mix", 42), ("B_bc", 43), ("A_mix", 43)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def protected_hashes() -> dict:
    """sha256 of protected checkpoints that exist (missing files are recorded as None)."""
    return {k: (sha256(p) if p.is_file() else None)
            for k, p in (("frozen", FROZEN), ("improved_best", IMPROVED))}


def manifest(exclude: Path) -> dict:
    out = {}
    for p in (ROOT / "models").rglob("*.pt"):
        if exclude in p.parents:
            continue
        st = p.stat()
        out[str(p.relative_to(ROOT))] = (st.st_size, st.st_mtime_ns)
    return out


def assert_safe(path: Path) -> None:
    r = path.resolve()
    for b in FORBIDDEN:
        if r == b.resolve() or b.resolve() in r.parents:
            raise SystemExit(f"Refusing protected path: {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="exp_guided")
    ap.add_argument("--max-steps", type=int, default=20_000)
    ap.add_argument("--eval-every-steps", type=int, default=2_500)
    ap.add_argument("--methods", default="B_bc,A_mix", help="Comma-separated subset of METHODS")
    ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--bc-only", action="store_true",
                    help="B_bc only, 1 RL step, no later eval: dqn_best.pt = the behaviour clone")
    args = ap.parse_args()
    methods = [m for m in args.methods.split(",") if m]
    seeds = [int(x) for x in args.seeds.split(",") if x]
    if args.bc_only:
        methods = ["B_bc"]
    order = [(m, s) for s in seeds for m in methods]

    for p in (DEMO_TRAIN, DEMO_VAL):
        if not p.is_file():
            raise SystemExit(f"Missing demos: {p} (run scripts/collect_heuristic_demos.py)")
    models_root, results_root = ROOT / "models" / args.tag, ROOT / "results" / args.tag
    assert_safe(models_root)
    assert_safe(results_root)
    plan = []
    for name, seed in order:
        ck, lg = models_root / name / f"seed{seed}", results_root / name / f"seed{seed}"
        for d in (ck, lg):
            assert_safe(d)
            if d.exists() and any(d.iterdir()):
                raise SystemExit(f"Output dir exists and is non-empty: {d}")
        plan.append((name, seed, ck, lg))

    before = protected_hashes()
    missing = [k for k, v in before.items() if v is None]
    if missing:
        print(f"note: protected checkpoints not present, hash check skipped for: {missing}", flush=True)
    before_manifest = manifest(models_root)
    results_root.mkdir(parents=True, exist_ok=True)
    summary = {"tag": args.tag, "max_steps": args.max_steps, "order": order, "bc_only": args.bc_only,
               "protected_before": before, "n_preexisting_model_files": len(before_manifest), "runs": []}
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    t_all = time.time()

    def build_cmd(name: str, seed: int, ck: Path, lg: Path) -> list[str]:
        if args.bc_only:
            # 1 RL step; the only validation is the step-0 one (right after BC),
            # which writes dqn_best.pt. 10**9 = an eval step that is never reached.
            budget = ["--max-steps", "1", "--eval-at-steps", str(10**9),
                      "--save-every-steps", str(10**9)]
        else:
            budget = ["--max-steps", str(args.max_steps), "--eval-every-steps", str(args.eval_every_steps),
                      "--save-every-steps", str(args.eval_every_steps)]
        return [sys.executable, "-u", "-m", "tetris_rl.training.train_dqn",
                "--preset", "improved", "--reward-mode", "delta", "--seed", str(seed),
                *budget, "--eval-games", "50",
                "--max-pieces", "500", "--device", "cpu", "--no-tb",
                "--checkpoint-dir", str(ck), "--log-dir", str(lg), *METHODS[name]]

    pending, running, failed = list(plan), [], []
    while pending or running:
        while pending and len(running) < max(1, args.parallel) and not failed:
            name, seed, ck, lg = pending.pop(0)
            lg.mkdir(parents=True, exist_ok=True)
            cmd = build_cmd(name, seed, ck, lg)
            print("+", " ".join(cmd), flush=True)
            (lg / "command.txt").write_text(" ".join(cmd) + "\n")
            f = (lg / "stdout.log").open("w")
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
            running.append((name, seed, ck, lg, proc, f, time.time()))
        time.sleep(2)
        for item in list(running):
            name, seed, ck, lg, proc, f, t0 = item
            rc = proc.poll()
            if rc is None:
                continue
            f.close()
            running.remove(item)
            if args.bc_only and rc == 0:
                final = ck / "dqn_final.pt"
                if final.exists():
                    final.unlink()
            summary["runs"].append({"method": name, "seed": seed, "returncode": rc, "wall_s": time.time() - t0})
            (results_root / "run_summary.json").write_text(json.dumps(summary, indent=2))
            print(f"  done {name} seed{seed} rc={rc} in {time.time() - t0:.0f}s", flush=True)
            if rc != 0:
                failed.append((name, seed, lg))
    if failed:
        raise SystemExit(f"Run(s) failed: {failed}; see stdout.log")

    summary["total_wall_s"] = time.time() - t_all
    summary["protected_after"] = protected_hashes()
    summary["protected_unchanged"] = before == summary["protected_after"]
    summary["preexisting_model_files_unchanged"] = before_manifest == manifest(models_root)
    (results_root / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=2))
    if not (summary["protected_unchanged"] and summary["preexisting_model_files_unchanged"]):
        raise SystemExit("A pre-existing model file changed!")


if __name__ == "__main__":
    main()
