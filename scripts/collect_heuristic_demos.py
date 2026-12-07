#!/usr/bin/env python3
"""Collect heuristic demonstrations on seeds disjoint from train/val/diag/test.

Defaults reproduce the original demo set (default heuristic, delta reward, v1
features -> results/exp_demos). Score-optimization options:

    --feature-set v2         store v2 (score) features
    --reward-mode score      store score-aligned rewards (used for demo prefill / BC TD loss)
    --teacher-weights W.json use a tuned linear heuristic (scripts/tune_heuristic_cem.py) instead of the default
    --out-dir DIR
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tetris_rl.rewards import reward_config_from_name  # noqa: E402
from tetris_rl.training.demos import (  # noqa: E402
    DEMO_TRAIN_SEEDS, DEMO_VAL_SEEDS, DemoSet, collect_demonstrations, save_demos,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "exp_demos"))
    ap.add_argument("--feature-set", default="v1", choices=["v1", "v2"])
    ap.add_argument("--reward-mode", default="delta")
    ap.add_argument("--teacher-weights", default=None, help="JSON weights for a tuned linear heuristic (TunedHeuristic)")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chooser = None
    if args.teacher_weights:
        from tetris_rl.agents.tuned_heuristic import TunedHeuristic

        teacher = TunedHeuristic.from_json(args.teacher_weights)
        chooser = teacher.choose_from_env
    info = {"feature_set": args.feature_set, "reward_mode": args.reward_mode,
            "teacher_weights": args.teacher_weights}
    for name, seeds, tie in (("train", DEMO_TRAIN_SEEDS, 1), ("val", DEMO_VAL_SEEDS, 2)):
        path = out / f"heuristic_demos_{name}.npz"
        if path.exists():
            raise SystemExit(f"{path} exists; refusing to overwrite")
        t0 = time.time()
        d = collect_demonstrations(seeds, reward_config_from_name(args.reward_mode), max_pieces=500,
                                   tie_seed=tie, feature_set=args.feature_set, chooser=chooser)
        save_demos(path, d)
        stats = DemoSet(d).mean_return_stats()
        stats.update(seeds=[min(seeds), max(seeds)], seconds=time.time() - t0, path=str(path))
        info[name] = stats
        print(name, stats, flush=True)
    (out / "demo_stats.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
