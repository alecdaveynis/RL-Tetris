#!/usr/bin/env python3
"""
Masked PPO vs DQN at matched environment-step budgets (VALIDATION seeds).

Reads results/exp_ppo/<variant>/seed<S>/eval_metrics.csv (PPO) and
results/exp_imitreg/<arm>/seed<S>/eval_metrics.csv (imitation-regularised DQN;
step 0 = behaviour clone). Writes:
  docs/images/ppo_val_curves.png
  docs/results/ppo_experiment.md
The from-scratch DQN has no training curve in the repo (its logs are not
versioned); its reference is the README budget (~19k env steps) and its
held-out test score from docs/results/test_evaluation_summary.json.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44, 45)
HEURISTIC_VAL = 21_422.0  # default heuristic, same 50 validation games (docs/results/clear_breakdown_validation.md)
DQN_ARMS = {"B_lam0": ("DQN λ=0 (from clone)", "tab:red"), "C_lam0.1": ("DQN λ=0.1 (from clone)", "tab:blue"),
            "D_lam1": ("DQN λ=1 (from clone)", "tab:green")}
PPO_VARIANTS = {"bc": ("PPO, actor from clone", "tab:purple"),
                "scratch_1m": ("PPO from scratch, 1M steps", "tab:orange"),
                "scratch": ("PPO from scratch, wall-capped (~480k)", "tab:olive"),
                "bc_imit": ("PPO from clone + imitation", "tab:brown")}
# run directory per (variant, seed): seed 45 of the first scratch batch already ran the full 1M
# steps; seeds 42-44 of that batch were cut at ~480k by the 85-min wall cap and re-run in scratch_full.
PPO_DIRS = {"scratch_1m": {42: "scratch_full", 43: "scratch_full", 44: "scratch_full", 45: "scratch"},
            "scratch": {42: "scratch", 43: "scratch", 44: "scratch"}}
MATCHED = (10_000, 20_000, 50_000, 100_000, 200_000, 300_000, 500_000, 1_000_000)


def read_curve(path: Path) -> dict[int, dict]:
    if not path.is_file():
        return {}
    out = {}
    for r in csv.DictReader(path.open()):
        out[int(float(r["env_steps"]))] = {k: (float(v) if v not in ("", "nan") else np.nan) for k, v in r.items()
                                           if k not in ("env_steps",) and _isnum(v)}
    return out


def _isnum(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def load(kind: str, name: str) -> dict[int, dict[int, dict]]:
    root = ROOT / "results" / ("exp_ppo" if kind == "ppo" else "exp_imitreg")
    dirs = PPO_DIRS.get(name, {s: name for s in SEEDS}) if kind == "ppo" else {s: name for s in SEEDS}
    out = {}
    for s, d in dirs.items():  # finished runs only (run_summary.json is written at the end of training)
        base = root / d / f"seed{s}"
        if (base / "run_summary.json").is_file() and (c := read_curve(base / "eval_metrics.csv")):
            out[s] = c
    return out


def stats_at(curves: dict[int, dict[int, dict]], step: int, key: str = "mean_score"):
    vals = [c[step][key] for c in curves.values() if step in c]
    if not vals:
        return None
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, len(vals)


def best_of(curves, key="mean_score"):
    vals = [max(c[s][key] for s in c) for c in curves.values() if c]
    return (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, len(vals)) if vals else None


def plot_family(ax, curves, label, color, xmax=None):
    if not curves:
        return
    steps = sorted(set.intersection(*[set(c) for c in curves.values()]))
    if xmax:
        steps = [s for s in steps if s <= xmax]
    if not steps:
        return
    m = np.array([[curves[s_][st]["mean_score"] for st in steps] for s_ in curves])
    ax.plot(steps, m.mean(axis=0), "o-", color=color, ms=3.5, lw=1.8, label=f"{label} (n={len(curves)})")
    ax.fill_between(steps, m.min(axis=0), m.max(axis=0), color=color, alpha=0.15, lw=0)


def main() -> None:
    dqn = {a: load("dqn", a) for a in DQN_ARMS}
    ppo = {v: load("ppo", v) for v in PPO_VARIANTS}
    test_js = ROOT / "docs" / "results" / "test_evaluation_summary.json"
    dqn_scratch_test = None
    if test_js.is_file():
        js = json.loads(test_js.read_text())
        dqn_scratch_test = js.get("500", {}).get("dqn_improved", {}).get("mean_score")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
    for a, (lab, colr) in DQN_ARMS.items():
        plot_family(a1, dqn[a], lab, colr)
    for v in ("bc", "bc_imit"):
        plot_family(a1, ppo[v], *PPO_VARIANTS[v])
    a1.axhline(HEURISTIC_VAL, color="k", ls="-.", lw=1, label="heuristic")
    a1.set_xscale("symlog", linthresh=10_000)
    a1.set_xlim(left=0)
    a1.set_xlabel("RL environment steps (symlog; linear below 10k)")
    a1.set_ylabel("validation mean score (50 games)")
    a1.set_title("Starting from the behaviour clone (step 0 = clone)", fontsize=10)
    a1.grid(alpha=0.3)
    a1.legend(fontsize=7, loc="lower left")
    # (the wall-capped runs are bit-identical prefixes of the 1M runs, so only the 1M family is drawn)
    plot_family(a2, ppo["scratch_1m"], *PPO_VARIANTS["scratch_1m"])
    a2.axvline(19_000, color="tab:gray", ls=":", lw=1)
    if dqn_scratch_test is not None:
        a2.plot([19_000], [dqn_scratch_test], "s", color="tab:gray", ms=7,
                label=f"DQN from scratch, ~19k steps (test {dqn_scratch_test:,.0f})")
    a2.axhline(HEURISTIC_VAL, color="k", ls="-.", lw=1, label="heuristic")
    a2.set_xlabel("RL environment steps")
    a2.set_ylabel("validation mean score (50 games)")
    a2.set_title("From scratch", fontsize=10)
    a2.grid(alpha=0.3)
    a2.legend(fontsize=7, loc="upper left")
    fig.suptitle("Greedy validation score vs environment steps: mean over training seeds, band = min–max", fontsize=11)
    fig.tight_layout()
    out_img = ROOT / "docs" / "images" / "ppo_val_curves.png"
    out_img.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_img, dpi=150)
    plt.close(fig)

    L = ["# Masked PPO vs DQN at matched environment-step budgets (validation seeds)\n",
         "Greedy validation mean score over the 50 VALIDATION_SEEDS games (500-piece cap), mean ± sd over "
         "training seeds (n = number of seeds). DQN arms start from the behaviour clone (step 0) and were "
         "trained for 10k steps; PPO budgets are longer because PPO steps are much cheaper (no replay, "
         "no target network). `best` = best validation evaluation of each run (what `*_best.pt` holds), "
         "averaged over seeds; it is optimistically biased (max over evaluations), the held-out test "
         "numbers in `test_evaluation.md` are not.\n",
         "| Agent | " + " | ".join(f"{s // 1000}k" for s in MATCHED) + " | best |",
         "|---|" + "---:|" * (len(MATCHED) + 1)]

    def row(label, curves):
        cells = []
        for st in MATCHED:
            r = stats_at(curves, st)
            cells.append(f"{r[0]:,.0f} ± {r[1]:,.0f} (n={r[2]})" if r else "")
        b = best_of(curves)
        cells.append(f"{b[0]:,.0f} ± {b[1]:,.0f}" if b else "")
        return f"| {label} | " + " | ".join(cells) + " |"

    for a, (lab, _) in DQN_ARMS.items():
        if dqn[a]:
            r0 = stats_at(dqn[a], 0)
            L.append(row(lab, dqn[a]))
    if dqn["C_lam0.1"]:
        r0 = stats_at(dqn["C_lam0.1"], 0)
        L.append(f"| Behaviour clone (step 0) | {r0[0]:,.0f} ± {r0[1]:,.0f} (n={r0[2]}) |" + " |" * len(MATCHED))
    for v, (lab, _) in PPO_VARIANTS.items():
        if ppo[v]:
            L.append(row(lab, ppo[v]))
    L.append(f"\nHeuristic on the same validation games: {HEURISTIC_VAL:,.0f}.")
    if dqn_scratch_test is not None:
        L.append(f"From-scratch DQN (improved preset, ~19k env steps, no curve available): test mean {dqn_scratch_test:,.0f}.")
    # PPO extra diagnostics at the end of training
    L.append("\n## PPO run details (last evaluation)\n")
    L.append("| Variant | Seed | Env steps | Val mean | Val top-out | Pts/line | Train (sampled) score | Entropy | Explained var | Wall (s) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for v in PPO_VARIANTS:
        for s, c in ppo[v].items():
            last = c[max(c)]
            summ = ROOT / "results" / "exp_ppo" / PPO_DIRS.get(v, {}).get(s, v) / f"seed{s}" / "run_summary.json"
            wall = json.loads(summ.read_text())["elapsed_s"] if summ.is_file() else float("nan")
            L.append(f"| {v} | {s} | {max(c):,} | {last['mean_score']:,.0f} | {last['top_out_rate']:.2f} | "
                     f"{last.get('points_per_line', float('nan')):.1f} | {last.get('train_ep_score', float('nan')):,.0f} | "
                     f"{last.get('last_entropy', float('nan')):.3f} | {last.get('last_explained_var', float('nan')):.2f} | {wall:,.0f} |")
    out_md = ROOT / "docs" / "results" / "ppo_experiment.md"
    out_md.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
