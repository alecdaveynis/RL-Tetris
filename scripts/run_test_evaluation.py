#!/usr/bin/env python3
"""
Final held-out TEST evaluation of every agent on the same TEST_SEEDS.

    python scripts/run_test_evaluation.py --workers 8
    python scripts/run_test_evaluation.py --workers 8 \
        --agents-json scripts/test_eval_agents_score.json --best-new b_score_both

* Every agent plays the same test seeds greedily (eps = 0); random / heuristic
  agents are re-seeded per game, so results do not depend on scheduling.
* Two settings: the standard 500-piece cap and a longer cap (default 2000).
* Per-(agent, training seed, cap) results are cached under
  results/test_eval/cache/ keyed by the checkpoint's sha256 and the seed list,
  so re-running after more runs finish only plays the new agents.
* Missing checkpoints are skipped and listed in the report (partial runs OK).
* ``--extra-games-csv`` merges per-game rows produced elsewhere with
  tetris_rl/evaluation/test_eval.py (e.g. agents evaluated on another machine).

TEST SEEDS ARE FOR FINAL REPORTING ONLY. Nothing here selects a model: every
checkpoint path below is fixed in advance (validation-selected ``*_best.pt``).
The "best new agent" for the headline comparison is passed explicitly with
``--best-new`` and must have been chosen on validation seeds.

Outputs: docs/results/test_evaluation.md, docs/results/test_evaluation_games.csv,
docs/results/test_evaluation_summary.json, docs/images/test_score_distributions.png
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tetris_rl.evaluation.seeds import TEST_SEEDS, assert_test_seeds_disjoint  # noqa: E402
from tetris_rl.evaluation.test_eval import (  # noqa: E402
    TestGame,
    paired_comparison,
    play_test_games,
    read_games_csv,
    score_matrix,
    summarize_games,
    two_level_bootstrap_ci,
    write_games_csv,
)

TRAIN_SEEDS = (42, 43, 44, 45)
CACHE = ROOT / "results" / "test_eval" / "cache"


@dataclass(frozen=True)
class Spec:
    name: str              # agent group name (rows with the same name are pooled over seeds)
    kind: str              # random | heuristic | dqn | ppo | tuned-heuristic | lookahead-*
    path: Optional[str]    # checkpoint (relative to ROOT or absolute)
    train_seed: int = -1
    done: Optional[str] = None  # file that must exist for the run to count as finished
    n_games: Optional[int] = None       # play only the first N test seeds at the first cap (slow agents)
    n_games_long: Optional[int] = None  # ... and at the longer caps


LABELS = {
    "random": "Random",
    "heuristic": "Heuristic (default weights)",
    "dqn_original": "DQN from scratch (original)",
    "dqn_improved": "DQN from scratch (improved)",
    "clone": "Behaviour clone (no RL)",
    "lam0": "Clone + Double DQN, λ=0",
    "lam0.1": "Clone + imitation-reg. DQN, λ=0.1",
    "lam1": "Clone + imitation-reg. DQN, λ=1.0",
    "ppo_scratch": "Masked PPO from scratch, ~480k steps (wall-capped)",
    "ppo_scratch_1m": "Masked PPO from scratch, 1M steps",
    "ppo_bc": "Masked PPO, actor init from clone",
    # score-optimization agents (specs: scripts/test_eval_agents_score.json)
    "b_la_heuristic": "2-move lookahead + heuristic",
    "b_la_lam0.1": "2-move lookahead + λ=0.1 DQN",
    "b_tuned_heuristic": "CEM-tuned heuristic (score)",
    "b_la_tuned_heuristic": "2-move lookahead + CEM-tuned heuristic",
    "b_score_reward": "Score reward (v1 feats) clone + λ=0.1",
    "b_score_features": "Score features (v2) clone + λ=0.1",
    "b_score_both": "Score reward + features clone + λ=0.1",
    "b_tuned_clone": "Tuned-teacher clone (v2 + score reward, no RL)",
    "b_tuned_pipeline": "Tuned-teacher clone + λ=0.1",
    "b_tuned_pipeline_lam1": "Tuned-teacher clone + λ=1",
    "b_best_la": "2-move lookahead + score reward/features DQN",
}


def default_specs() -> list[Spec]:
    specs = [
        Spec("random", "random", None),
        Spec("heuristic", "heuristic", None),
        Spec("dqn_original", "dqn", "models/original/dqn_best.pt", 42),
        Spec("dqn_improved", "dqn", "models/improved/dqn_best.pt", 42),
    ]
    for s in TRAIN_SEEDS:
        specs.append(Spec("clone", "dqn", f"models/exp_guided/B_bc/seed{s}/dqn_best.pt", s))
    for arm, name in (("B_lam0", "lam0"), ("C_lam0.1", "lam0.1"), ("D_lam1", "lam1")):
        for s in TRAIN_SEEDS:
            specs.append(Spec(name, "dqn", f"models/exp_imitreg/{arm}/seed{s}/dqn_best.pt", s,
                              done=f"results/exp_imitreg/{arm}/seed{s}/run_summary.json"))
    for s in TRAIN_SEEDS:
        specs.append(Spec("ppo_bc", "ppo", f"models/exp_ppo/bc/seed{s}/ppo_best.pt", s,
                          done=f"results/exp_ppo/bc/seed{s}/run_summary.json"))
    # From-scratch PPO, planned 1M env steps. Seeds 42-44 of the first batch hit the 85-min
    # wall cap at ~480k steps under CPU contention ("ppo_scratch", reported as a truncated
    # budget); seed 45 of that batch finished the full 1M and is reused, with the re-runs of
    # 42-44 at the full budget (models/exp_ppo/scratch_full), as "ppo_scratch_1m".
    for s in (42, 43, 44):
        specs.append(Spec("ppo_scratch", "ppo", f"models/exp_ppo/scratch/seed{s}/ppo_best.pt", s,
                          done=f"results/exp_ppo/scratch/seed{s}/run_summary.json"))
    for s in TRAIN_SEEDS:
        d = "scratch" if s == 45 else "scratch_full"
        specs.append(Spec("ppo_scratch_1m", "ppo", f"models/exp_ppo/{d}/seed{s}/ppo_best.pt", s,
                          done=f"results/exp_ppo/{d}/seed{s}/run_summary.json"))
    return specs


def _abspath(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- workers

_AGENTS: dict = {}


def _make_factory(kind: str, path: Optional[str]):
    import torch

    torch.set_num_threads(1)
    if kind == "random":
        from tetris_rl.agents.random_agent import RandomAgent

        return lambda s: RandomAgent(seed=s)
    if kind == "heuristic":
        from tetris_rl.agents.heuristic_agent import HeuristicAgent

        return lambda s: HeuristicAgent(seed=s)
    key = (kind, path)
    if key not in _AGENTS:
        if kind == "dqn":
            from tetris_rl.agents.dqn_agent import DQNAgent

            _AGENTS[key] = DQNAgent.from_checkpoint(_abspath(path), device="cpu", explore=False)
        elif kind == "ppo":
            from tetris_rl.agents.ppo_agent import PPOAgent

            _AGENTS[key] = PPOAgent.from_checkpoint(_abspath(path), device="cpu")
        else:
            from tetris_rl.agents.lookahead import make_agent  # tuned-heuristic / lookahead-*

            ag = make_agent(kind, path)
            if ag is None:
                raise ValueError(f"unknown agent kind {kind}")
            _AGENTS[key] = ag
    agent = _AGENTS[key]
    if hasattr(agent, "rng") and kind not in ("dqn", "ppo"):
        # heuristic-based agents break ties with an RNG: re-seed per game
        def fac(s, agent=agent):
            agent.rng = np.random.default_rng(s)
            return agent
        return fac
    return lambda s: agent  # greedy argmax: deterministic, no per-game state


def _run_chunk(spec: Spec, seeds: list[int], cap: int) -> list[TestGame]:
    fac = _make_factory(spec.kind, spec.path)
    return play_test_games(fac, seeds, cap, agent_name=spec.name, train_seed=spec.train_seed)


def _cache_key(spec: Spec, seeds: list[int], cap: int, sha: str) -> tuple[Path, dict]:
    seeds_hash = hashlib.sha256(",".join(map(str, seeds)).encode()).hexdigest()[:12]
    stem = f"{spec.name}__ts{spec.train_seed}__cap{cap}"
    meta = {"name": spec.name, "kind": spec.kind, "path": spec.path, "train_seed": spec.train_seed,
            "cap": cap, "n_seeds": len(seeds), "seeds_hash": seeds_hash, "sha": sha}
    return CACHE / f"{stem}.csv", meta


def run_all(specs: list[Spec], caps: dict[int, list[int]], workers: int, chunk: int,
            log=print, play: bool = True) -> tuple[list[TestGame], list[str], dict]:
    """Play every (spec, cap) not already cached (``play=False``: cache only).
    Returns (games, skipped, timing)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    games: list[TestGame] = []
    skipped: list[str] = []
    todo = []  # (spec, cap, seeds, csv_path, meta)
    for spec in specs:
        sha = "na"
        if spec.path is not None:
            p = _abspath(spec.path.partition("@")[0])
            if not p.is_file():
                skipped.append(f"{spec.name} seed{spec.train_seed}: missing {spec.path}")
                continue
            if spec.done is not None and not _abspath(spec.done).is_file():
                skipped.append(f"{spec.name} seed{spec.train_seed}: run not finished ({spec.done} missing)")
                continue
            sha = file_sha(p)
        first_cap = next(iter(caps))
        for cap, seeds in caps.items():
            lim = spec.n_games if cap == first_cap else spec.n_games_long
            if lim is not None:
                seeds = seeds[:lim]
            csv_path, meta = _cache_key(spec, seeds, cap, sha)
            meta_path = csv_path.with_suffix(".json")
            if csv_path.exists() and meta_path.exists() and json.loads(meta_path.read_text()) == meta:
                games.extend(read_games_csv(csv_path))
                continue
            if play:
                todo.append((spec, cap, seeds, csv_path, meta))
            else:
                skipped.append(f"{spec.name} seed{spec.train_seed} cap{cap}: not in cache")
    timing: dict = {}
    if not todo:
        return games, skipped, timing
    log(f"playing {len(todo)} (agent, cap) sets with {workers} workers")
    t_all = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for i, (spec, cap, seeds, csv_path, meta) in enumerate(todo):
            for j in range(0, len(seeds), chunk):
                f = ex.submit(_run_chunk, spec, seeds[j:j + chunk], cap)
                futs[f] = i
        partial: dict[int, list[TestGame]] = {i: [] for i in range(len(todo))}
        remaining = {i: (len(todo[i][2]) + chunk - 1) // chunk for i in range(len(todo))}
        for f in as_completed(futs):
            i = futs[f]
            partial[i].extend(f.result())
            remaining[i] -= 1
            if remaining[i] == 0:
                spec, cap, seeds, csv_path, meta = todo[i]
                order = {s: k for k, s in enumerate(seeds)}
                res = sorted(partial[i], key=lambda g: order[g.seed])
                write_games_csv(csv_path, res)
                csv_path.with_suffix(".json").write_text(json.dumps(meta))
                games.extend(res)
                cpu_s = sum(g.seconds for g in res)
                timing[f"{spec.name}/seed{spec.train_seed}/cap{cap}"] = cpu_s
                log(f"  done {spec.name} seed{spec.train_seed} cap{cap}: "
                    f"mean={np.mean([g.score for g in res]):.0f} ({cpu_s:.0f} cpu-s) "
                    f"[{time.time() - t_all:.0f}s elapsed]")
    timing["_wall_s"] = time.time() - t_all
    return games, skipped, timing


# --------------------------------------------------------------------------- report


def _fmt_ci(ci) -> str:
    return f"[{ci[0]:,.0f}, {ci[1]:,.0f}]"


def group_games(games: list[TestGame]) -> dict:
    out: dict = {}
    for g in games:
        out.setdefault((g.agent, g.max_pieces), []).append(g)
    return out


def build_summary(games: list[TestGame], caps: dict[int, list[int]], n_boot: int) -> dict:
    """Per cap: per agent pooled stats + per-training-seed stats."""
    grouped = group_games(games)
    summary: dict = {}
    for cap, seeds in caps.items():
        summary[cap] = {}
        for (agent, c), gs in grouped.items():
            if c != cap:
                continue
            gs = [g for g in gs if g.seed in set(seeds)]
            by_seed: dict[int, list[TestGame]] = {}
            for g in gs:
                by_seed.setdefault(g.train_seed, []).append(g)
            # Slow agents may have played only a prefix of the test seeds: use the
            # longest prefix that every training seed of this agent completed.
            n_have = min(len({g.seed for g in v}) for v in by_seed.values())
            agent_seeds = [sd for sd in seeds[:n_have]]
            if not agent_seeds or any(set(agent_seeds) - {g.seed for g in v} for v in by_seed.values()):
                continue
            complete = {t: [g for g in v if g.seed in set(agent_seeds)] for t, v in by_seed.items()}
            pooled = summarize_games([g for v in complete.values() for g in v], n_boot=n_boot)
            tss, mat = score_matrix([g for v in complete.values() for g in v], agent_seeds)
            per_game_avg = mat.mean(axis=0)
            pooled["mean_score"] = float(per_game_avg.mean())
            pooled["median_score"] = float(np.median(per_game_avg))
            if len(tss) > 1:
                pooled["mean_ci"] = two_level_bootstrap_ci(mat, "mean", n_boot=n_boot)
                pooled["median_ci"] = two_level_bootstrap_ci(mat, "median", n_boot=n_boot)
                seed_means = mat.mean(axis=1)
                pooled["seed_mean_sd"] = float(seed_means.std(ddof=1))
                pooled["ci_method"] = "two-level bootstrap (training seeds × test games)"
            else:
                pooled["ci_method"] = "bootstrap over test games"
            pooled["train_seeds"] = tss
            per_seed = {t: summarize_games(complete[t], n_boot=n_boot) for t in tss} if len(tss) > 1 else {}
            pooled["n_test_games"] = len(agent_seeds)
            summary[cap][agent] = {"pooled": pooled, "per_seed": per_seed, "matrix": mat, "seeds": tss,
                                   "n_games": len(agent_seeds)}
    return summary


def make_comparisons(summary: dict, pairs: list[tuple[str, str]], n_boot: int) -> dict:
    out: dict = {}
    for cap, agents in summary.items():
        out[cap] = []
        for pair in pairs:
            a, b = pair[0], pair[1]
            derived = len(pair) > 2 and pair[2]  # explicit --compare: A is built on B (same training seeds)
            if a not in agents or b not in agents:
                continue
            ma, mb = agents[a]["matrix"], agents[b]["matrix"]
            n = min(ma.shape[1], mb.shape[1])  # common prefix of the (ordered) test seeds
            ma, mb = ma[:, :n], mb[:, :n]
            sa, sb = agents[a]["seeds"], agents[b]["seeds"]
            common = sorted(set(sa) & set(sb) - {-1})
            restrict = common and sa != sb and ((len(sa) > 1 and len(sb) > 1) or derived)
            if len(sa) > 1 and sa == sb:
                pass  # paired by training seed inside paired_comparison
            elif restrict:
                # restrict both sides to the training seeds they share: multi-seed vs multi-seed, or an
                # explicitly requested pair such as a 1-2 seed lookahead/ablation agent vs its 4-seed base
                ma = ma[[sa.index(t) for t in common]]
                mb = mb[[sb.index(t) for t in common]]
            res = paired_comparison(ma, mb, n_boot=n_boot)
            res.update(a=a, b=b, n_games=int(n),
                       train_seeds=(common if restrict else sorted((set(sa) | set(sb)) - {-1})))
            out[cap].append(res)
    return out


def ordered_agents(summary_cap: dict) -> list[str]:
    pref = list(LABELS)
    names = list(summary_cap)
    return sorted(names, key=lambda n: (pref.index(n) if n in pref else len(pref), n))


def render_markdown(summary: dict, comps: dict, caps: dict, skipped: list[str], meta: dict) -> str:
    L = []
    L.append("# Held-out test evaluation\n")
    L.append(f"Generated {meta['generated']} by `scripts/run_test_evaluation.py`. "
             f"Test seeds: {meta['test_seeds']} (disjoint from validation, training, demo and tuning "
             "seeds; asserted in `tetris_rl/evaluation/seeds.py`). Greedy play (ε = 0). "
             f"Bootstrap: {meta['n_boot']:,} resamples, 95% percentile intervals.\n")
    L.append("Multi-seed agents: the row `mean of k seeds` averages each test game over the k "
             "training-seed models and its CI is a two-level bootstrap (resample training seeds, then "
             "test games), so it includes training-seed variance. Individual seeds are listed below it.\n")
    L.append("Columns: *top-out* = game over before the piece cap; *clears/game* = number of "
             "1/2/3/4-line clears per game; *pts/line* = total score / total lines (100 = all singles, "
             "200 = all Tetrises).\n")
    for cap, seeds in caps.items():
        agents = summary.get(cap, {})
        L.append(f"\n## {cap}-piece cap ({len(seeds)} games)\n")
        L.append("| Agent | Mean score [95% CI] | Median [95% CI] | Mean lines | Top-out | Pieces | "
                 "Clears/game 1 / 2 / 3 / 4 | Pts/line | ms/move |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name in ordered_agents(agents):
            info = agents[name]
            label = LABELS.get(name, name)
            n_note = f", {info['n_games']} games" if info["n_games"] != len(seeds) else ""
            rows = [(f"**{label}**" + (f" (mean of {len(info['seeds'])} seeds{n_note})" if len(info['seeds']) > 1
                                       else (f" ({info['n_games']} games)" if n_note else "")),
                     info["pooled"])]
            for t, st in info["per_seed"].items():
                rows.append((f"&nbsp;&nbsp;↳ seed {t}", st))
            for lab, st in rows:
                c = st["clears_per_game"]
                L.append(
                    f"| {lab} | {st['mean_score']:,.0f} {_fmt_ci(st['mean_ci'])} | "
                    f"{st['median_score']:,.0f} {_fmt_ci(st['median_ci'])} | {st['mean_lines']:.1f} | "
                    f"{100 * st['top_out_rate']:.0f}% | {st['mean_pieces']:.0f} | "
                    f"{c[0]:.1f} / {c[1]:.1f} / {c[2]:.2f} / {c[3]:.2f} | {st['points_per_line']:.1f} | "
                    f"{st['ms_per_piece']:.1f} |")
            if len(info["seeds"]) > 1:
                L.append(f"| &nbsp;&nbsp;↳ sd of seed means | {info['pooled']['seed_mean_sd']:,.0f} | | | | | | | |")
        cl = comps.get(cap, [])
        if cl:
            L.append(f"\n### Paired comparisons ({cap}-piece cap)\n")
            L.append("Difference A − B in mean score, paired by test seed. CI method per row; "
                     "Wilcoxon signed-rank on the per-game difference of seed-averaged scores.\n")
            L.append("| A − B | Mean diff [95% CI] | Median game diff | Games A > B | Wilcoxon p | CI method |")
            L.append("|---|---:|---:|---:|---:|---|")
            for r in cl:
                sig = " **(sig.)**" if (r["ci"][0] > 0 or r["ci"][1] < 0) and r["wilcoxon_p"] < 0.05 else ""
                L.append(f"| {r['a']} − {r['b']} | {r['mean_diff']:+,.0f} [{r['ci'][0]:+,.0f}, {r['ci'][1]:+,.0f}]{sig} | "
                         f"{r['median_game_diff']:+,.0f} | {100 * r['frac_games_a_better']:.0f}% | "
                         f"{r['wilcoxon_p']:.2g} | {r['ci_method']} (k={r['k_a']} vs {r['k_b']}"
                         + (f"; train seeds {','.join(map(str, r['train_seeds']))}" if r.get('train_seeds') else "")
                         + (f"; {r['n_games']} games" if r.get('n_games') not in (None, len(TEST_SEEDS)) else "") + ") |")
    if skipped:
        L.append("\n## Skipped (checkpoint missing)\n")
        for s in skipped:
            L.append(f"- {s}")
    L.append("\n## Checkpoints\n")
    for name, paths in meta["checkpoints"].items():
        L.append(f"- **{name}**: " + ", ".join(f"`{p}`" for p in paths))
    if meta.get("extra_csv"):
        L.append("\nExternal per-game results merged from: " + ", ".join(f"`{p}`" for p in meta["extra_csv"]))
    L.append(f"\nTiming: {meta['timing_note']}\n")
    return "\n".join(L) + "\n"


def plot(summary: dict, caps: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    caps_l = list(caps)
    n_max = max(len([n for n in summary.get(c, {}) if n != "random"]) for c in caps_l)
    first = [n for n in ordered_agents(summary.get(caps_l[0], {})) if n != "random"]
    shared = all([n for n in ordered_agents(summary.get(c, {})) if n != "random"] == first for c in caps_l)
    fig, axes = plt.subplots(1, len(caps_l), figsize=(4.5 + 5.0 * len(caps_l), 0.42 * n_max + 1.8),
                             squeeze=False, sharey=shared,
                             gridspec_kw={"left": 0.30 if shared else None})
    for i_ax, (ax, cap) in enumerate(zip(axes[0], caps_l)):
        agents = summary.get(cap, {})
        names = [n for n in ordered_agents(agents) if n != "random"]
        data = [agents[n]["matrix"].ravel() for n in names]
        ypos = np.arange(len(names))[::-1]
        bp = ax.boxplot(data, positions=ypos, orientation="horizontal", widths=0.55, showfliers=False, manage_ticks=False,
                        whis=(5, 95), patch_artist=True, medianprops={"color": "#333"},
                        whiskerprops={"color": "#9aa8b8"}, capprops={"color": "#9aa8b8"})
        for patch in bp["boxes"]:
            patch.set_facecolor("#dfe7f2")
            patch.set_edgecolor("#7a8fa8")
        rng = np.random.default_rng(0)
        for y, d in zip(ypos, data):
            ax.scatter(d, y + rng.uniform(-0.18, 0.18, len(d)), s=4, color="#4a6fa5", alpha=0.25, lw=0)
        for y, n in zip(ypos, names):
            st = agents[n]["pooled"]
            lo, hi = st["mean_ci"]
            ax.errorbar(st["mean_score"], y, xerr=[[st["mean_score"] - lo], [hi - st["mean_score"]]],
                        fmt="D", color="#c0392b", ms=5, capsize=4, lw=1.6, zorder=5)
        if "heuristic" in agents:
            ax.axvline(agents["heuristic"]["pooled"]["mean_score"], color="#888", ls="--", lw=1)
        if not shared or i_ax == 0:
            def n_note(n):
                ns = [summary[c][n]["n_games"] for c in caps_l if n in summary.get(c, {})]
                full = [len(caps[c]) for c in caps_l if n in summary.get(c, {})]
                return "" if ns == full else f" [{' / '.join(map(str, ns))} games]"
            ax.set_yticks(ypos)
            ax.set_yticklabels([LABELS.get(n, n) + (f" ({len(agents[n]['seeds'])} seeds)"
                                                    if len(agents[n]["seeds"]) > 1 else "") + n_note(n)
                                for n in names], fontsize=8)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0")
        ax.set_ylim(-0.7, len(names) - 0.3)
        ax.set_xlabel("Game score")
        ax.set_title(f"{cap}-piece cap, {len(caps[cap])} test games", fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    fig.text(0.5, 0.005, "box = quartiles of per-game scores (all training seeds pooled), whiskers 5–95%; "
             "red diamond = mean with 95% CI (two-level bootstrap for multi-seed agents); dashed = heuristic mean",
             ha="center", fontsize=8, color="#555")
    if not shared:
        fig.tight_layout(rect=(0, 0.03, 1, 1))
    else:
        fig.subplots_adjust(left=0.30, right=0.98, top=0.95, bottom=0.07, wspace=0.06)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--caps", default="500,2000")
    ap.add_argument("--games", type=int, default=len(TEST_SEEDS), help="games at the first cap")
    ap.add_argument("--games-long", type=int, default=None,
                    help="games at the longer caps (first N test seeds; default = --games)")
    ap.add_argument("--no-defaults", action="store_true",
                    help="evaluate only the --agents-json specs (e.g. in the stream-b worktree)")
    ap.add_argument("--agents-json", default=None,
                    help="optional JSON list of extra specs {name, kind, path, train_seed, done}")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--chunk", type=int, default=25)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--only", default="", help="comma-separated agent names to (re)play; report uses all cached")
    ap.add_argument("--extra-games-csv", action="append", default=[],
                    help="per-game CSV (test_eval schema) from another worktree; may repeat")
    ap.add_argument("--best-new", default="",
                    help="agent name chosen ON VALIDATION as the best new agent (headline comparison)")
    ap.add_argument("--compare", action="append", default=[],
                    help="extra A:B comparison (may repeat); restricted to the training seeds A and B share")
    ap.add_argument("--out-md", default="docs/results/test_evaluation.md")
    ap.add_argument("--out-csv", default="docs/results/test_evaluation_games.csv")
    ap.add_argument("--out-fig", default="docs/images/test_score_distributions.png")
    ap.add_argument("--no-play", action="store_true", help="only build the report from cache + extra CSVs")
    args = ap.parse_args()

    assert_test_seeds_disjoint(TEST_SEEDS)
    cap_list = [int(c) for c in args.caps.split(",") if c]
    caps = {cap_list[0]: list(TEST_SEEDS[: args.games])}
    for c in cap_list[1:]:
        caps[c] = list(TEST_SEEDS[: (args.games_long or args.games)])

    specs = [] if args.no_defaults else default_specs()
    if args.agents_json:
        for d in json.loads(Path(args.agents_json).read_text()):
            specs.append(Spec(d["name"], d["kind"], d.get("path"), int(d.get("train_seed", -1)), d.get("done"),
                              d.get("n_games"), d.get("n_games_long")))
    if args.only:
        keep = set(args.only.split(","))
        play_specs = [s for s in specs if s.name in keep]
    else:
        play_specs = specs
    t0 = time.time()
    if args.no_play:
        play_specs = []
    games, skipped, timing = run_all(play_specs, caps, args.workers, args.chunk)
    if args.only or args.no_play:
        # Report on everything cached for the full spec list (never plays).
        games, skipped, _ = run_all(specs, caps, workers=1, chunk=args.chunk,
                                    log=lambda *a: None, play=False)
    extra: list[TestGame] = []
    for p in args.extra_games_csv:
        extra.extend(read_games_csv(p))
    known = {(g.agent, g.train_seed, g.max_pieces, g.seed) for g in games}
    games = games + [g for g in extra if (g.agent, g.train_seed, g.max_pieces, g.seed) not in known]

    summary = build_summary(games, caps, args.n_boot)
    pairs = [("lam0.1", "heuristic"), ("lam0.1", "clone"), ("lam0.1", "lam0"), ("lam0.1", "lam1"),
             ("clone", "heuristic"), ("lam0", "heuristic"),
             ("ppo_bc", "clone"), ("ppo_bc", "heuristic"), ("ppo_scratch", "dqn_improved"),
             ("ppo_scratch_1m", "dqn_improved"), ("ppo_scratch_1m", "heuristic"), ("ppo_bc", "lam0.1")]
    if args.best_new:
        pairs.insert(0, (args.best_new, "heuristic"))
        pairs.insert(1, (args.best_new, "lam0.1"))
    for c in args.compare:
        a, b = c.split(":")
        pairs.append((a, b, True))
    seen, uniq = set(), []
    for p in pairs:
        if p not in seen and p[0] != p[1]:
            seen.add(p)
            uniq.append(p)
    comps = make_comparisons(summary, uniq, args.n_boot)

    ckpts: dict = {}
    for s in specs:
        if s.path and _abspath(s.path.partition("@")[0]).is_file():
            ckpts.setdefault(s.name, []).append(s.path)
    meta = {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "test_seeds": f"{TEST_SEEDS[0]:,}–{TEST_SEEDS[-1]:,} ({len(TEST_SEEDS)} seeds; "
                      + ", ".join(f"cap {c}: first {len(v)}" for c, v in caps.items()) + ")",
        "n_boot": args.n_boot,
        "checkpoints": ckpts,
        "extra_csv": args.extra_games_csv,
        "timing_note": (f"this invocation {time.time() - t0:.0f}s wall with {args.workers} workers; "
                        "per-move time in the ms/move column (single-thread CPU, includes feature "
                        "computation)."),
    }
    out_md = ROOT / args.out_md
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(summary, comps, caps, skipped, meta))
    write_games_csv(ROOT / args.out_csv, sorted(games, key=lambda g: (g.max_pieces, g.agent, g.train_seed, g.seed)))
    plot(summary, caps, ROOT / args.out_fig)

    js = {str(cap): {a: {k: v for k, v in info["pooled"].items()} | {
        "per_seed": {str(t): st for t, st in info["per_seed"].items()}}
        for a, info in agents.items()} for cap, agents in summary.items()}
    js["comparisons"] = {str(c): v for c, v in comps.items()}
    js["skipped"] = skipped
    js["timing_cpu_s"] = timing
    out_md.with_name(out_md.stem + "_summary.json").write_text(json.dumps(js, indent=2, default=float))
    print(f"wrote {out_md}, {args.out_csv}, {args.out_fig} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
