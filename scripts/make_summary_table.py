#!/usr/bin/env python3
"""
Compact final test table (both piece caps side by side) from
docs/results/test_evaluation_summary.json, for README.md / docs/results/summary.md.

    python scripts/make_summary_table.py > /tmp/table.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_test_evaluation import LABELS  # noqa: E402


def fmt_ci(st) -> str:
    lo, hi = st["mean_ci"]
    return f"{st['mean_score']:,.0f} [{lo:,.0f}, {hi:,.0f}]"


def readme_table(js, names, c0, c1) -> str:
    out = [f"| Agent | Seeds | Mean score, {c0}-piece cap [95% CI] | Top-out | Points/line | "
           f"Mean score, {c1}-piece cap [95% CI] | Top-out |", "|---|---:|---:|---:|---:|---:|---:|"]
    for n in names:
        a, b = js[str(c0)].get(n), js[str(c1)].get(n)
        if a is None:
            continue
        k = len(a.get("train_seeds", [])) or 1
        ng = a.get("n_test_games", a["n_games"] // k)
        lab = LABELS.get(n, n) + (f" ({ng} games)" if ng != 200 else "")
        row = f"| {lab} | {k} | {fmt_ci(a)} | {100 * a['top_out_rate']:.0f}% | {a['points_per_line']:.0f} | "
        if b:
            nb = b.get("n_test_games", b["n_games"] // k)
            row += f"{fmt_ci(b)}{'' if nb == 200 else f' ({nb} games)'} | {100 * b['top_out_rate']:.0f}% |"
        else:
            row += " | |"
        out.append(row)
    return "\n".join(out)


def main() -> None:
    js = json.loads((ROOT / "docs" / "results" / "test_evaluation_summary.json").read_text())
    caps = sorted(int(k) for k in js if k.isdigit())
    c0, c1 = caps[0], caps[-1]
    names = [n for n in LABELS if n in js[str(c0)]] + sorted(n for n in js[str(c0)] if n not in LABELS)
    if "--readme" in sys.argv:
        pick = sys.argv[sys.argv.index("--readme") + 1].split(",") if len(sys.argv) > sys.argv.index("--readme") + 1 else names
        print(readme_table(js, [n for n in pick if n in js[str(c0)]], c0, c1))
        return
    out = [f"| Agent | Seeds | Mean @{c0} [95% CI] | Median @{c0} | Top-out @{c0} | Clears/game 1/2/3/4 @{c0} | "
           f"Pts/line @{c0} | Mean @{c1} [95% CI] | Median @{c1} | Top-out @{c1} | Pts/line @{c1} |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n in names:
        a = js[str(c0)][n]
        b = js[str(c1)].get(n)
        k = len(a.get("train_seeds", [])) or 1
        c = a["clears_per_game"]
        ng = a.get("n_test_games", a["n_games"] // k)
        lab = LABELS.get(n, n) + (f" (n={ng})" if ng != 200 else "")
        row = (f"| {lab} | {k if k > 1 else '1'} | {fmt_ci(a)} | {a['median_score']:,.0f} | {100 * a['top_out_rate']:.0f}% | "
               f"{c[0]:.0f} / {c[1]:.1f} / {c[2]:.1f} / {c[3]:.2f} | {a['points_per_line']:.0f} | ")
        if b:
            nb = b.get("n_test_games", b["n_games"] // k)
            row += (f"{fmt_ci(b)}{'' if nb == 200 else f' (n={nb})'} | {b['median_score']:,.0f} | "
                    f"{100 * b['top_out_rate']:.0f}% | {b['points_per_line']:.0f} |")
        else:
            row += " | | | |"
        out.append(row)
    comps = js.get("comparisons", {})
    for cap in (str(c0), str(c1)):
        if comps.get(cap):
            out.append(f"\nPaired comparisons, {cap}-piece cap (A − B mean score, 95% CI; Wilcoxon p):\n")
            out.append("| A − B | Mean diff [95% CI] | Wilcoxon p | Games A > B |")
            out.append("|---|---:|---:|---:|")
            for r in comps[cap]:
                sig = " ✱" if (r["ci"][0] > 0 or r["ci"][1] < 0) and r["wilcoxon_p"] < 0.05 else ""
                out.append(f"| {r['a']} − {r['b']} | {r['mean_diff']:+,.0f} [{r['ci'][0]:+,.0f}, {r['ci'][1]:+,.0f}]{sig} | "
                           f"{r['wilcoxon_p']:.2g} | {100 * r['frac_games_a_better']:.0f}% |")
            out.append("\n✱ = CI excludes 0 and Wilcoxon p < 0.05.")
    print("\n".join(out))


if __name__ == "__main__":
    main()
