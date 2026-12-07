# Results summary: held-out test evaluation, masked PPO and score optimization

This note is for teammates reviewing the branch. It covers what was added, the final held-out test results, what the numbers do and don't show, and how to reproduce them. Detailed tables are linked at the end.

## What was done

1. **Engine speed-up.** Placement search, line clearing and board metrics are vectorized and memoized. The output is bit-identical (tested against the original implementations) and a greedy move is ~18× faster (20 ms → 1.1 ms). This made the rest of the work fit in the compute budget.
2. **A held-out test set.** The old evaluation seeds 0–99 overlap the from-scratch DQN's training episodes, so they weren't held out. `tetris_rl/evaluation/seeds.py` now registers every seed range used anywhere (validation, demos, CEM tuning, each run's training episodes) and asserts at import time that the new `TEST_SEEDS` (1,000,000–1,000,199) are disjoint from all of them. Test seeds were used only to produce the final table below; every checkpoint and hyper-parameter was picked on the 50 validation games.
3. **Proper statistics.** `scripts/run_test_evaluation.py` plays every agent on the same 200 test games at a 500- and a 2000-piece cap. It reports means with bootstrap CIs (two-level over training seeds and games for multi-seed agents), top-out rate, 1/2/3/4-line clear counts and points per line, and paired comparisons by game (paired bootstrap + Wilcoxon signed-rank).
4. **More training seeds.** The clone and the λ = 0 / 0.1 / 1 imitation runs now cover seeds 42–45 (previously 42–43).
5. **Masked PPO** written without Stable-Baselines3 (whose PPO, like its DQN, has no action masking): from scratch, and with the actor initialized from the behaviour clone.
6. **Score optimization.** A clear-size breakdown, a score-aligned reward, 6 extra board features, a CEM-tuned heuristic (also tried as a teacher) and a two-move lookahead.

## Final test table

200 held-out test games, greedy play. "Seeds" = number of training seeds averaged (95% CI from a two-level bootstrap). Points/line: 100 = all singles, 200 = all Tetrises.

| Agent | Seeds | Mean score, 500-piece cap [95% CI] | Top-out | Points/line | Mean score, 2000-piece cap [95% CI] | Top-out |
|---|---:|---:|---:|---:|---:|---:|
| Random | 1 | 10 [5, 15] | 100% | 100 | 10 [5, 15] | 100% |
| Heuristic (default weights) | 1 | 21,208 [21,032, 21,345] | 2% | 109 | 81,546 [79,127, 83,713] | 14% |
| CEM-tuned heuristic (score) | 1 | 25,816 [25,468, 26,100] | 2% | 132 | 100,945 [98,437, 103,188] | 10% |
| DQN from scratch (original) | 1 | 590 [532, 650] | 100% | 103 | 590 [532, 650] | 100% |
| DQN from scratch (improved) | 1 | 884 [826, 944] | 100% | 103 | 884 [826, 944] | 100% |
| Behaviour clone (no RL) | 4 | 21,104 [20,591, 21,630] | 10% | 112 | 65,756 [59,194, 71,772] | 51% |
| Clone + Double DQN, λ=0 | 4 | 23,167 [22,452, 23,823] | 18% | 128 | 62,227 [51,278, 73,295] | 66% |
| Clone + imitation-reg. DQN, λ=0.1 | 4 | 24,627 [23,856, 25,156] | 11% | 132 | 81,283 [62,200, 93,000] | 40% |
| Clone + imitation-reg. DQN, λ=1.0 | 4 | 22,298 [21,877, 22,678] | 6% | 116 | 73,282 [65,754, 80,907] | 42% |
| Masked PPO from scratch, ~480k steps (wall-capped) | 3 | 8,627 [8,035, 9,221] | 98% | 108 | 8,693 [8,067, 9,334] | 100% |
| Masked PPO from scratch, 1M steps | 4 | 21,093 [18,191, 24,006] | 24% | 119 | 57,178 [29,874, 84,658] | 63% |
| Masked PPO, actor init from clone | 4 | 24,515 [23,973, 24,999] | 4% | 126 | 90,568 [86,548, 94,683] | 20% |
| Score reward (v1 feats) clone + λ=0.1 | 2 | 24,879 [24,351, 25,487] | 7% | 130 | 83,667 [78,574, 88,190] | 38% |
| Score features (v2) clone + λ=0.1 | 2 | 25,639 [25,384, 25,907] | 1% | 131 | 99,617 [96,693, 102,300] | 10% |
| Score reward + features clone + λ=0.1 | 4 | 26,862 [26,122, 27,519] | 5% | 140 | 95,351 [90,662, 100,706] | 27% |
| Tuned-teacher clone (v2 + score reward, no RL) | 1 | 24,662 [24,072, 25,194] | 10% | 131 | 79,682 [74,832, 84,205] | 44% |
| Tuned-teacher clone + λ=0.1 | 1 | 24,360 [23,318, 25,351] | 28% | 145 | 54,641 [49,385, 59,936] | 83% |
| Tuned-teacher clone + λ=1 | 1 | 26,862 [26,352, 27,292] | 5% | 140 | 96,190 [92,072, 100,058] | 27% |
| 2-move lookahead + heuristic (100 games) | 1 | 21,988 [21,902, 22,072] | 0% | 111 | 88,340 [87,905, 88,790] (20 games) | 0% |
| 2-move lookahead + CEM-tuned heuristic (100 games) | 1 | 24,524 [24,336, 24,715] | 0% | 124 | 98,975 [98,290, 99,645] (20 games) | 0% |
| 2-move lookahead + λ=0.1 DQN (100 games) | 2 | 29,904 [28,083, 31,780] | 0% | 152 | 114,305 [105,644, 123,206] (20 games) | 10% |
| 2-move lookahead + score reward/features DQN (100 games) | 2 | 32,336 [31,926, 32,880] | 0% | 165 | 126,398 [116,452, 132,480] (20 games) | 5% |

**Rows marked (100 games) are preliminary:** the lookahead agents played only the first 100 test games at the 500-piece cap and the first 20 at the 2000-piece cap, at 17–32 ms per move. The tuned-teacher rows use 1 training seed; reward-only and features-only use 2. The "Masked PPO from scratch, ~480k steps" row is a first batch that was cut off by the 90-minute wall-clock limit under CPU contention; it was re-run at the full 1M steps (the "1M steps" row). Training is deterministic, so both batches are reported rather than one replacing the other. The tuned-teacher λ=1 row and the score reward + features row having the same 500-piece mean (26,862) is a coincidence: they are different models with different per-game scores.

![Test score distributions](../images/test_score_distributions.png)

## Key findings

Significant means the paired 95% CI excludes 0 **and** the Wilcoxon p < 0.05. Differences are at the 500-piece cap unless stated.

**Imitation-regularized DQN**
- λ=0.1 beats the heuristic: +3,418 [+2,642, +3,961], better in 90% of games. It also beats the clone (+3,522), λ=0 (+1,460) and λ=1 (+2,329), all significant.
- The clone alone matches the heuristic (−104, not significant), so the gain above it is due to RL.
- At the 2000-piece cap λ=0.1 only ties the heuristic (−263, not significant): it tops out in 40% of games vs 14%.

**Masked PPO**
- From the clone (300k steps): 24,515, tied with λ=0.1 (−112, not significant), with fewer top-outs (4% vs 11%). At the 2000-piece cap: 90,568, +9,022 over the heuristic (significant). This is the best clone-based agent in long games.
- From scratch (1M steps): 21,093, level with the heuristic (−116, not significant) and +20,208 over the from-scratch DQN. The budgets are **not matched**: the DQN trained for ~19k steps, and PPO at 20k steps scores ~26 on validation. Seed variance is large (17k–25k on validation), and the validation curves are still rising at 1M steps.

**Score optimization**
- Clear breakdown: the heuristic gets 82% of its lines from singles (109 points/line). The DQN's advantage is more multi-line clears, not more lines.
- Score reward + v2 features (**4 training seeds**, 42–45): 26,862, the best learned agent. +5,653 over the heuristic and +2,235 [+1,302, +3,186] over λ=0.1, both significant. At the 2000-piece cap it is +13,805 over the heuristic (significant) but not significantly better than λ=0.1 (+14,068, CI [−81, +31,293]).
- Either change alone is not significantly better than λ=0.1: reward only +588, features only +1,348 (CI excludes 0 but Wilcoxon p = 0.13). Both use 2 seeds, so they are preliminary. At the 2000-piece cap features-only (99.6k) beats the combination (95.4k).
- CEM-tuned heuristic: 25,816 (+4,607 over the default weights) and 100,945 at the 2000-piece cap (+19,400). **It has not been compared head-to-head with the best learned agent.** On raw means the learned agent is higher at 500 pieces and lower at 2000, so we make no claim about which is better.
- Two-move lookahead (**preliminary**: 100 / 20 games, 2 seeds for the DQN rows): +5,072 on the score DQN (32,336) and +5,316 on λ=0.1. It adds only +643 to the default heuristic and *loses* 1,397 on the tuned heuristic. It costs 17–32 ms per move vs 0.6–1.2 ms.

**What did not work**
- Using the tuned heuristic as the teacher: its clone is strong (24,662, +4,110 over the default clone), but λ=0.1 fine-tuning on top of it is unstable. It ties the clone at 500 pieces (−303, not significant) and loses 25,040 at 2000 pieces (28% / 83% top-out). λ=1 fixes this (+2,199 over its clone at 500 pieces). Both results are from 1 seed.
- Longer fine-tuning: 30k RL steps instead of 10k collapses on validation (λ=0.1 drops to ~15k by 20k steps; the score DQN to 2–4k by 30k steps). 1 seed each, validation only, not test-evaluated.

## Caveats

- All strong agents start from a behaviour clone of the heuristic, so their base skill is imitation. Only the gain over the clone is attributable to RL.
- Training is not monotone: the final checkpoint can be far below the best one (λ=0.1 seed 45: best 25,994, final 17,450 on validation). The test numbers use the validation-selected checkpoint (`*_best.pt`), which is a model-selection step on validation data, not on test data.
- The 2000-piece cap tells a different story from the 500-piece cap: top-outs dominate, and several learned agents fall back to or below the heuristic.
- The repository previously called the heuristic "Dellacherie-style". It is actually the 4-feature linear heuristic (lines, aggregate height, holes, bumpiness) with the GA-tuned weights from Yiyuan Lee's Tetris AI write-up; the docstrings now say so.

## Reproduce

Checkpoints are gitignored (some exceed GitHub's 100 MB limit), so retraining is needed. Wall-clock times below are on a 10-core laptop CPU.

```bash
# demos + clones + imitation runs, 4 seeds (~40 min total at --parallel 6)
python scripts/collect_heuristic_demos.py
python scripts/run_guided_experiment.py --bc-only --seeds 42,43,44,45
python scripts/run_imitation_experiment.py --tag exp_imitreg --seeds 42,43,44,45 --parallel 6

# masked PPO: BC-init 300k steps (~17 min/run alone), from scratch 1M steps (~40-54 min/run)
python scripts/run_ppo_experiment.py --variants bc,scratch --seeds 42,43,44,45 --parallel 8
python scripts/analyze_ppo_experiment.py

# score optimization
python scripts/clear_breakdown.py --agent heuristic \
  --agent lam0.1_s42=dqn:models/exp_imitreg/C_lam0.1/seed42/dqn_best.pt
python scripts/run_score_experiment.py --arms reward,features,both --seeds 42,43 --parallel 4
python scripts/run_score_experiment.py --arms both --seeds 44,45 --parallel 2
python scripts/tune_heuristic_cem.py                                      # ~31 min
python scripts/benchmark_move_time.py --agent heuristic=heuristic: --agent la_heuristic=lookahead-heuristic:

# final held-out test evaluation (report only; never use it to pick models)
python scripts/run_test_evaluation.py --workers 8 \
  --agents-json scripts/test_eval_agents_score.json --best-new b_score_both \
  --compare b_score_reward:lam0.1 --compare b_score_features:lam0.1 --compare b_score_both:b_score_features \
  --compare b_tuned_heuristic:heuristic --compare b_tuned_clone:clone --compare b_tuned_pipeline:b_tuned_clone \
  --compare b_tuned_pipeline_lam1:b_tuned_clone --compare b_la_heuristic:heuristic --compare b_la_lam0.1:lam0.1 \
  --compare b_best_la:b_score_both --compare b_la_tuned_heuristic:b_tuned_heuristic --compare ppo_scratch_1m:ppo_scratch
python scripts/make_summary_table.py
```

## Detailed results

| File | Contents |
|---|---|
| [`test_evaluation.md`](test_evaluation.md) | Full test tables at both caps, per-seed rows, every paired comparison |
| `test_evaluation_games.csv`, `test_evaluation_summary.json` | Per-game results and machine-readable summary |
| [`ppo_experiment.md`](ppo_experiment.md) | PPO vs DQN validation curves at matched step budgets; per-run details and wall-clock |
| [`clear_breakdown_validation.md`](clear_breakdown_validation.md) | 1/2/3/4-line clear breakdown on validation games |
| [`cem_tuning.md`](cem_tuning.md), `cem_tuned_weights.json` | CEM settings, tuned weights, validation score |
| [`lookahead_move_time.md`](lookahead_move_time.md) | Per-move decision time with and without lookahead |
