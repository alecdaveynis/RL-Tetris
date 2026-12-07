# Held-out test evaluation

Generated 2026-12-07 18:11 by `scripts/run_test_evaluation.py`. Test seeds: 1,000,000–1,000,199 (200 seeds; cap 500: first 200, cap 2000: first 200) (disjoint from validation, training, demo and tuning seeds; asserted in `tetris_rl/evaluation/seeds.py`). Greedy play (ε = 0). Bootstrap: 10,000 resamples, 95% percentile intervals.

Multi-seed agents: the row `mean of k seeds` averages each test game over the k training-seed models and its CI is a two-level bootstrap (resample training seeds, then test games), so it includes training-seed variance. Individual seeds are listed below it.

Columns: *top-out* = game over before the piece cap; *clears/game* = number of 1/2/3/4-line clears per game; *pts/line* = total score / total lines (100 = all singles, 200 = all Tetrises).


## 500-piece cap (200 games)

| Agent | Mean score [95% CI] | Median [95% CI] | Mean lines | Top-out | Pieces | Clears/game 1 / 2 / 3 / 4 | Pts/line | ms/move |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random** | 10 [5, 15] | 0 [0, 0] | 0.1 | 100% | 25 | 0.1 / 0.0 / 0.00 / 0.00 | 100.0 | 0.3 |
| **Heuristic (default weights)** | 21,208 [21,032, 21,345] | 21,300 [21,200, 21,400] | 194.4 | 2% | 498 | 161.5 / 13.8 / 1.48 / 0.23 | 109.1 | 1.1 |
| **DQN from scratch (original)** | 590 [532, 650] | 500 [400, 600] | 5.7 | 100% | 49 | 5.3 / 0.2 / 0.00 / 0.00 | 103.3 | 1.4 |
| **DQN from scratch (improved)** | 884 [826, 944] | 800 [800, 900] | 8.6 | 100% | 59 | 8.2 / 0.2 / 0.00 / 0.00 | 102.7 | 1.4 |
| **Behaviour clone (no RL)** (mean of 4 seeds) | 21,104 [20,591, 21,630] | 21,750 [21,550, 22,100] | 188.7 | 10% | 485 | 146.8 / 17.9 / 1.78 / 0.22 | 111.8 | 1.7 |
| &nbsp;&nbsp;↳ seed 42 | 20,552 [20,033, 21,034] | 21,800 [21,600, 21,900] | 184.2 | 16% | 476 | 144.0 / 17.3 / 1.66 / 0.16 | 111.5 | 1.5 |
| &nbsp;&nbsp;↳ seed 43 | 20,908 [20,450, 21,319] | 21,750 [21,600, 21,850] | 188.3 | 10% | 484 | 149.2 / 16.8 / 1.61 / 0.19 | 111.0 | 2.1 |
| &nbsp;&nbsp;↳ seed 44 | 21,150 [20,760, 21,482] | 21,800 [21,650, 21,800] | 190.4 | 7% | 488 | 151.0 / 16.7 / 1.68 / 0.27 | 111.1 | 1.9 |
| &nbsp;&nbsp;↳ seed 45 | 21,808 [21,486, 22,094] | 22,300 [22,150, 22,400] | 192.0 | 8% | 491 | 143.0 / 20.7 / 2.15 / 0.28 | 113.6 | 1.4 |
| &nbsp;&nbsp;↳ sd of seed means | 529 | | | | | | | |
| **Clone + Double DQN, λ=0** (mean of 4 seeds) | 23,167 [22,452, 23,823] | 24,125 [23,650, 25,300] | 180.8 | 18% | 468 | 90.1 / 33.8 / 6.08 / 1.23 | 128.1 | 2.1 |
| &nbsp;&nbsp;↳ seed 42 | 22,649 [21,854, 23,409] | 25,350 [25,050, 25,500] | 174.3 | 26% | 454 | 80.5 / 35.3 / 6.21 / 1.12 | 130.0 | 1.5 |
| &nbsp;&nbsp;↳ seed 43 | 23,904 [23,309, 24,442] | 25,100 [25,000, 25,200] | 187.4 | 10% | 481 | 94.9 / 34.8 / 5.98 / 1.22 | 127.6 | 2.5 |
| &nbsp;&nbsp;↳ seed 44 | 23,389 [22,895, 23,847] | 24,400 [24,300, 24,550] | 188.0 | 14% | 483 | 104.8 / 32.3 / 4.95 / 0.93 | 124.4 | 2.0 |
| &nbsp;&nbsp;↳ seed 45 | 22,724 [21,833, 23,569] | 25,600 [25,400, 25,700] | 173.6 | 23% | 452 | 80.0 / 32.7 / 7.18 / 1.67 | 130.9 | 2.2 |
| &nbsp;&nbsp;↳ sd of seed means | 593 | | | | | | | |
| **Clone + imitation-reg. DQN, λ=0.1** (mean of 4 seeds) | 24,627 [23,856, 25,156] | 25,500 [25,175, 26,400] | 186.9 | 11% | 480 | 86.1 / 33.6 / 7.78 / 2.56 | 131.8 | 2.1 |
| &nbsp;&nbsp;↳ seed 42 | 23,734 [22,714, 24,675] | 26,950 [26,500, 27,400] | 168.8 | 28% | 444 | 64.3 / 25.8 / 10.22 / 5.57 | 140.6 | 2.3 |
| &nbsp;&nbsp;↳ seed 43 | 24,848 [24,433, 25,198] | 25,350 [25,200, 25,500] | 193.1 | 5% | 492 | 94.7 / 36.2 / 6.79 / 1.40 | 128.7 | 3.0 |
| &nbsp;&nbsp;↳ seed 44 | 24,788 [24,523, 25,004] | 25,100 [25,000, 25,100] | 195.4 | 2% | 497 | 100.0 / 37.3 / 5.70 / 0.93 | 126.8 | 1.7 |
| &nbsp;&nbsp;↳ seed 45 | 25,136 [24,632, 25,586] | 26,050 [25,900, 26,200] | 190.1 | 9% | 486 | 85.5 / 35.1 / 8.41 / 2.33 | 132.2 | 1.6 |
| &nbsp;&nbsp;↳ sd of seed means | 614 | | | | | | | |
| **Clone + imitation-reg. DQN, λ=1.0** (mean of 4 seeds) | 22,298 [21,877, 22,678] | 22,700 [22,450, 23,000] | 192.1 | 6% | 492 | 135.8 / 22.4 / 3.08 / 0.57 | 116.0 | 1.5 |
| &nbsp;&nbsp;↳ seed 42 | 22,669 [22,302, 22,967] | 23,100 [22,900, 23,200] | 193.1 | 4% | 493 | 132.1 / 23.8 / 3.52 / 0.69 | 117.4 | 1.6 |
| &nbsp;&nbsp;↳ seed 43 | 22,599 [22,320, 22,834] | 22,900 [22,750, 23,000] | 194.3 | 3% | 495 | 136.2 / 23.4 / 3.10 / 0.52 | 116.3 | 1.6 |
| &nbsp;&nbsp;↳ seed 44 | 22,023 [21,606, 22,390] | 22,800 [22,700, 22,900] | 189.6 | 12% | 487 | 133.2 / 22.8 / 2.88 / 0.54 | 116.2 | 1.4 |
| &nbsp;&nbsp;↳ seed 45 | 21,899 [21,550, 22,193] | 22,400 [22,300, 22,500] | 191.6 | 6% | 492 | 141.8 / 19.6 / 2.81 / 0.55 | 114.3 | 1.3 |
| &nbsp;&nbsp;↳ sd of seed means | 393 | | | | | | | |
| **Masked PPO from scratch, ~480k steps (wall-capped)** (mean of 3 seeds) | 8,627 [8,035, 9,221] | 8,600 [7,300, 8,867] | 79.7 | 98% | 241 | 67.2 / 5.5 / 0.44 / 0.04 | 108.2 | 1.7 |
| &nbsp;&nbsp;↳ seed 42 | 8,988 [8,409, 9,587] | 8,300 [7,550, 8,900] | 83.3 | 98% | 250 | 70.8 / 5.6 / 0.39 / 0.03 | 107.8 | 1.6 |
| &nbsp;&nbsp;↳ seed 43 | 8,221 [7,638, 8,825] | 7,400 [6,500, 8,400] | 76.0 | 98% | 232 | 64.1 / 5.2 / 0.42 / 0.04 | 108.2 | 1.6 |
| &nbsp;&nbsp;↳ seed 44 | 8,673 [8,110, 9,255] | 7,650 [6,900, 8,550] | 79.8 | 98% | 242 | 66.7 / 5.7 / 0.50 / 0.04 | 108.7 | 1.8 |
| &nbsp;&nbsp;↳ sd of seed means | 385 | | | | | | | |
| **Masked PPO from scratch, 1M steps** (mean of 4 seeds) | 21,093 [18,191, 24,006] | 21,350 [18,975, 24,550] | 176.7 | 24% | 462 | 116.0 / 22.3 / 4.15 / 0.90 | 119.4 | 2.1 |
| &nbsp;&nbsp;↳ seed 42 | 23,114 [22,634, 23,539] | 24,000 [23,900, 24,100] | 189.4 | 9% | 485 | 114.8 / 28.0 / 4.83 / 1.03 | 122.1 | 2.3 |
| &nbsp;&nbsp;↳ seed 43 | 17,448 [16,703, 18,191] | 20,300 [19,100, 20,800] | 156.1 | 48% | 420 | 122.3 / 13.7 / 1.74 / 0.32 | 111.8 | 1.8 |
| &nbsp;&nbsp;↳ seed 44 | 19,100 [18,454, 19,712] | 21,200 [20,900, 21,600] | 169.1 | 36% | 449 | 128.8 / 16.3 / 2.10 / 0.35 | 113.0 | 1.7 |
| &nbsp;&nbsp;↳ seed 45 | 24,708 [24,338, 25,036] | 25,200 [25,100, 25,350] | 192.2 | 4% | 492 | 97.9 / 31.4 / 7.92 / 1.92 | 128.6 | 2.5 |
| &nbsp;&nbsp;↳ sd of seed means | 3,387 | | | | | | | |
| **Masked PPO, actor init from clone** (mean of 4 seeds) | 24,515 [23,973, 24,999] | 24,800 [24,450, 25,250] | 194.2 | 4% | 495 | 106.9 / 29.2 / 7.20 / 1.83 | 126.2 | 1.8 |
| &nbsp;&nbsp;↳ seed 42 | 25,059 [24,884, 25,219] | 25,200 [25,000, 25,300] | 196.1 | 2% | 499 | 104.0 / 29.4 / 8.26 / 2.12 | 127.8 | 1.6 |
| &nbsp;&nbsp;↳ seed 43 | 23,794 [23,409, 24,130] | 24,300 [24,150, 24,400] | 193.2 | 5% | 492 | 113.0 / 30.1 / 5.48 / 0.92 | 123.1 | 1.6 |
| &nbsp;&nbsp;↳ seed 44 | 24,860 [24,529, 25,158] | 25,400 [25,300, 25,500] | 193.2 | 4% | 494 | 101.6 / 27.6 / 8.63 / 2.63 | 128.7 | 1.5 |
| &nbsp;&nbsp;↳ seed 45 | 24,346 [23,997, 24,646] | 24,700 [24,600, 24,800] | 194.4 | 3% | 495 | 109.1 / 29.7 / 6.41 / 1.64 | 125.3 | 2.4 |
| &nbsp;&nbsp;↳ sd of seed means | 567 | | | | | | | |
| **2-move lookahead + heuristic** (100 games) | 21,988 [21,902, 22,072] | 22,000 [21,900, 22,050] | 198.3 | 0% | 500 | 156.8 / 18.8 / 1.22 / 0.08 | 110.9 | 27.3 |
| **2-move lookahead + λ=0.1 DQN** (mean of 2 seeds, 100 games) | 29,904 [28,083, 31,780] | 29,950 [28,100, 31,800] | 196.3 | 0% | 500 | 42.1 / 39.0 / 12.48 / 9.68 | 152.3 | 62.6 |
| &nbsp;&nbsp;↳ seed 42 | 31,646 [31,440, 31,850] | 31,700 [31,500, 31,900] | 195.2 | 1% | 500 | 31.2 / 28.6 / 14.18 / 16.05 | 162.1 | 73.4 |
| &nbsp;&nbsp;↳ seed 43 | 28,162 [28,040, 28,281] | 28,200 [28,000, 28,300] | 197.4 | 0% | 500 | 53.1 / 49.4 / 10.78 / 3.31 | 142.6 | 51.8 |
| &nbsp;&nbsp;↳ sd of seed means | 2,464 | | | | | | | |
| **CEM-tuned heuristic (score)** | 25,816 [25,468, 26,100] | 26,100 [25,900, 26,300] | 195.2 | 2% | 496 | 99.8 / 22.9 / 9.45 / 5.30 | 132.3 | 1.6 |
| **2-move lookahead + CEM-tuned heuristic** (100 games) | 24,524 [24,336, 24,715] | 24,350 [24,100, 24,600] | 198.3 | 0% | 500 | 123.0 / 22.2 / 6.13 / 3.13 | 123.7 | 68.9 |
| **Score reward (v1 feats) clone + λ=0.1** (mean of 2 seeds) | 24,879 [24,351, 25,487] | 25,600 [25,050, 26,200] | 190.7 | 7% | 488 | 88.3 / 37.1 / 7.13 / 1.68 | 130.5 | 1.4 |
| &nbsp;&nbsp;↳ seed 42 | 24,604 [24,197, 24,960] | 25,200 [25,000, 25,400] | 192.6 | 4% | 493 | 96.8 / 35.9 / 6.49 / 1.14 | 127.7 | 1.0 |
| &nbsp;&nbsp;↳ seed 43 | 25,154 [24,613, 25,640] | 26,100 [26,000, 26,300] | 188.7 | 10% | 484 | 79.8 / 38.3 / 7.79 / 2.23 | 133.3 | 1.8 |
| &nbsp;&nbsp;↳ sd of seed means | 388 | | | | | | | |
| **Score features (v2) clone + λ=0.1** (mean of 2 seeds) | 25,639 [25,384, 25,907] | 25,750 [25,500, 26,000] | 196.0 | 1% | 498 | 92.2 / 35.0 / 8.45 / 2.13 | 130.8 | 2.6 |
| &nbsp;&nbsp;↳ seed 42 | 25,506 [25,309, 25,659] | 25,550 [25,400, 25,700] | 196.4 | 1% | 499 | 96.5 / 33.1 / 8.18 / 2.31 | 129.9 | 2.5 |
| &nbsp;&nbsp;↳ seed 43 | 25,772 [25,526, 25,970] | 25,900 [25,800, 26,000] | 195.6 | 2% | 498 | 87.9 / 36.8 / 8.73 / 1.96 | 131.8 | 2.7 |
| &nbsp;&nbsp;↳ sd of seed means | 187 | | | | | | | |
| **Score reward + features clone + λ=0.1** (mean of 4 seeds) | 26,862 [26,122, 27,519] | 27,350 [27,000, 27,900] | 192.2 | 5% | 492 | 68.2 / 36.7 / 10.96 / 4.45 | 139.7 | 4.0 |
| &nbsp;&nbsp;↳ seed 42 | 26,851 [26,445, 27,198] | 27,400 [27,200, 27,550] | 193.1 | 4% | 493 | 69.5 / 37.5 / 10.79 / 4.08 | 139.0 | 5.9 |
| &nbsp;&nbsp;↳ seed 43 | 27,698 [27,243, 28,072] | 28,200 [28,000, 28,400] | 192.5 | 6% | 493 | 59.2 / 36.3 / 12.54 / 5.79 | 143.9 | 2.8 |
| &nbsp;&nbsp;↳ seed 44 | 25,870 [25,295, 26,398] | 27,000 [26,850, 27,200] | 188.9 | 8% | 484 | 70.5 / 39.5 / 9.10 / 3.02 | 136.9 | 4.0 |
| &nbsp;&nbsp;↳ seed 45 | 27,028 [26,732, 27,260] | 27,200 [27,000, 27,400] | 194.3 | 2% | 498 | 73.6 / 33.5 / 11.39 / 4.92 | 139.1 | 3.2 |
| &nbsp;&nbsp;↳ sd of seed means | 755 | | | | | | | |
| **Tuned-teacher clone (v2 + score reward, no RL)** | 24,662 [24,072, 25,194] | 25,700 [25,500, 25,800] | 187.6 | 10% | 481 | 93.5 / 26.0 / 9.02 / 3.75 | 131.5 | 4.0 |
| **Tuned-teacher clone + λ=0.1** | 24,360 [23,318, 25,351] | 28,100 [27,400, 28,350] | 167.9 | 28% | 440 | 54.1 / 26.6 / 11.54 / 6.50 | 145.0 | 3.6 |
| **Tuned-teacher clone + λ=1** | 26,862 [26,352, 27,292] | 27,550 [27,400, 27,700] | 192.2 | 5% | 490 | 75.7 / 27.8 / 12.28 / 6.04 | 139.8 | 3.2 |
| **2-move lookahead + score reward/features DQN** (mean of 2 seeds, 100 games) | 32,336 [31,926, 32,880] | 32,450 [32,000, 32,900] | 195.8 | 0% | 499 | 26.2 / 28.8 / 13.30 / 18.05 | 165.1 | 60.1 |
| &nbsp;&nbsp;↳ seed 42 | 32,056 [31,877, 32,233] | 32,150 [31,900, 32,400] | 196.3 | 0% | 500 | 27.9 / 31.2 / 12.91 / 16.82 | 163.3 | 69.6 |
| &nbsp;&nbsp;↳ seed 43 | 32,616 [32,080, 32,947] | 32,800 [32,650, 32,950] | 195.3 | 1% | 497 | 24.5 / 26.3 / 13.70 / 19.28 | 167.0 | 50.6 |
| &nbsp;&nbsp;↳ sd of seed means | 396 | | | | | | | |

### Paired comparisons (500-piece cap)

Difference A − B in mean score, paired by test seed. CI method per row; Wilcoxon signed-rank on the per-game difference of seed-averaged scores.

| A − B | Mean diff [95% CI] | Median game diff | Games A > B | Wilcoxon p | CI method |
|---|---:|---:|---:|---:|---|
| b_score_both − heuristic | +5,653 [+4,885, +6,352] **(sig.)** | +5,975 | 98% | 2.1e-34 | two-level bootstrap (training seeds, test games) (k=4 vs 1; train seeds 42,43,44,45) |
| b_score_both − lam0.1 | +2,235 [+1,302, +3,186] **(sig.)** | +1,825 | 88% | 1.9e-23 | two-level bootstrap (training seeds paired, test games) (k=4 vs 4; train seeds 42,43,44,45) |
| lam0.1 − heuristic | +3,418 [+2,642, +3,961] **(sig.)** | +4,162 | 90% | 2.9e-31 | two-level bootstrap (training seeds, test games) (k=4 vs 1; train seeds 42,43,44,45) |
| lam0.1 − clone | +3,522 [+2,939, +4,027] **(sig.)** | +3,862 | 88% | 1.7e-31 | two-level bootstrap (training seeds paired, test games) (k=4 vs 4; train seeds 42,43,44,45) |
| lam0.1 − lam0 | +1,460 [+659, +2,329] **(sig.)** | +1,200 | 72% | 9.3e-10 | two-level bootstrap (training seeds paired, test games) (k=4 vs 4; train seeds 42,43,44,45) |
| lam0.1 − lam1 | +2,329 [+1,315, +3,148] **(sig.)** | +2,775 | 82% | 6.4e-26 | two-level bootstrap (training seeds paired, test games) (k=4 vs 4; train seeds 42,43,44,45) |
| clone − heuristic | -104 [-632, +433] | +200 | 58% | 0.82 | two-level bootstrap (training seeds, test games) (k=4 vs 1; train seeds 42,43,44,45) |
| lam0 − heuristic | +1,958 [+1,247, +2,650] **(sig.)** | +2,612 | 78% | 1e-17 | two-level bootstrap (training seeds, test games) (k=4 vs 1; train seeds 42,43,44,45) |
| ppo_bc − clone | +3,411 [+2,638, +4,227] **(sig.)** | +3,100 | 97% | 2.5e-34 | two-level bootstrap (training seeds paired, test games) (k=4 vs 4; train seeds 42,43,44,45) |
| ppo_bc − heuristic | +3,307 [+2,745, +3,814] **(sig.)** | +3,462 | 96% | 3.4e-34 | two-level bootstrap (training seeds, test games) (k=4 vs 1; train seeds 42,43,44,45) |
| ppo_scratch − dqn_improved | +7,743 [+7,153, +8,332] **(sig.)** | +7,717 | 100% | 1.4e-34 | two-level bootstrap (training seeds, test games) (k=3 vs 1; train seeds 42,43,44) |
| ppo_scratch_1m − dqn_improved | +20,208 [+17,256, +23,095] **(sig.)** | +20,488 | 100% | 1.4e-34 | two-level bootstrap (training seeds, test games) (k=4 vs 1; train seeds 42,43,44,45) |
| ppo_scratch_1m − heuristic | -116 [-3,051, +2,774] | +75 | 52% | 0.98 | two-level bootstrap (training seeds, test games) (k=4 vs 1; train seeds 42,43,44,45) |
| ppo_bc − lam0.1 | -112 [-1,017, +958] | -550 | 36% | 0.14 | two-level bootstrap (training seeds paired, test games) (k=4 vs 4; train seeds 42,43,44,45) |
| b_score_reward − lam0.1 | +588 [-199, +1,544] | -350 | 40% | 0.75 | two-level bootstrap (training seeds paired, test games) (k=2 vs 2; train seeds 42,43) |
| b_score_features − lam0.1 | +1,348 [+628, +2,412] | -225 | 46% | 0.13 | two-level bootstrap (training seeds paired, test games) (k=2 vs 2; train seeds 42,43) |
| b_score_both − b_score_features | +1,636 [+1,054, +2,228] **(sig.)** | +2,050 | 92% | 5.7e-25 | two-level bootstrap (training seeds paired, test games) (k=2 vs 2; train seeds 42,43) |
| b_tuned_heuristic − heuristic | +4,607 [+4,204, +4,947] **(sig.)** | +4,800 | 98% | 4.7e-31 | paired bootstrap over test games (k=1 vs 1) |
| b_tuned_clone − clone | +4,110 [+3,387, +4,834] **(sig.)** | +4,000 | 90% | 1.9e-21 | paired bootstrap over test games (k=1 vs 1; train seeds 42) |
| b_tuned_pipeline − b_tuned_clone | -303 [-1,520, +866] | +2,100 | 70% | 0.038 | paired bootstrap over test games (k=1 vs 1; train seeds 42) |
| b_tuned_pipeline_lam1 − b_tuned_clone | +2,199 [+1,468, +2,934] **(sig.)** | +1,850 | 87% | 1.7e-22 | paired bootstrap over test games (k=1 vs 1; train seeds 42) |
| b_la_heuristic − heuristic | +643 [+515, +771] **(sig.)** | +600 | 81% | 3.8e-13 | paired bootstrap over test games (k=1 vs 1; 100 games) |
| b_la_lam0.1 − lam0.1 | +5,316 [+2,898, +8,188] **(sig.)** | +4,100 | 100% | 3.9e-18 | two-level bootstrap (training seeds paired, test games) (k=2 vs 2; train seeds 42,43; 100 games) |
| b_best_la − b_score_both | +5,072 [+4,472, +5,661] **(sig.)** | +4,650 | 99% | 4.6e-17 | two-level bootstrap (training seeds paired, test games) (k=2 vs 2; train seeds 42,43; 100 games) |
| b_la_tuned_heuristic − b_tuned_heuristic | -1,397 [-1,708, -1,055] **(sig.)** | -1,500 | 13% | 3e-13 | paired bootstrap over test games (k=1 vs 1; 100 games) |
| ppo_scratch_1m − ppo_scratch | +11,260 [+9,151, +13,931] **(sig.)** | +11,533 | 100% | 1.4e-34 | two-level bootstrap (training seeds paired, test games) (k=3 vs 3; train seeds 42,43,44) |

## 2000-piece cap (200 games)

| Agent | Mean score [95% CI] | Median [95% CI] | Mean lines | Top-out | Pieces | Clears/game 1 / 2 / 3 / 4 | Pts/line | ms/move |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random** | 10 [5, 15] | 0 [0, 0] | 0.1 | 100% | 25 | 0.1 / 0.0 / 0.00 / 0.00 | 100.0 | 0.3 |
| **Heuristic (default weights)** | 81,546 [79,127, 83,713] | 86,800 [86,600, 87,000] | 746.0 | 14% | 1880 | 617.4 / 53.2 / 5.99 / 1.05 | 109.3 | 1.2 |
| **DQN from scratch (original)** | 590 [532, 650] | 500 [400, 600] | 5.7 | 100% | 49 | 5.3 / 0.2 / 0.00 / 0.00 | 103.3 | 1.4 |
| **DQN from scratch (improved)** | 884 [826, 944] | 800 [800, 900] | 8.6 | 100% | 59 | 8.2 / 0.2 / 0.00 / 0.00 | 102.7 | 1.5 |
| **Behaviour clone (no RL)** (mean of 4 seeds) | 65,756 [59,194, 71,772] | 65,950 [58,974, 78,062] | 587.8 | 51% | 1496 | 457.1 / 55.4 / 5.62 / 0.78 | 111.9 | 1.7 |
| &nbsp;&nbsp;↳ seed 42 | 57,219 [53,044, 61,303] | 59,400 [47,800, 71,400] | 512.1 | 62% | 1312 | 399.2 / 48.0 / 4.86 / 0.59 | 111.7 | 1.7 |
| &nbsp;&nbsp;↳ seed 43 | 63,992 [60,054, 67,836] | 75,550 [69,550, 86,900] | 575.5 | 55% | 1466 | 454.5 / 51.5 / 5.03 / 0.71 | 111.2 | 2.2 |
| &nbsp;&nbsp;↳ seed 44 | 68,898 [65,182, 72,510] | 87,350 [83,250, 87,750] | 620.5 | 46% | 1576 | 492.0 / 54.6 / 5.37 / 0.79 | 111.0 | 1.5 |
| &nbsp;&nbsp;↳ seed 45 | 72,914 [69,320, 76,465] | 89,200 [88,300, 89,850] | 643.2 | 40% | 1631 | 482.6 / 67.4 / 7.25 / 1.01 | 113.4 | 1.7 |
| &nbsp;&nbsp;↳ sd of seed means | 6,760 | | | | | | | |
| **Clone + Double DQN, λ=0** (mean of 4 seeds) | 62,227 [51,278, 73,295] | 62,538 [47,686, 81,500] | 487.3 | 66% | 1249 | 246.7 / 89.6 / 15.99 / 3.35 | 127.7 | 2.3 |
| &nbsp;&nbsp;↳ seed 42 | 49,078 [44,704, 53,603] | 40,700 [36,200, 45,350] | 378.5 | 85% | 984 | 177.1 / 76.0 / 13.19 / 2.47 | 129.7 | 2.5 |
| &nbsp;&nbsp;↳ seed 43 | 76,758 [72,140, 81,325] | 100,400 [96,350, 101,250] | 602.1 | 45% | 1529 | 307.3 / 109.6 / 19.66 / 4.14 | 127.5 | 2.2 |
| &nbsp;&nbsp;↳ seed 44 | 68,179 [63,545, 72,752] | 80,800 [58,500, 98,300] | 547.4 | 55% | 1395 | 304.3 / 94.3 / 14.49 / 2.77 | 124.5 | 2.3 |
| &nbsp;&nbsp;↳ seed 45 | 54,892 [50,130, 59,821] | 48,650 [40,950, 58,800] | 421.0 | 82% | 1089 | 197.9 / 78.5 / 16.63 / 4.04 | 130.4 | 2.2 |
| &nbsp;&nbsp;↳ sd of seed means | 12,560 | | | | | | | |
| **Clone + imitation-reg. DQN, λ=0.1** (mean of 4 seeds) | 81,283 [62,200, 93,000] | 82,200 [55,171, 102,900] | 621.4 | 40% | 1575 | 291.9 / 113.5 / 24.56 / 7.20 | 130.8 | 2.0 |
| &nbsp;&nbsp;↳ seed 42 | 52,980 [48,010, 57,985] | 43,000 [36,900, 54,100] | 379.9 | 84% | 988 | 149.5 / 58.3 / 22.20 / 11.79 | 139.5 | 3.6 |
| &nbsp;&nbsp;↳ seed 43 | 91,914 [88,337, 95,263] | 102,500 [102,300, 102,700] | 713.4 | 20% | 1798 | 348.6 / 134.0 / 25.07 / 5.42 | 128.8 | 1.8 |
| &nbsp;&nbsp;↳ seed 44 | 92,652 [89,596, 95,422] | 101,200 [101,000, 101,450] | 728.6 | 19% | 1835 | 368.7 / 140.3 / 21.65 / 3.58 | 127.2 | 1.8 |
| &nbsp;&nbsp;↳ seed 45 | 87,586 [83,307, 91,659] | 104,200 [103,400, 104,600] | 663.8 | 35% | 1679 | 300.9 / 121.4 / 29.32 / 8.00 | 132.0 | 1.5 |
| &nbsp;&nbsp;↳ sd of seed means | 19,000 | | | | | | | |
| **Clone + imitation-reg. DQN, λ=1.0** (mean of 4 seeds) | 73,282 [65,754, 80,907] | 74,312 [67,625, 91,000] | 631.8 | 42% | 1603 | 447.5 / 73.2 / 10.03 / 1.94 | 116.0 | 1.4 |
| &nbsp;&nbsp;↳ seed 42 | 76,544 [72,865, 80,025] | 92,600 [91,900, 93,100] | 652.9 | 38% | 1655 | 448.7 / 80.1 / 11.58 / 2.32 | 117.2 | 1.6 |
| &nbsp;&nbsp;↳ seed 43 | 83,682 [80,685, 86,395] | 91,900 [91,500, 92,350] | 723.1 | 20% | 1822 | 514.0 / 84.7 / 10.68 / 1.93 | 115.7 | 1.5 |
| &nbsp;&nbsp;↳ seed 44 | 66,288 [61,985, 70,402] | 84,250 [65,900, 90,700] | 569.9 | 56% | 1454 | 399.7 / 67.9 / 9.28 / 1.65 | 116.3 | 1.4 |
| &nbsp;&nbsp;↳ seed 45 | 66,614 [62,696, 70,458] | 79,750 [68,300, 89,800] | 581.2 | 54% | 1480 | 427.5 / 60.3 / 8.58 / 1.86 | 114.6 | 1.2 |
| &nbsp;&nbsp;↳ sd of seed means | 8,410 | | | | | | | |
| **Masked PPO from scratch, ~480k steps (wall-capped)** (mean of 3 seeds) | 8,693 [8,067, 9,334] | 8,600 [7,300, 8,867] | 80.3 | 100% | 243 | 67.7 / 5.6 / 0.44 / 0.04 | 108.2 | 1.7 |
| &nbsp;&nbsp;↳ seed 42 | 9,110 [8,465, 9,780] | 8,300 [7,550, 8,900] | 84.5 | 100% | 253 | 71.7 / 5.7 / 0.40 / 0.03 | 107.8 | 1.6 |
| &nbsp;&nbsp;↳ seed 43 | 8,256 [7,657, 8,874] | 7,400 [6,500, 8,400] | 76.3 | 100% | 233 | 64.3 / 5.3 / 0.42 / 0.04 | 108.2 | 1.6 |
| &nbsp;&nbsp;↳ seed 44 | 8,714 [8,130, 9,313] | 7,650 [6,900, 8,550] | 80.2 | 100% | 243 | 67.0 / 5.7 / 0.51 / 0.04 | 108.6 | 1.9 |
| &nbsp;&nbsp;↳ sd of seed means | 427 | | | | | | | |
| **Masked PPO from scratch, 1M steps** (mean of 4 seeds) | 57,178 [29,874, 84,658] | 59,012 [25,875, 97,250] | 471.0 | 63% | 1208 | 293.0 / 64.7 / 12.50 / 2.78 | 121.4 | 2.0 |
| &nbsp;&nbsp;↳ seed 42 | 79,433 [75,328, 83,361] | 96,400 [96,050, 96,800] | 652.1 | 33% | 1650 | 397.6 / 96.0 / 16.25 / 3.45 | 121.8 | 2.1 |
| &nbsp;&nbsp;↳ seed 43 | 26,962 [24,408, 29,608] | 21,650 [19,100, 24,200] | 241.4 | 98% | 646 | 189.5 / 20.9 / 2.68 / 0.48 | 111.7 | 1.8 |
| &nbsp;&nbsp;↳ seed 44 | 33,520 [30,523, 36,620] | 29,350 [23,550, 32,850] | 297.3 | 96% | 785 | 227.4 / 28.4 / 3.60 / 0.56 | 112.7 | 1.7 |
| &nbsp;&nbsp;↳ seed 45 | 88,796 [85,230, 92,245] | 101,300 [100,900, 101,800] | 693.2 | 26% | 1751 | 357.5 / 113.4 / 27.46 / 6.61 | 128.1 | 2.2 |
| &nbsp;&nbsp;↳ sd of seed means | 31,452 | | | | | | | |
| **Masked PPO, actor init from clone** (mean of 4 seeds) | 90,568 [86,548, 94,683] | 94,925 [92,185, 100,950] | 718.5 | 20% | 1812 | 396.7 / 108.7 / 25.83 / 6.71 | 126.1 | 1.7 |
| &nbsp;&nbsp;↳ seed 42 | 96,122 [93,545, 98,391] | 101,500 [101,150, 101,800] | 754.3 | 13% | 1899 | 403.2 / 114.5 / 29.68 / 8.27 | 127.4 | 1.6 |
| &nbsp;&nbsp;↳ seed 43 | 88,278 [84,904, 91,421] | 98,000 [97,700, 98,200] | 717.3 | 20% | 1808 | 420.9 / 110.8 / 20.05 / 3.67 | 123.1 | 1.6 |
| &nbsp;&nbsp;↳ seed 44 | 86,750 [82,874, 90,519] | 101,800 [101,000, 102,200] | 675.1 | 32% | 1708 | 357.0 / 96.0 / 29.64 / 9.28 | 128.5 | 1.4 |
| &nbsp;&nbsp;↳ seed 45 | 91,120 [87,939, 94,062] | 99,500 [99,150, 99,900] | 727.2 | 17% | 1832 | 405.9 / 113.4 / 23.97 / 5.64 | 125.3 | 2.3 |
| &nbsp;&nbsp;↳ sd of seed means | 4,122 | | | | | | | |
| **2-move lookahead + heuristic** (20 games) | 88,340 [87,905, 88,790] | 88,400 [87,650, 88,800] | 798.4 | 0% | 2000 | 634.1 / 75.2 / 4.10 / 0.40 | 110.6 | 46.5 |
| **2-move lookahead + λ=0.1 DQN** (mean of 2 seeds, 20 games) | 114,305 [105,644, 123,206] | 120,775 [113,300, 128,600] | 755.1 | 10% | 1900 | 165.3 / 152.4 / 49.52 / 34.10 | 151.4 | 52.7 |
| &nbsp;&nbsp;↳ seed 42 | 114,930 [101,125, 126,546] | 127,550 [126,450, 128,600] | 712.9 | 20% | 1800 | 114.2 / 108.3 / 53.85 / 55.10 | 161.2 | 54.8 |
| &nbsp;&nbsp;↳ seed 43 | 113,680 [113,075, 114,305] | 113,700 [112,900, 114,400] | 797.5 | 0% | 2000 | 216.3 / 196.6 / 45.20 / 13.10 | 142.6 | 50.8 |
| &nbsp;&nbsp;↳ sd of seed means | 884 | | | | | | | |
| **CEM-tuned heuristic (score)** | 100,945 [98,437, 103,188] | 105,350 [104,950, 105,700] | 761.2 | 10% | 1913 | 387.3 / 89.6 / 36.17 / 21.57 | 132.6 | 3.0 |
| **2-move lookahead + CEM-tuned heuristic** (20 games) | 98,975 [98,290, 99,645] | 99,000 [98,300, 99,750] | 798.0 | 0% | 2000 | 488.0 / 92.0 / 26.30 / 11.80 | 124.0 | 50.6 |
| **Score reward (v1 feats) clone + λ=0.1** (mean of 2 seeds) | 83,667 [78,574, 88,190] | 87,275 [80,900, 104,500] | 642.9 | 38% | 1629 | 301.7 / 123.7 / 23.74 / 5.66 | 130.1 | 1.7 |
| &nbsp;&nbsp;↳ seed 42 | 85,690 [81,706, 89,444] | 101,350 [100,400, 101,900] | 671.0 | 34% | 1698 | 338.6 / 124.0 / 22.36 / 4.30 | 127.7 | 1.6 |
| &nbsp;&nbsp;↳ seed 43 | 81,644 [76,860, 86,285] | 104,050 [103,100, 104,700] | 614.8 | 43% | 1560 | 264.8 / 123.3 / 25.11 / 7.01 | 132.8 | 1.8 |
| &nbsp;&nbsp;↳ sd of seed means | 2,861 | | | | | | | |
| **Score features (v2) clone + λ=0.1** (mean of 2 seeds) | 99,617 [96,693, 102,300] | 103,975 [103,050, 105,200] | 761.7 | 10% | 1915 | 358.4 / 136.0 / 32.81 / 8.21 | 130.8 | 3.2 |
| &nbsp;&nbsp;↳ seed 42 | 98,286 [95,903, 100,443] | 103,200 [102,900, 103,500] | 757.8 | 11% | 1906 | 373.7 / 127.8 / 31.21 / 8.71 | 129.7 | 3.6 |
| &nbsp;&nbsp;↳ seed 43 | 100,948 [98,676, 102,931] | 105,050 [104,850, 105,300] | 765.6 | 10% | 1925 | 343.0 / 144.2 / 34.41 / 7.71 | 131.9 | 2.7 |
| &nbsp;&nbsp;↳ sd of seed means | 1,883 | | | | | | | |
| **Score reward + features clone + λ=0.1** (mean of 4 seeds) | 95,351 [90,662, 100,706] | 99,125 [95,725, 109,950] | 686.6 | 27% | 1735 | 251.8 / 129.9 / 37.87 / 15.32 | 138.9 | 3.8 |
| &nbsp;&nbsp;↳ seed 42 | 92,674 [88,474, 96,761] | 109,500 [109,000, 110,100] | 669.3 | 32% | 1692 | 247.2 / 128.6 / 36.06 / 14.16 | 138.5 | 4.9 |
| &nbsp;&nbsp;↳ seed 43 | 91,966 [87,374, 96,429] | 112,200 [111,100, 113,000] | 643.6 | 40% | 1631 | 207.5 / 119.2 / 40.68 / 18.88 | 142.9 | 3.6 |
| &nbsp;&nbsp;↳ seed 44 | 94,068 [89,695, 98,246] | 108,700 [108,400, 109,100] | 687.3 | 24% | 1734 | 256.5 / 145.1 / 32.42 / 10.86 | 136.9 | 3.3 |
| &nbsp;&nbsp;↳ seed 45 | 102,694 [99,690, 105,377] | 109,450 [109,000, 109,950] | 746.1 | 12% | 1880 | 296.1 / 126.8 / 42.30 / 17.37 | 137.6 | 3.2 |
| &nbsp;&nbsp;↳ sd of seed means | 4,973 | | | | | | | |
| **Tuned-teacher clone (v2 + score reward, no RL)** | 79,682 [74,832, 84,205] | 102,450 [100,100, 103,400] | 605.9 | 44% | 1538 | 301.8 / 83.9 / 29.29 / 12.11 | 131.5 | 4.7 |
| **Tuned-teacher clone + λ=0.1** | 54,641 [49,385, 59,936] | 47,050 [36,550, 53,350] | 379.3 | 83% | 985 | 126.4 / 60.0 / 25.86 / 13.84 | 144.0 | 3.6 |
| **Tuned-teacher clone + λ=1** | 96,190 [92,072, 100,058] | 110,400 [109,800, 111,000] | 689.6 | 27% | 1742 | 273.8 / 99.6 / 44.01 / 21.16 | 139.5 | 3.2 |
| **2-move lookahead + score reward/features DQN** (mean of 2 seeds, 20 games) | 126,398 [116,452, 132,480] | 131,550 [130,050, 133,200] | 766.3 | 5% | 1926 | 102.9 / 113.8 / 51.95 / 70.00 | 164.9 | 42.7 |
| &nbsp;&nbsp;↳ seed 42 | 126,595 [118,275, 131,200] | 130,600 [130,200, 131,500] | 773.1 | 5% | 1941 | 108.5 / 121.2 / 50.50 / 67.65 | 163.7 | 56.5 |
| &nbsp;&nbsp;↳ seed 43 | 126,200 [113,730, 132,865] | 132,900 [130,800, 133,350] | 759.5 | 5% | 1911 | 97.3 / 106.3 / 53.40 / 72.35 | 166.2 | 28.6 |
| &nbsp;&nbsp;↳ sd of seed means | 279 | | | | | | | |

### Paired comparisons (2000-piece cap)

Difference A − B in mean score, paired by test seed. CI method per row; Wilcoxon signed-rank on the per-game difference of seed-averaged scores.

| A − B | Mean diff [95% CI] | Median game diff | Games A > B | Wilcoxon p | CI method |
|---|---:|---:|---:|---:|---|
| b_score_both − heuristic | +13,805 [+8,411, +19,568] **(sig.)** | +14,700 | 76% | 2.5e-15 | two-level bootstrap (training seeds, test games) (k=4 vs 1; train seeds 42,43,44,45) |
| b_score_both − lam0.1 | +14,068 [-81, +31,293] | +15,362 | 76% | 4.6e-15 | two-level bootstrap (training seeds paired, test games) (k=4 vs 4; train seeds 42,43,44,45) |
| lam0.1 − heuristic | -263 [-19,188, +12,087] | -2,262 | 45% | 0.21 | two-level bootstrap (training seeds, test games) (k=4 vs 1; train seeds 42,43,44,45) |
| lam0.1 − clone | +15,527 [+1,897, +26,781] **(sig.)** | +15,700 | 74% | 2.1e-18 | two-level bootstrap (training seeds paired, test games) (k=4 vs 4; train seeds 42,43,44,45) |
| lam0.1 − lam0 | +19,056 [+7,657, +29,954] **(sig.)** | +19,800 | 78% | 1.5e-21 | two-level bootstrap (training seeds paired, test games) (k=4 vs 4; train seeds 42,43,44,45) |
| lam0.1 − lam1 | +8,001 [-13,463, +24,702] | +7,475 | 64% | 1.8e-06 | two-level bootstrap (training seeds paired, test games) (k=4 vs 4; train seeds 42,43,44,45) |
| clone − heuristic | -15,790 [-22,532, -9,295] **(sig.)** | -17,900 | 16% | 3.6e-19 | two-level bootstrap (training seeds, test games) (k=4 vs 1; train seeds 42,43,44,45) |
| lam0 − heuristic | -19,319 [-30,290, -7,860] **(sig.)** | -22,362 | 12% | 7.1e-22 | two-level bootstrap (training seeds, test games) (k=4 vs 1; train seeds 42,43,44,45) |
| ppo_bc − clone | +24,812 [+16,901, +34,380] **(sig.)** | +25,550 | 93% | 7.8e-32 | two-level bootstrap (training seeds paired, test games) (k=4 vs 4; train seeds 42,43,44,45) |
| ppo_bc − heuristic | +9,022 [+4,316, +13,795] **(sig.)** | +11,512 | 66% | 3.9e-09 | two-level bootstrap (training seeds, test games) (k=4 vs 1; train seeds 42,43,44,45) |
| ppo_scratch − dqn_improved | +7,809 [+7,186, +8,443] **(sig.)** | +7,717 | 100% | 1.4e-34 | two-level bootstrap (training seeds, test games) (k=3 vs 1; train seeds 42,43,44) |
| ppo_scratch_1m − dqn_improved | +56,293 [+28,772, +83,777] **(sig.)** | +58,338 | 100% | 1.4e-34 | two-level bootstrap (training seeds, test games) (k=4 vs 1; train seeds 42,43,44,45) |
| ppo_scratch_1m − heuristic | -24,368 [-52,072, +3,311] | -27,562 | 10% | 1.1e-23 | two-level bootstrap (training seeds, test games) (k=4 vs 1; train seeds 42,43,44,45) |
| ppo_bc − lam0.1 | +9,285 [-5,804, +32,041] | +10,725 | 69% | 1e-09 | two-level bootstrap (training seeds paired, test games) (k=4 vs 4; train seeds 42,43,44,45) |
| b_score_reward − lam0.1 | +11,220 [-14,116, +36,848] | +11,325 | 64% | 3.5e-06 | two-level bootstrap (training seeds paired, test games) (k=2 vs 2; train seeds 42,43) |
| b_score_features − lam0.1 | +27,170 [+6,459, +48,870] **(sig.)** | +30,675 | 84% | 4e-25 | two-level bootstrap (training seeds paired, test games) (k=2 vs 2; train seeds 42,43) |
| b_score_both − b_score_features | -7,297 [-12,358, -2,277] **(sig.)** | -550 | 50% | 0.0011 | two-level bootstrap (training seeds paired, test games) (k=2 vs 2; train seeds 42,43) |
| b_tuned_heuristic − heuristic | +19,400 [+15,943, +22,725] **(sig.)** | +18,600 | 92% | 4.1e-23 | paired bootstrap over test games (k=1 vs 1) |
| b_tuned_clone − clone | +22,462 [+15,927, +28,712] **(sig.)** | +17,750 | 74% | 2.2e-10 | paired bootstrap over test games (k=1 vs 1; train seeds 42) |
| b_tuned_pipeline − b_tuned_clone | -25,040 [-32,464, -17,420] **(sig.)** | -31,350 | 32% | 2.7e-09 | paired bootstrap over test games (k=1 vs 1; train seeds 42) |
| b_tuned_pipeline_lam1 − b_tuned_clone | +16,508 [+10,160, +22,938] **(sig.)** | +8,000 | 78% | 6.3e-09 | paired bootstrap over test games (k=1 vs 1; train seeds 42) |
| b_la_heuristic − heuristic | +6,175 [+985, +14,400] **(sig.)** | +1,250 | 90% | 0.0012 | paired bootstrap over test games (k=1 vs 1; 20 games) |
| b_la_lam0.1 − lam0.1 | +37,688 [+10,315, +74,360] **(sig.)** | +44,075 | 95% | 4.8e-05 | two-level bootstrap (training seeds paired, test games) (k=2 vs 2; train seeds 42,43; 20 games) |
| b_best_la − b_score_both | +36,690 [+15,350, +56,500] **(sig.)** | +38,000 | 95% | 0.00029 | two-level bootstrap (training seeds paired, test games) (k=2 vs 2; train seeds 42,43; 20 games) |
| b_la_tuned_heuristic − b_tuned_heuristic | -5,175 [-8,560, +300] | -7,650 | 5% | 0.00071 | paired bootstrap over test games (k=1 vs 1; 20 games) |
| ppo_scratch_1m − ppo_scratch | +37,945 [+18,896, +69,115] **(sig.)** | +38,483 | 100% | 1.4e-34 | two-level bootstrap (training seeds paired, test games) (k=3 vs 3; train seeds 42,43,44) |

## Checkpoints

- **dqn_original**: `models/original/dqn_best.pt`
- **dqn_improved**: `models/improved/dqn_best.pt`
- **clone**: `models/exp_guided/B_bc/seed42/dqn_best.pt`, `models/exp_guided/B_bc/seed43/dqn_best.pt`, `models/exp_guided/B_bc/seed44/dqn_best.pt`, `models/exp_guided/B_bc/seed45/dqn_best.pt`
- **lam0**: `models/exp_imitreg/B_lam0/seed42/dqn_best.pt`, `models/exp_imitreg/B_lam0/seed43/dqn_best.pt`, `models/exp_imitreg/B_lam0/seed44/dqn_best.pt`, `models/exp_imitreg/B_lam0/seed45/dqn_best.pt`
- **lam0.1**: `models/exp_imitreg/C_lam0.1/seed42/dqn_best.pt`, `models/exp_imitreg/C_lam0.1/seed43/dqn_best.pt`, `models/exp_imitreg/C_lam0.1/seed44/dqn_best.pt`, `models/exp_imitreg/C_lam0.1/seed45/dqn_best.pt`
- **lam1**: `models/exp_imitreg/D_lam1/seed42/dqn_best.pt`, `models/exp_imitreg/D_lam1/seed43/dqn_best.pt`, `models/exp_imitreg/D_lam1/seed44/dqn_best.pt`, `models/exp_imitreg/D_lam1/seed45/dqn_best.pt`
- **ppo_bc**: `models/exp_ppo/bc/seed42/ppo_best.pt`, `models/exp_ppo/bc/seed43/ppo_best.pt`, `models/exp_ppo/bc/seed44/ppo_best.pt`, `models/exp_ppo/bc/seed45/ppo_best.pt`
- **ppo_scratch**: `models/exp_ppo/scratch/seed42/ppo_best.pt`, `models/exp_ppo/scratch/seed43/ppo_best.pt`, `models/exp_ppo/scratch/seed44/ppo_best.pt`
- **ppo_scratch_1m**: `models/exp_ppo/scratch_full/seed42/ppo_best.pt`, `models/exp_ppo/scratch_full/seed43/ppo_best.pt`, `models/exp_ppo/scratch_full/seed44/ppo_best.pt`, `models/exp_ppo/scratch/seed45/ppo_best.pt`

External per-game results merged in: the score-optimization agents (specs in `scripts/test_eval_agents_score.json`), evaluated in a separate run with the same code and TEST_SEEDS.

Timing: this invocation 14s wall with 8 workers; per-move time in the ms/move column (single-thread CPU, includes feature computation).

