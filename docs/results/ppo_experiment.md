# Masked PPO vs DQN at matched environment-step budgets (validation seeds)

Greedy validation mean score over the 50 VALIDATION_SEEDS games (500-piece cap), mean ± sd over training seeds (n = number of seeds). DQN arms start from the behaviour clone (step 0) and were trained for 10k steps; PPO budgets are longer because PPO steps are much cheaper (no replay, no target network). `best` = best validation evaluation of each run (what `*_best.pt` holds), averaged over seeds; it is optimistically biased (max over evaluations), the held-out test numbers in `test_evaluation.md` are not.

| Agent | 10k | 20k | 50k | 100k | 200k | 300k | 500k | 1000k | best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DQN λ=0 (from clone) | 18,140 ± 4,489 (n=4) |  |  |  |  |  |  |  | 23,861 ± 603 |
| DQN λ=0.1 (from clone) | 21,920 ± 3,412 (n=4) |  |  |  |  |  |  |  | 25,546 ± 383 |
| DQN λ=1 (from clone) | 21,342 ± 396 (n=4) |  |  |  |  |  |  |  | 22,505 ± 282 |
| Behaviour clone (step 0) | 21,241 ± 729 (n=4) | | | | | | | | |
| PPO, actor from clone | 21,350 ± 633 (n=4) | 21,530 ± 580 (n=4) | 21,896 ± 759 (n=4) | 23,000 ± 292 (n=4) | 23,168 ± 499 (n=4) | 24,535 ± 361 (n=4) |  |  | 24,535 ± 361 |
| PPO from scratch, 1M steps | 17 ± 10 (n=4) | 26 ± 18 (n=4) | 678 ± 398 (n=4) | 2,411 ± 260 (n=4) | 4,508 ± 545 (n=4) | 6,502 ± 702 (n=4) | 8,734 ± 819 (n=4) | 21,050 ± 3,608 (n=4) | 21,194 ± 3,407 |
| PPO from scratch, wall-capped (~480k) | 15 ± 11 (n=3) | 23 ± 20 (n=3) | 484 ± 115 (n=3) | 2,452 ± 302 (n=3) | 4,459 ± 657 (n=3) | 6,818 ± 374 (n=3) |  |  | 8,843 ± 353 |

Heuristic on the same validation games: 21,422.
From-scratch DQN (improved preset, ~19k env steps, no curve available): test mean 884.

## PPO run details (last evaluation)

| Variant | Seed | Env steps | Val mean | Val top-out | Pts/line | Train (sampled) score | Entropy | Explained var | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bc | 42 | 300,000 | 24,844 | 0.02 | 126.8 | 22,126 | 0.394 | 0.88 | 5,130 |
| bc | 43 | 300,000 | 24,132 | 0.02 | 123.8 | 22,224 | 0.396 | 0.56 | 5,126 |
| bc | 44 | 300,000 | 24,836 | 0.04 | 130.1 | 21,610 | 0.378 | 0.65 | 5,134 |
| bc | 45 | 300,000 | 24,328 | 0.02 | 124.8 | 21,411 | 0.399 | 0.88 | 995 |
| scratch_1m | 42 | 1,000,000 | 23,028 | 0.14 | 121.7 | 17,132 | 0.391 | 0.87 | 3,237 |
| scratch_1m | 43 | 1,000,000 | 17,152 | 0.52 | 111.8 | 13,358 | 0.399 | 0.78 | 3,199 |
| scratch_1m | 44 | 1,000,000 | 19,000 | 0.36 | 112.7 | 15,187 | 0.408 | 0.89 | 3,197 |
| scratch_1m | 45 | 1,000,000 | 25,018 | 0.02 | 128.7 | 19,068 | 0.450 | -0.18 | 2,376 |
| scratch | 42 | 484,816 | 8,738 | 0.96 | 107.8 | 5,773 | 0.352 | 0.75 | 5,126 |
| scratch | 43 | 482,768 | 7,186 | 1.00 | 108.4 | 6,140 | 0.342 | 0.71 | 5,121 |
| scratch | 44 | 476,624 | 8,554 | 0.96 | 108.2 | 6,097 | 0.368 | 0.77 | 5,124 |
