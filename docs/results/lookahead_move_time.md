# Per-move decision time: base agents vs two-move lookahead

Single process, 1 thread, 3 validation games × up to 150 pieces, time spent inside `select_action` only.

| Agent | Moves | Mean ms/move | Median | p95 |
|---|---:|---:|---:|---:|
| heuristic | 450 | 0.58 | 0.46 | 0.90 |
| lookahead + heuristic | 450 | 16.76 | 16.71 | 33.82 |
| CEM-tuned heuristic | 450 | 1.02 | 0.78 | 1.53 |
| lookahead + tuned heuristic | 450 | 26.54 | 27.80 | 56.21 |
| DQN lam0.1 (seed 42) | 450 | 0.73 | 0.56 | 1.05 |
| lookahead + DQN lam0.1 | 450 | 21.50 | 21.73 | 44.31 |
| DQN score reward + v2 features (seed 42) | 450 | 1.21 | 0.93 | 1.78 |
| lookahead + DQN score reward + v2 features | 450 | 31.85 | 33.40 | 67.76 |
