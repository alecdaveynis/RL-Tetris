# CEM-tuned heuristic

Noisy CEM: 15 iterations × 40 candidates × 8 games (500-piece cap) on tuning seeds 900000+; elite 10; initial sd 0.5, noise 0.1 → 0. Wall 1847s.

| Feature | Default | Tuned |
|---|---:|---:|
| lines | +0.760 | +0.421 |
| aggregate_height | -0.510 | -0.538 |
| holes | -0.360 | -2.514 |
| bumpiness | -0.180 | -0.493 |
| max_well_depth | +0.000 | +1.529 |
| sum_well_depth | +0.000 | -0.317 |
| row_transitions | +0.000 | -0.248 |
| col_transitions | +0.000 | -1.552 |
| ready_rows | +0.000 | +2.085 |
| tetris_ready | +0.000 | -0.011 |
| score_gained | +0.000 | -0.296 |
| max_height | +0.000 | -0.495 |

Validation (50 games, seeds 100000+):

| Weights | Mean score | Median | Lines | Top-out | Clears/game 1/2/3/4 | Pts/line |
|---|---:|---:|---:|---:|---:|---:|
| default | 21,422 | 21,450 | 195.3 | 0% | 160.1 / 14.6 / 1.60 / 0.28 | 109.7 |
| tuned | 25,906 | 26,300 | 194.2 | 4% | 97.5 / 22.5 / 9.42 / 5.88 | 133.4 |
