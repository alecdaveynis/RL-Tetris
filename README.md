# Tetris-RL

Deep reinforcement learning for Tetris: a custom placement-action DQN and a masked PPO in PyTorch, a heuristic baseline they learn from, score-optimized variants, and an interactive tool to see inside the network. Cornell CS 4701.

![Interactive explorer preview](docs/images/explorer_preview.png)

*The interactive network explorer ([how to launch](#explore-the-network)): every legal placement scored by the trained DQN, compared with the heuristic's choice.*

## Highlights

- **Placement-level agents.** For each piece, agents choose a legal hard-drop (rotation + column) rather than frame-by-frame key presses.
- **A DQN that scores moves, not actions.** One shared network maps the features of the *resulting* board to a Q-value, so a variable number of legal moves is handled without action masking.
- **Learning from a heuristic.** A DQN trained from scratch scores under 1k. Behaviour-cloning the heuristic and fine-tuning with an imitation-regularized Double DQN scores **24.6k on 200 held-out test games**, +3.4k over the heuristic (significant, 4 training seeds).
- **Masked PPO without Stable-Baselines3.** Started from the clone it ties that DQN; from scratch it reaches heuristic level after 1M steps.
- **Optimizing for game score.** A score-aligned reward plus 6 extra board features gives the best learned agent (**26.9k**, 4 seeds); a two-move lookahead adds about 5k more (preliminary).
- **Reproducible and tested.** Held-out test seeds asserted disjoint from every training, tuning and validation seed; paired statistics; 140 pytest tests.

## The model

![DQN architecture](docs/images/dqn_architecture.png)

`Q(s, a) = f_θ(φ(s, a))`: for each legal placement, compute the 232 features of the board after the move, normalize (LayerNorm), pass through three ReLU layers (256 → 256 → 128), and read out one scalar. The agent plays `argmax_a Q(s, a)`. 158,929 parameters. Vector version: [`dqn_architecture.svg`](docs/images/dqn_architecture.svg).

**The heuristic baseline** is a greedy one-piece evaluator: a weighted sum of lines cleared, aggregate height, holes and bumpiness (weights 0.76 / −0.51 / −0.36 / −0.18, the genetic-algorithm-tuned values from Yiyuan Lee's well-known Tetris AI write-up). It is not Dellacherie's six-feature evaluation.

**Why not Stable-Baselines3?** SB3's DQN and PPO expect a fixed discrete action space with no built-in action masking, while placement Tetris has a different legal set every turn. Both algorithms are implemented here in plain PyTorch.

## Results

### Held-out test results

Every agent plays the **same 200 held-out test games** (`TEST_SEEDS` 1,000,000–1,000,199) greedily, at a 500-piece cap and a 2000-piece cap. `tetris_rl/evaluation/seeds.py` asserts that these seeds are disjoint from every training, demo, tuning and validation seed range. Test seeds were used only for this final report; checkpoints and hyper-parameters were chosen on the 50 validation games. Multi-seed rows average over training seeds, with 95% CIs from a two-level bootstrap (training seeds, then games). Comparisons are paired by game (paired bootstrap + Wilcoxon signed-rank).

| Agent | Seeds | Mean score, 500-piece cap [95% CI] | Top-out | Points/line | Mean score, 2000-piece cap [95% CI] | Top-out |
|---|---:|---:|---:|---:|---:|---:|
| Heuristic (default weights) | 1 | 21,208 [21,032, 21,345] | 2% | 109 | 81,546 [79,127, 83,713] | 14% |
| CEM-tuned heuristic (score) | 1 | 25,816 [25,468, 26,100] | 2% | 132 | 100,945 [98,437, 103,188] | 10% |
| DQN from scratch (improved) | 1 | 884 [826, 944] | 100% | 103 | 884 [826, 944] | 100% |
| Behaviour clone (no RL) | 4 | 21,104 [20,591, 21,630] | 10% | 112 | 65,756 [59,194, 71,772] | 51% |
| Clone + Double DQN, λ=0 | 4 | 23,167 [22,452, 23,823] | 18% | 128 | 62,227 [51,278, 73,295] | 66% |
| Clone + imitation-reg. DQN, λ=0.1 | 4 | 24,627 [23,856, 25,156] | 11% | 132 | 81,283 [62,200, 93,000] | 40% |
| Clone + imitation-reg. DQN, λ=1.0 | 4 | 22,298 [21,877, 22,678] | 6% | 116 | 73,282 [65,754, 80,907] | 42% |
| Masked PPO from scratch, 1M steps | 4 | 21,093 [18,191, 24,006] | 24% | 119 | 57,178 [29,874, 84,658] | 63% |
| Masked PPO, actor init from clone | 4 | 24,515 [23,973, 24,999] | 4% | 126 | 90,568 [86,548, 94,683] | 20% |
| Score reward + features clone + λ=0.1 | 4 | 26,862 [26,122, 27,519] | 5% | 140 | 95,351 [90,662, 100,706] | 27% |
| 2-move lookahead + λ=0.1 DQN (100 games) | 2 | 29,904 [28,083, 31,780] | 0% | 152 | 114,305 [105,644, 123,206] (20 games) | 10% |
| 2-move lookahead + score reward/features DQN (100 games) | 2 | 32,336 [31,926, 32,880] | 0% | 165 | 126,398 [116,452, 132,480] (20 games) | 5% |

Lookahead rows are **preliminary**: 2 training seeds (42, 43), and only the first 100 test games at the 500-piece cap and the first 20 at the 2000-piece cap, because each move costs 20–30 ms. Points/line: 100 = all singles, 200 = all Tetrises.

![Test score distributions](docs/images/test_score_distributions.png)

*Per-game test scores for every agent, including the ablations. Box = quartiles, whiskers 5–95%, red = mean with 95% CI, dashed = heuristic mean.*

**Key findings** (500-piece cap unless stated; "significant" = paired CI excludes 0 and Wilcoxon p < 0.05):

- **Imitation regularization works.** λ=0.1 beats the heuristic by +3,418 [+2,642, +3,961] and wins 90% of games. It also beats the clone (+3,522), λ=0 (+1,460) and λ=1 (+2,329), all significant. The clone alone only matches the heuristic (−104, not significant), so the gain above it is RL.
- **Long games are harder.** At the 2000-piece cap λ=0.1 ties the heuristic (−263, not significant) because it tops out in 40% of games vs 14%.
- **PPO from the clone ties the DQN** (−112 vs λ=0.1, not significant) with fewer top-outs (4% vs 11%). At the 2000-piece cap it is the strongest clone-based agent: 90.6k, +9.0k over the heuristic (significant).
- **PPO from scratch reaches heuristic level** after 1M steps (−116, not significant) with no demonstrations, and beats the from-scratch DQN by +20.2k. The budgets are not matched (1M vs ~19k steps; at 20k steps PPO scores ~26 on validation), and seeds vary widely (17k–25k on validation).
- **Score reward + features is the best learned agent** (4 training seeds): +5,653 over the heuristic and +2,235 [+1,302, +3,186] over λ=0.1, both significant. The gain comes from multi-line clears (140 points/line vs 109). At the 2000-piece cap it beats the heuristic (+13.8k) but not λ=0.1 significantly. Either change alone is not significantly better than λ=0.1 (2 seeds each, preliminary).
- **Tuning the heuristic for score helps it a lot.** The CEM-tuned heuristic scores 25,816 (+4,607) and 100.9k at the 2000-piece cap. It has **not yet been compared head-to-head** with the best learned agent: on raw means the learned agent is higher at 500 pieces (26.9k vs 25.8k) and lower at 2000 (95.4k vs 100.9k), so we make no claim about which is better.
- **Two-move lookahead** (preliminary, see above) adds +5,072 to the score DQN (32.3k) and +5,316 to λ=0.1, but only +643 to the default heuristic and −1,397 to the tuned one.
- **Did not work:** λ=0.1 fine-tuning from a clone of the tuned heuristic is unstable (−25k vs its clone at 2000 pieces; λ=1 fixes it, 1 seed), and fine-tuning for 30k instead of 10k steps collapses both DQN variants on validation.

Write-up for teammates: [`docs/results/summary.md`](docs/results/summary.md). Full tables (per-seed rows, clear breakdown, every paired test at both caps): [`docs/results/test_evaluation.md`](docs/results/test_evaluation.md); per-game CSV: `docs/results/test_evaluation_games.csv`.

### Training recipe behind the best agent

![Training pipeline](docs/images/training_pipeline.png)

A DQN trained from scratch stays far from the heuristic. Behaviour-cloning the heuristic gets to its level, but plain DQN fine-tuning then drifts away from it. Adding a persistent imitation loss, `L = L_TD + λ·L_imit` (cross-entropy over legal placements against the heuristic's choice), lets RL improve on the clone: with λ=0.1 the test score rises above both the clone and the heuristic.

![Validation score vs RL steps](docs/images/imitation_val_score.png)

*Mean (top) and median (bottom) greedy validation score over 50 fixed games vs RL environment steps, seeds 42–45. Dashed = clone at step 0, dotted = 85% of clone, dash-dot = heuristic. Only λ differs between arms. The last checkpoint is often worse than the best one, so the agents tested above use the validation-selected checkpoint.*

![Imitation trade-off](docs/images/imitation_tradeoff.png)

*Without the imitation term (λ=0), the policy drifts from the expert and tops out more often; λ=0.1 improves the score while keeping top-outs near the clone's level; λ=1 preserves the clone but does not improve on it.*

<details>
<summary>Validation numbers and caveats</summary>

**Imitation-regularized fine-tuning (10k RL steps, mean validation score over 50 games): selected checkpoint (final checkpoint).**

| Agent | Seed 42 | Seed 43 | Seed 44 | Seed 45 |
|---|---:|---:|---:|---:|
| Behaviour clone (no RL) | 20,868 | 20,720 | 21,062 | 22,314 |
| Standard DQN (λ=0) | 23,362 (17,292) | 24,664 (19,216) | 23,982 (12,614) | 23,436 (23,436) |
| Imitation-regularized, λ=0.1 | **25,644** (25,644) | **25,474** (22,924) | **25,072** (21,662) | **25,994** (17,450) |
| Imitation-regularized, λ=1.0 | 22,868 (21,652) | 22,524 (21,474) | 22,184 (21,482) | 22,444 (20,762) |

Caveats: the strong agents start from a behaviour clone, so the clone's skill is imitation; only the gain above it is attributable to RL. Training is not monotone: even λ=0.1 can end the 10k steps well below its best checkpoint (seed 45: 17,450), so validation-based checkpoint selection matters. The earlier from-scratch table on "100 shared seeded games" (`--seed 0`) is superseded: those seeds overlapped the from-scratch DQN's training episodes. The held-out test table above replaces it (DQN from scratch: 590 original, 884 improved).

Reproduce (needs the demos and clone checkpoints from `scripts/collect_heuristic_demos.py` / `scripts/run_guided_experiment.py`):

```bash
python scripts/run_guided_experiment.py --bc-only --seeds 42,43,44,45
python scripts/run_imitation_experiment.py --tag exp_imitreg --seeds 42,43,44,45 --parallel 6
python scripts/analyze_imitation_experiment.py
python -m tetris_rl.visualization.results_figures      # regenerate the figures above
```

</details>

### Masked PPO (no Stable-Baselines3)

`tetris_rl/agents/ppo_agent.py`, `tetris_rl/training/train_ppo.py`, `scripts/run_ppo_experiment.py`.

- **Actor:** the DQN's per-placement network, giving one logit per legal placement with a softmax over the legal set only, so masking is exact.
- **Critic:** a separate V(s) network on the 229-d pre-placement state. The actor scores after-states while V needs one value per state, and a separate critic lets a behaviour-cloned actor stay untouched while the critic warms up.
- **Training:** standard PPO (clipped surrogate 0.2, GAE γ=0.99 / λ=0.95, entropy bonus, 2048-step rollouts, KL early stop).
- **BC-init:** loads the clone with logits ×4, warms up the critic for 8,192 steps with the actor frozen, then trains at actor lr 3e-5. These settings were chosen on validation pilots.

![PPO validation curves](docs/images/ppo_val_curves.png)

*Validation score vs environment steps. Left: PPO from the clone vs the DQN λ arms (x-axis linear to 10k, log beyond). Right: PPO from scratch, 4 seeds. PPO steps are much cheaper than DQN steps (no replay buffer), so budgets differ: 300k steps from the clone (~17 min/run), 1M from scratch (40–54 min/run).* Details: [`docs/results/ppo_experiment.md`](docs/results/ppo_experiment.md).

### Optimizing for game score

The engine pays 100 / 300 / 500 / 800 for 1 / 2 / 3 / 4 lines. The heuristic gets 82% of its lines from singles (≈110 points/line); the λ=0.1 DQN clears about as many lines but more of them as multi-line clears (127–141 points/line). That is where its advantage comes from ([`clear_breakdown_validation.md`](docs/results/clear_breakdown_validation.md)).

- **Score reward and features** (`--reward-mode score`, `--feature-set v2`): line rewards proportional to game score, softer height/bumpiness penalties, and 6 extra after-state features (well depths, row/column transitions, rows a vertical I would clear, Tetris-ready). Old checkpoints still load as `v1`. `scripts/run_score_experiment.py` reruns demos → clone → λ=0.1 for each arm.
- **CEM-tuned heuristic** (`scripts/tune_heuristic_cem.py`): the cross-entropy method over 12 weights, tuned for score on separate tuning seeds ([`cem_tuning.md`](docs/results/cem_tuning.md)).
- **Two-move lookahead** (`tetris_rl/agents/lookahead.py`): searches every (current, next) placement pair using the preview piece. It costs 17–32 ms per move vs 0.6–1.2 ms without it ([`lookahead_move_time.md`](docs/results/lookahead_move_time.md)).

| Variant (500-piece cap) | Training seeds | Test mean | Paired comparison |
|---|---:|---:|---|
| λ=0.1 DQN (baseline) | 4 | 24,627 | |
| Score reward only | 2 | 24,879 | +588 vs λ=0.1, not significant (preliminary) |
| Score features only | 2 | 25,639 | +1,348 vs λ=0.1, not significant (preliminary) |
| Score reward + features | 4 | **26,862** | **+2,235 vs λ=0.1, significant** |
| Tuned-heuristic teacher, clone + λ=0.1 | 1 | 24,360 | −303 vs its clone, not significant; −25k at 2000 pieces (preliminary) |
| Tuned-heuristic teacher, clone + λ=1 | 1 | 26,862 | +2,199 vs its own clone (preliminary) |

## Explore the network

![Network view](docs/images/explorer_network.png)

*Forward pass for one candidate move. Edges are weight × activation (green pushes the next unit up, red pushes it down). The side panel decomposes the final Q-value exactly.*

```bash
export PYTHONPATH=.        # or `pip install -e .`
python -m tetris_rl.visualization.explorer                                  # opens http://127.0.0.1:8765
python -m tetris_rl.visualization.explorer --model models/improved/dqn_best.pt
```

It loads a real checkpoint (default: the first existing of `models/exp_imitreg/C_lam0.1/seed43/dqn_best.pt` or `models/improved/dqn_best.pt`; any `models/**/*.pt` works from the dropdown), serves a self-contained page on localhost, and needs no extra dependencies.

- **Pick a state:** play N pieces with an agent from a seed, jump to the **next position where the DQN and heuristic disagree**, or paint the board by hand and choose the current and next piece.
- **See every legal placement** with its resulting board, Q-value and rank; the DQN's choice and the heuristic's choice are highlighted.
- **Compare** the two agents' picks side by side (Q-value, heuristic score, lines, holes, height, bumpiness).
- **Inspect the network:** per-layer activations, strongest connections, per-unit inputs on hover/click, and the exact `Q = Σ wₖhₖ + b` breakdown.
- **Play forward** with the selected, DQN or heuristic move. `←` / `→` step through placements.

Shareable links work too, e.g. `http://127.0.0.1:8765/?seed=11&pieces=26&disagree=1`.

Regenerate the architecture diagram (SVG + PNG): `python -m tetris_rl.visualization.architecture_diagram --out-dir docs/images`.

## Quick start

Requires **Python 3.11+** (3.12–3.14 also work). The UI uses `pygame-ce` (API-compatible with pygame, with wheels for newer Python versions).

```bash
cd RL-Tetris
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

**Play / watch** (Pygame; keys: ← → move, ↑ rotate, Space drop, 1–5 switch Human/Random/Heuristic/DQN/PPO, P pause, R restart, +/− speed):

```bash
python -m tetris_rl.ui.pygame_app --mode human
python -m tetris_rl.ui.pygame_app --mode heuristic
python -m tetris_rl.ui.pygame_app --mode dqn --model models/improved/dqn_best.pt
python -m tetris_rl.ui.pygame_app --mode ppo --ppo-model models/exp_ppo/bc/seed42/ppo_best.pt
```

**Train:**

```bash
python -m tetris_rl.training.train_dqn --preset improved --episodes 5000 --seed 42
```

**Evaluate** (greedy, ε=0; reports game score and lines, not shaped reward):

```bash
python -m tetris_rl.evaluation.evaluate --agent heuristic --games 100 --seed 0
python -m tetris_rl.evaluation.evaluate --agent dqn --model models/improved/dqn_best.pt --games 100 --seed 0
python -m tetris_rl.evaluation.compare_ab --games 100 --seed 0 \
  --original-model models/original/dqn_best.pt --improved-model models/improved/dqn_best.pt \
  --out-dir results/ab_comparison
```

**Held-out test evaluation** (final reporting only; plays every agent on the 200 test seeds at 500 and 2000 pieces, caches results per checkpoint, and writes `docs/results/test_evaluation*` and the figure above):

```bash
python scripts/run_test_evaluation.py --workers 8 \
  --agents-json scripts/test_eval_agents_score.json --best-new b_score_both
```

**Train PPO / score variants:**

```bash
python scripts/run_ppo_experiment.py --variants bc,scratch --seeds 42,43,44,45 --parallel 8
python scripts/run_score_experiment.py --arms both --seeds 42,43,44,45 --parallel 4
python scripts/tune_heuristic_cem.py
```

<details>
<summary>More training options (presets, imitation fine-tuning)</summary>

| Preset | Meaning |
|--------|---------|
| `improved` (default) | Double DQN, LayerNorm, lr `5e-4`, ε-decay 15k steps, **delta-based** rewards |
| `original` | Pre-audit ablation: vanilla DQN, lr `1e-3`, absolute-height reward shaping |

```bash
# Ablation (legacy shaping + hyper-parameters)
python -m tetris_rl.training.train_dqn --preset original --episodes 400 --seed 42 \
  --checkpoint-dir models/original --log-dir results/train_original

# Imitation-regularized fine-tuning from a behaviour-cloned checkpoint
python -m tetris_rl.training.train_dqn --preset improved --reward-mode delta --seed 42 \
  --init-from models/exp_guided/B_bc/seed42/dqn_best.pt \
  --demo-path results/exp_demos/heuristic_demos_train.npz \
  --demo-val-path results/exp_demos/heuristic_demos_val.npz --demo-prefill \
  --imitation-weight 0.1 --epsilon-start 0.05 --epsilon-end 0.05 \
  --max-steps 10000 --eval-at-steps 1000,2500,5000,7500,10000 --eval-at-start \
  --train-seed-base 400000 --checkpoint-dir models/my_run --log-dir results/my_run
```

Useful flags: `--device cpu|mps|cuda`, `--resume PATH`, `--double-dqn` / `--no-double-dqn`, `--no-tb`, `--init-from` (weights + Adam only), `--imitation-weight λ` (0 = log only), `--imitation-batch-size`, `--grad-diag-every`, `--train-seed-base`, `--eval-at-steps`. Checkpoints are written to `models/*/dqn_best.pt`, `dqn_latest.pt`, `dqn_final.pt`. Equal-budget A/B: `bash scripts/run_ab_experiment.sh 400`.

</details>

## Project layout

| Path | Role |
|------|------|
| `tetris_rl/engine.py` | Pure game logic (no RL, no rendering) |
| `tetris_rl/features.py` | Board metrics and state-action features |
| `tetris_rl/rewards.py` | Configurable shaped training rewards |
| `tetris_rl/environment.py` | Gymnasium env + legal-action mask |
| `tetris_rl/agents/` | Random, heuristic, CEM-tunable heuristic, DQN, masked PPO, two-move lookahead |
| `tetris_rl/training/` | Replay buffer, DQN and PPO training CLIs, demos / behaviour cloning, imitation loss, diagnostics |
| `tetris_rl/evaluation/` | Seeded evaluation, seed registry (held-out test seeds), test-evaluation statistics |
| `tetris_rl/ui/pygame_app.py` | Human play + AI watch mode |
| `tetris_rl/visualization/` | Read-only tooling: network explorer, architecture diagram, result figures |
| `scripts/`, `tests/` | Experiment runners / analysis; pytest suite (140 tests) |
| `models/`, `results/` | Checkpoints, logs and run outputs (gitignored) |
| `docs/results/`, `docs/images/` | Committed result tables and write-ups; images used in this README |

<details>
<summary>Code architecture diagram</summary>

```mermaid
flowchart TB
    subgraph Engine["tetris_rl/engine.py"]
        Board[Board 10x20]
        Pieces[7-bag Tetrominoes]
        Place[Placement enumeration]
    end
    subgraph Env["tetris_rl/environment.py"]
        Obs[Observation vector]
        Mask[Legal action mask]
        Rew[Shaped rewards]
    end
    subgraph Agents["Agents"]
        Rand[Random]
        Heur[Heuristic]
        DQN[Placement DQN]
    end
    subgraph Train["Training"]
        Buf[Replay buffer]
        Opt[Bellman / Huber loss]
        CKPT[Checkpoints]
    end
    subgraph Eval["Evaluation"]
        Metrics[Score / lines / survival]
        Charts[Matplotlib charts]
    end
    UI[Pygame UI]
    Engine --> Env
    Env --> Agents
    DQN --> Buf --> Opt --> CKPT
    Agents --> Eval --> Charts
    Engine --> UI
    Agents --> UI
```

</details>

<details>
<summary>RL design (DQN, state, actions, reward)</summary>

**DQN.** Placement-action value learning (custom PyTorch):

1. Enumerate legal hard-drop placements.
2. Compute state-action features φ(s, a) for each (resulting board + piece info).
3. Q-network MLP: `Q(s, a) = f_θ(φ(s, a))` (input LayerNorm in `improved`).
4. ε-greedy selection during training; greedy at evaluation.
5. Experience replay, Huber (Smooth L1) loss, gradient clipping, hard target sync.
6. Bootstrap from the max over legal next actions; **Double DQN** (online argmax, target evaluation) is on in `improved`.
7. Terminal states bootstrap to 0.

Audit notes (`results/AUDIT.md`): Bellman and next-action handling were already correct; the main learning bugs were reward shaping (absolute height tax) and a terminal survival bonus on no-move game-overs.

**State representation** (232-d input to the DQN): resulting board occupancy (200), current piece one-hot (7), next piece one-hot (7), column heights (10), and 8 scalars (aggregate height, holes, bumpiness, max height, lines cleared, and the before-to-after change in holes / height / bumpiness). The agent never sees pieces beyond the single preview.

**Action space.** Variable legal placements each turn, indexed `0 .. n_legal-1` with a boolean mask of length `MAX_ACTIONS` (40). The DQN only scores enumerated placements.

**Reward (training).** Improved (default): delta-based board terms (changes in holes / aggregate height / bumpiness), line-clear bonuses, a survival bonus and a large game-over penalty. Original (ablation): an absolute aggregate-height penalty every step. Training reward is not the evaluation metric: published tables use engine **score** and **lines cleared**.

</details>

## Limitations and next steps

- No HOLD / full SRS / T-spins / combo scoring; placement actions only.
- The strong agents start from a behaviour clone of the heuristic. From scratch, DQN stays under 1k and PPO needs ~1M steps to reach heuristic level, with large seed variance.
- Long games: most learned agents top out far more often than the heuristic at the 2000-piece cap (λ=0.1: 40% vs 14%).
- Preliminary results: the lookahead rows (2 seeds, 100 / 20 test games), reward-only and features-only (2 seeds) and the tuned-teacher pipeline (1 seed). The best learned agent has not been compared head-to-head with the CEM-tuned heuristic.
- Fine-tuning is short (10k RL steps) and longer runs collapsed. Next: learning-rate decay or a slower target network for longer fine-tuning, more seeds for the preliminary arms, and the score-optimized agent as PPO's starting point.
- `--resume` restores the replay buffer, so `dqn_final.pt` / `dqn_latest.pt` can be hundreds of MB; experiment checkpoints (`models/exp_*/`, `models/frozen/`) are gitignored because GitHub rejects files over 100 MB.
- The evaluation `--max-pieces` cap inflates heuristic "survival" relative to natural top-out.
