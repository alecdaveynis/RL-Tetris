# Tetris-RL

Deep reinforcement learning for Tetris: a custom placement-action DQN in PyTorch, a heuristic baseline it learns from, and an interactive tool to see inside the network. We also report additional experiments with a masked PPO agent and score-aligned training. Cornell CS 4701.

![Interactive explorer preview](docs/images/explorer_preview.png)

*The interactive network explorer ([how to launch](#explore-the-network)): every legal placement scored by the trained DQN, compared with the heuristic's choice.*

## Highlights

- **Placement-level agents.** For each piece, agents choose a legal hard-drop (rotation + column) rather than frame-by-frame key presses.
- **A DQN that scores moves, not actions.** One shared network maps the features of the *resulting* board to a Q-value, so a variable number of legal moves is handled without a fixed action head.
- **Learning from a heuristic.** A DQN trained from scratch scores under 1k; behaviour-cloning the heuristic and fine-tuning with an imitation-regularized Double DQN reaches ~24.6k on 200 held-out test games, above the heuristic itself (~21.2k; 4 training seeds).
- **Additional experiments.** A masked PPO agent and a score-aligned reward, tested on the same held-out games ([below](#additional-experiments)).
- **Reproducible and tested.** Seeded evaluation with held-out test seeds, experiment scripts, and 140 pytest tests.

![Mean game score by agent on held-out test games](docs/images/results_overview_test.png)

## The model

![DQN architecture](docs/images/dqn_architecture.png)

`Q(s, a) = f_θ(φ(s, a))`: for each legal placement, compute the 232 features of the board after the move, normalize (LayerNorm), pass through three ReLU layers (256 → 256 → 128), and read out one scalar. The agent plays `argmax_a Q(s, a)`. 158,929 parameters. Vector version: [`dqn_architecture.svg`](docs/images/dqn_architecture.svg).

**Why not Stable-Baselines3 DQN?** SB3's DQN expects a fixed discrete action space and has no built-in action masking, while placement Tetris has a different legal set every turn. The PPO agent in [Additional experiments](#additional-experiments) is implemented in plain PyTorch for the same reason.

## Results

### Training recipe behind the best agent

![Training pipeline](docs/images/training_pipeline.png)

A DQN trained from scratch stays far from the heuristic. Behaviour-cloning the heuristic gets to its level, but plain DQN fine-tuning then drifts away from it. Adding a persistent imitation loss, `L = L_TD + λ·L_imit` (cross-entropy over legal placements against the heuristic's choice), lets RL improve on the clone: with λ=0.1 the held-out test score rises above both the clone and the heuristic.

![Validation score vs RL steps](docs/images/imitation_val_score.png)

*Mean (top) and median (bottom) greedy validation score over 50 fixed games vs RL environment steps, seeds 42–45. Dashed = clone at step 0, dotted = 85% of clone, dash-dot = heuristic. Only λ differs between arms.*

![Imitation trade-off](docs/images/imitation_tradeoff.png)

*Without the imitation term (λ=0), the policy drifts from the expert and tops out more often; λ=0.1 improves the score while keeping top-outs near the clone's level; λ=1 preserves the clone but does not improve on it.*

<details>
<summary>Numbers and caveats</summary>

**Held-out test: 200 games** (seeds 1,000,000–1,000,199, asserted disjoint from every training, demo, tuning and validation seed; greedy, `--max-pieces 500`). Learned agents average over 4 training seeds (42–45); 95% CIs from a bootstrap over training seeds and games.

| Agent | Mean score [95% CI] | Median | Mean lines | Top-out |
|-------|--------------------:|-------:|-----------:|--------:|
| Random | 10 [5, 15] | 0 | 0.1 | 100% |
| Heuristic | 21,208 [21,032, 21,345] | 21,300 | 194.4 | 2% |
| DQN original | 590 [532, 650] | 500 | 5.7 | 100% |
| DQN improved | 884 [826, 944] | 800 | 8.6 | 100% |
| Behaviour clone (no RL) | 21,104 [20,591, 21,630] | 21,750 | 188.7 | 10% |
| Standard DQN (λ=0) | 23,167 [22,452, 23,823] | 24,125 | 180.8 | 18% |
| Imitation-regularized, λ=0.1 | **24,627 [23,856, 25,156]** | **25,500** | **186.9** | **11%** |
| Imitation-regularized, λ=1.0 | 22,298 [21,877, 22,678] | 22,700 | 192.1 | 6% |

Original: `--preset original`, 400 episodes, seed 42. Improved: `--preset improved`, continued to ε=0.05 (~19k env steps). Neither from-scratch DQN approaches the heuristic within this budget.

Paired by game, λ=0.1 beats the heuristic by +3,418 [+2,642, +3,961] and scores higher in 90% of games; it also beats the clone (+3,522), λ=0 (+1,460) and λ=1 (+2,329), all significant (paired bootstrap + Wilcoxon signed-rank). The clone alone only matches the heuristic (−104, not significant).

**Imitation-regularized fine-tuning (10k RL steps, mean validation score over 50 games, selected checkpoint):**

| Agent | Seed 42 | Seed 43 | Seed 44 | Seed 45 |
|---|---:|---:|---:|---:|
| Behaviour clone (no RL) | 20,868 | 20,720 | 21,062 | 22,314 |
| Standard DQN (λ=0) | 23,362 | 24,664 | 23,982 | 23,436 |
| Imitation-regularized, λ=0.1 | **25,644** | **25,474** | **25,072** | **25,994** |
| Imitation-regularized, λ=1.0 | 22,868 | 22,524 | 22,184 | 22,444 |

Caveats: the strong agents start from a behaviour clone, so the clone's skill is imitation; only the gain above it (+17% with λ=0.1 on the test games) is attributable to RL. Mean score hides risk: λ=0 tops out in 18% of test games versus 11% for λ=0.1, and in longer games (2000-piece cap) λ=0.1 tops out in 40% of games and only ties the heuristic. Training is not monotone, so checkpoints are selected on the validation games. An earlier from-scratch table used 100 seeded games (`--seed 0`) that overlapped the from-scratch DQN's training episodes; the held-out numbers above replace it. Full tables: [`docs/results/test_evaluation.md`](docs/results/test_evaluation.md).

Reproduce (needs the demos and clone checkpoints from `scripts/collect_heuristic_demos.py` / `scripts/run_guided_experiment.py`):

```bash
python scripts/run_guided_experiment.py --bc-only --seeds 42,43,44,45
python scripts/run_imitation_experiment.py --tag exp_imitreg --seeds 42,43,44,45 --parallel 6
python scripts/analyze_imitation_experiment.py
python scripts/run_test_evaluation.py --workers 8 \
  --agents-json scripts/test_eval_agents_score.json --best-new b_score_both   # held-out test (final reporting only)
python -m tetris_rl.visualization.results_figures      # regenerate the figures above
```

</details>

## Additional experiments

These extend the main approach above and are evaluated on the same 200 held-out test games. Details: [`docs/results/summary.md`](docs/results/summary.md).

### Masked PPO

`tetris_rl/agents/ppo_agent.py`, `tetris_rl/training/train_ppo.py`, `scripts/run_ppo_experiment.py`.

- **Actor:** the DQN's per-placement network gives one logit per legal placement, with a softmax over the legal set only.
- **Critic:** a separate V(s) network on the pre-placement state.
- **Training:** standard PPO (clipped surrogate 0.2, GAE γ=0.99 / λ=0.95, entropy bonus, 2048-step rollouts).

| PPO variant (4 training seeds) | Test mean [95% CI] | Top-out | Compared with |
|---|---:|---:|---|
| Actor initialized from the clone (300k steps) | 24,515 [23,973, 24,999] | 4% | λ=0.1 DQN: −112, not significant |
| From scratch (1M steps) | 21,093 [18,191, 24,006] | 24% | heuristic: −116, not significant |

Started from the clone, PPO ties the λ=0.1 DQN with fewer top-outs. From scratch it reaches heuristic level without demonstrations, but its budget is much larger than the from-scratch DQN's (1M vs ~19k steps) and seeds vary widely, so this is not an equal comparison.

![PPO validation curves](docs/images/ppo_val_curves.png)

*Validation score vs environment steps. Left: PPO from the clone vs the DQN λ arms. Right: PPO from scratch, 4 seeds.* Details: [`docs/results/ppo_experiment.md`](docs/results/ppo_experiment.md).

### Training on the game score

The engine pays 100 / 300 / 500 / 800 for 1 / 2 / 3 / 4 lines, but the shaped reward only weakly favors clearing several lines at once. The heuristic gets most of its lines from singles (about 109 points per line); the λ=0.1 DQN clears about as many lines but more of them together (about 132 points per line).

We changed the reward to follow the game score (`--reward-mode score`, softer height/bumpiness penalties) and added 6 after-state features (well depths, row/column transitions, Tetris-ready; `--feature-set v2`, old checkpoints still load as `v1`), then reran demos → clone → λ=0.1:

| Variant (500-piece cap) | Training seeds | Test mean | vs λ=0.1 DQN |
|---|---:|---:|---|
| λ=0.1 DQN | 4 | 24,627 | |
| Score reward only | 2 | 24,879 | +588, not significant |
| Score features only | 2 | 25,639 | +1,348, not significant |
| Score reward + features | 4 | 26,862 | +2,235, significant |

The combined variant clears about as many lines as the heuristic (192 vs 194 per game) but earns about 140 points per line. For comparison, re-tuning the heuristic's weights for score with the cross-entropy method (`scripts/tune_heuristic_cem.py`) raises it to 25,816 with no learning, so a well-tuned hand-crafted baseline remains strong; the two have not been compared head-to-head.

### Longer games and lookahead

At a 2000-piece cap, survival matters more: the λ=0.1 DQN ties the heuristic (81,283 vs 81,546) because it tops out in 40% of games, while PPO from the clone (90,568) and the score-aligned DQN (95,351) score significantly above it.

A two-move lookahead (`tetris_rl/agents/lookahead.py`) that searches every (current, next) placement pair raised the score-aligned DQN to about 32k in a preliminary test (2 seeds, first 100 test games; 17–32 ms per move vs ~1 ms without it).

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
- From-scratch DQN is still far weaker than the heuristic; the strong agents start from a behaviour clone of it.
- Imitation-regularization results use 4 seeds and 10k RL steps; longer fine-tuning (30k steps) collapsed. Next: a finer λ grid, a DQfD-style margin loss, and more stable long fine-tuning.
- Learned agents top out far more often than the heuristic in long games (2000-piece cap).
- Some additional experiments are preliminary: reward-only and features-only (2 seeds), and the lookahead (2 seeds, 100 games).
- `--resume` restores the replay buffer, so `dqn_final.pt` / `dqn_latest.pt` can be hundreds of MB; experiment checkpoints (`models/exp_*/`, `models/frozen/`) are gitignored because GitHub rejects files over 100 MB.
- The evaluation `--max-pieces` cap inflates heuristic "survival" relative to natural top-out.
