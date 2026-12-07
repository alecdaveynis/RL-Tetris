"""
Train masked PPO on placement-level Tetris.

    # from scratch
    python -m tetris_rl.training.train_ppo --seed 42 --max-steps 200000 \
        --checkpoint-dir models/exp_ppo/scratch/seed42 --log-dir results/exp_ppo/scratch/seed42
    # actor initialised from the behaviour clone
    python -m tetris_rl.training.train_ppo --seed 42 --max-steps 200000 \
        --init-actor models/exp_guided/B_bc/seed42/dqn_best.pt --critic-warmup-steps 4096 \
        --checkpoint-dir models/exp_ppo/bc/seed42 --log-dir results/exp_ppo/bc/seed42

Reward: the same shaped reward as the DQN runs (``RewardConfig()``, delta mode),
multiplied by ``--reward-scale`` (default 0.1) for optimisation only; a
positive constant scale does not change the optimal policy and keeps value
targets O(1). Episodes are capped at ``--max-pieces`` (500) like DQN training;
the cap is a truncation (bootstrapped), game over is a terminal.

Validation: greedy (argmax) play on the fixed VALIDATION_SEEDS, same protocol as
train_dqn (50 games, 500-piece cap). ``ppo_best.pt`` = best validation mean.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from tetris_rl.agents.ppo_agent import (
    PPOAgent,
    PPOConfig,
    compute_gae,
    masked_log_softmax,
    padded_logits,
)
from tetris_rl.environment import TetrisEnv
from tetris_rl.evaluation.test_eval import play_test_game
from tetris_rl.features import placement_feature_batch
from tetris_rl.rewards import RewardConfig
from tetris_rl.training.train_dqn import VALIDATION_SEEDS

# Episode seeds: 800_000 + 20_000 * ((seed - 42) mod 5) + k, i.e. five disjoint
# 20k blocks inside the 100k PPO block registered in tetris_rl/evaluation/seeds.py.
PPO_TRAIN_SEED_BASE = 800_000
PPO_SEED_STRIDE = 20_000
UPDATE_KEYS = ("pg_loss", "v_loss", "entropy", "approx_kl", "clip_frac", "imit_ce", "gn_actor", "gn_critic",
               "explained_var", "epochs_done", "kl_early_stop", "actor_updated", "adv_mean_raw", "ret_mean")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train masked PPO for placement Tetris")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=200_000, help="environment steps")
    p.add_argument("--max-wall-minutes", type=float, default=85.0, help="stop cleanly after this")
    p.add_argument("--rollout-steps", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=1e-3)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.03, help="<=0 disables KL early stopping")
    p.add_argument("--reward-scale", type=float, default=0.1)
    p.add_argument("--max-pieces", type=int, default=500)
    p.add_argument("--init-actor", type=str, default=None, help="DQN checkpoint (e.g. behaviour clone)")
    p.add_argument("--init-logit-scale", type=float, default=1.0,
                   help="with --init-actor: multiply the actor's last layer (softmax temperature 1/scale)")
    p.add_argument("--critic-warmup-steps", type=int, default=0,
                   help="env steps at the start during which only the critic is updated")
    p.add_argument("--imitation-weight", type=float, default=0.0,
                   help="weight of CE(actor softmax, heuristic choice) on demo states")
    p.add_argument("--demo-path", type=str, default=None)
    p.add_argument("--imitation-batch-size", type=int, default=64)
    p.add_argument("--eval-at-steps", type=str, default=None,
                   help="comma-separated env steps for validation (default: every --eval-every-steps)")
    p.add_argument("--eval-every-steps", type=int, default=10_000)
    p.add_argument("--eval-at-start", action="store_true")
    p.add_argument("--eval-games", type=int, default=50)
    p.add_argument("--train-seed-base", type=int, default=None)
    p.add_argument("--checkpoint-dir", type=str, default="models/ppo")
    p.add_argument("--log-dir", type=str, default="results/ppo")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--threads", type=int, default=1)
    return p.parse_args(argv)


def evaluate_policy(agent: PPOAgent, n_games: int, max_pieces: int) -> dict:
    games = [play_test_game(agent, s, max_pieces) for s in VALIDATION_SEEDS[:n_games]]
    sc = np.array([g.score for g in games], dtype=np.float64)
    ln = np.array([g.lines for g in games], dtype=np.float64)
    cl = np.array([[g.clears_1, g.clears_2, g.clears_3, g.clears_4] for g in games], dtype=np.float64)
    return {
        "mean_score": float(sc.mean()),
        "median_score": float(np.median(sc)),
        "mean_lines": float(ln.mean()),
        "mean_pieces": float(np.mean([g.pieces for g in games])),
        "top_out_rate": float(np.mean([g.topped_out for g in games])),
        "points_per_line": float(sc.sum() / ln.sum()) if ln.sum() > 0 else 0.0,
        **{f"clears_{k + 1}_per_game": float(cl[:, k].mean()) for k in range(4)},
        "n_games": len(games),
    }


class Rollout:
    """Flat on-policy storage for one PPO iteration."""

    def __init__(self) -> None:
        self.feats: list[np.ndarray] = []
        self.obs: list[np.ndarray] = []
        self.act: list[int] = []
        self.logp: list[float] = []
        self.val: list[float] = []
        self.rew: list[float] = []
        self.term: list[bool] = []
        self.end: list[bool] = []
        self.next_val: list[float] = []

    def __len__(self) -> int:
        return len(self.act)


def collect_rollout(agent: PPOAgent, state: dict, n_steps: int, args, reward_cfg: RewardConfig) -> tuple[Rollout, list[dict]]:
    """Run the current policy for ``n_steps`` env steps, continuing the episode in
    ``state`` across calls. Returns the rollout and finished-episode stats."""
    ro = Rollout()
    finished: list[dict] = []
    env: TetrisEnv = state["env"]
    obs = state["obs"]
    for t in range(n_steps):
        feats = placement_feature_batch(env.engine, env.legal_placements())
        a, lp = agent.act(feats, explore=True)
        v = agent.value(obs)
        obs2, r, terminated, _, info = env.step(a)
        terminated = bool(terminated)
        truncated = (not terminated) and env.engine.pieces_placed >= args.max_pieces
        state["ep_reward"] += float(r)
        ro.feats.append(feats)
        ro.obs.append(obs)
        ro.act.append(a)
        ro.logp.append(lp)
        ro.val.append(v)
        ro.rew.append(float(r) * args.reward_scale)
        ro.term.append(terminated)
        last = t == n_steps - 1
        ro.end.append(terminated or truncated or last)
        # V(s_{t+1}): filled from the next step's value unless the episode ended
        # here or this is the rollout's last step (then computed now).
        ro.next_val.append(0.0 if terminated else (agent.value(obs2) if (truncated or last) else np.nan))
        agent.total_steps += 1
        if terminated or truncated:
            finished.append({"score": env.engine.score, "lines": env.engine.lines_cleared_total,
                             "pieces": env.engine.pieces_placed, "terminated": terminated,
                             "reward": state["ep_reward"]})
            agent.episodes_trained += 1
            state["episode"] += 1
            if state["episode"] >= PPO_SEED_STRIDE:
                raise RuntimeError("PPO training-seed block exhausted; widen PPO_SEED_STRIDE")
            ep_seed = state["seed_base"] + state["episode"]
            env = TetrisEnv(seed=ep_seed, reward_config=reward_cfg)
            obs, _ = env.reset(seed=ep_seed)
            state["env"] = env
            state["ep_reward"] = 0.0
        else:
            obs = obs2
    state["obs"] = obs
    nv = np.asarray(ro.next_val, dtype=np.float64)
    vals = np.asarray(ro.val, dtype=np.float64)
    fill = np.isnan(nv)
    nv[fill] = vals[np.flatnonzero(fill) + 1]
    ro.next_val = nv.tolist()
    return ro, finished


def _pad(feats_list: list[np.ndarray], device) -> tuple[torch.Tensor, torch.Tensor]:
    a_max = max(f.shape[0] for f in feats_list)
    fdim = feats_list[0].shape[1]
    x = np.zeros((len(feats_list), a_max, fdim), dtype=np.float32)
    m = np.zeros((len(feats_list), a_max), dtype=bool)
    for i, f in enumerate(feats_list):
        x[i, : f.shape[0]] = f
        m[i, : f.shape[0]] = True
    return torch.as_tensor(x, device=device), torch.as_tensor(m, device=device)


def ppo_update(agent: PPOAgent, ro: Rollout, update_actor: bool, imitation=None) -> dict:
    cfg = agent.config
    dev = agent.device
    adv, ret = compute_gae(
        np.asarray(ro.rew), np.asarray(ro.val), np.asarray(ro.next_val),
        np.asarray(ro.term), np.asarray(ro.end), cfg.gamma, cfg.gae_lambda,
    )
    adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
    T = len(ro)
    act = torch.as_tensor(np.asarray(ro.act), device=dev)
    old_logp = torch.as_tensor(np.asarray(ro.logp), dtype=torch.float32, device=dev)
    adv_t = torch.as_tensor(adv_n, dtype=torch.float32, device=dev)
    ret_t = torch.as_tensor(ret, dtype=torch.float32, device=dev)
    obs_t = torch.as_tensor(np.stack(ro.obs), dtype=torch.float32, device=dev)
    stats = {k: [] for k in ("pg_loss", "v_loss", "entropy", "approx_kl", "clip_frac", "imit_ce",
                             "gn_actor", "gn_critic")}
    stop = False
    epochs_done = 0
    for _ in range(cfg.epochs):
        perm = agent.rng.permutation(T)
        for start in range(0, T, cfg.minibatch_size):
            mb = perm[start:start + cfg.minibatch_size]
            # ---- critic
            agent.critic.train()
            v = agent.critic(obs_t[mb])
            v_loss = 0.5 * ((v - ret_t[mb]) ** 2).mean()
            agent.critic_opt.zero_grad()
            (cfg.value_coef * v_loss).backward()
            gn_c = torch.nn.utils.clip_grad_norm_(agent.critic.parameters(), cfg.max_grad_norm)
            agent.critic_opt.step()
            stats["v_loss"].append(float(v_loss.item()))
            stats["gn_critic"].append(float(gn_c))
            if not update_actor:
                continue
            # ---- actor
            agent.actor.train()
            feats, mask = _pad([ro.feats[i] for i in mb], dev)
            logp_all = masked_log_softmax(padded_logits(agent.actor, feats, mask), mask)
            new_logp = logp_all.gather(1, act[mb].unsqueeze(1)).squeeze(1)
            log_ratio = new_logp - old_logp[mb]
            ratio = log_ratio.exp()
            a_mb = adv_t[mb]
            pg = -torch.min(ratio * a_mb, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a_mb).mean()
            p_all = logp_all.exp().masked_fill(~mask, 0.0)
            ent = -(p_all * logp_all.masked_fill(~mask, 0.0)).sum(dim=1).mean()
            loss = pg - cfg.entropy_coef * ent
            if imitation is not None and cfg.imitation_weight > 0:
                from tetris_rl.training.imitation import imitation_ce

                f_d, m_d, c_d = imitation.sample()
                ce, _ = imitation_ce(agent.actor, f_d, m_d, c_d, with_stats=False)
                loss = loss + cfg.imitation_weight * ce
                stats["imit_ce"].append(float(ce.item()))
            agent.actor_opt.zero_grad()
            loss.backward()
            gn_a = torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), cfg.max_grad_norm)
            agent.actor_opt.step()
            with torch.no_grad():
                approx_kl = float(((ratio - 1) - log_ratio).mean().item())
                clip_frac = float(((ratio - 1).abs() > cfg.clip).float().mean().item())
            stats["pg_loss"].append(float(pg.item()))
            stats["entropy"].append(float(ent.item()))
            stats["approx_kl"].append(approx_kl)
            stats["clip_frac"].append(clip_frac)
            stats["gn_actor"].append(float(gn_a))
            if cfg.target_kl and approx_kl > 1.5 * cfg.target_kl:
                stop = True
                break
        epochs_done += 1
        if stop:
            break
    agent.updates += 1
    var_ret = float(np.var(ret))
    out = {k: (float(np.mean(v)) if v else float("nan")) for k, v in stats.items()}
    out["explained_var"] = float(1 - np.var(ret - np.asarray(ro.val)) / var_ret) if var_ret > 1e-12 else float("nan")
    out["epochs_done"] = epochs_done
    out["kl_early_stop"] = int(stop)
    out["actor_updated"] = int(update_actor)
    out["adv_mean_raw"] = float(adv.mean())
    out["ret_mean"] = float(ret.mean())
    return out


def train(args: argparse.Namespace) -> Path:
    torch.set_num_threads(max(1, args.threads))
    ck_dir, lg_dir = Path(args.checkpoint_dir), Path(args.log_dir)
    ck_dir.mkdir(parents=True, exist_ok=True)
    lg_dir.mkdir(parents=True, exist_ok=True)
    cfg = PPOConfig(
        gamma=args.gamma, gae_lambda=args.gae_lambda, clip=args.clip, actor_lr=args.actor_lr,
        critic_lr=args.critic_lr, entropy_coef=args.entropy_coef, value_coef=args.value_coef,
        epochs=args.epochs, minibatch_size=args.minibatch_size, rollout_steps=args.rollout_steps,
        max_grad_norm=args.max_grad_norm, target_kl=(args.target_kl if args.target_kl > 0 else None),
        imitation_weight=args.imitation_weight, imitation_batch_size=args.imitation_batch_size,
        device=args.device, seed=args.seed,
    )
    agent = PPOAgent(cfg)
    if args.init_actor:
        agent.load_actor_from_dqn(args.init_actor, logit_scale=args.init_logit_scale)
        print(f"actor initialised from {args.init_actor} (logit scale {args.init_logit_scale})")
    imitation = None
    if args.imitation_weight > 0:
        if not args.demo_path:
            raise SystemExit("--imitation-weight needs --demo-path")
        from tetris_rl.training.demos import DemoSet
        from tetris_rl.training.imitation import ImitationRegularizer

        imitation = ImitationRegularizer(DemoSet.load(args.demo_path), args.imitation_weight,
                                         batch_size=args.imitation_batch_size, seed=args.seed + 4242,
                                         device=args.device)
    reward_cfg = RewardConfig()
    seed_base = (args.train_seed_base if args.train_seed_base is not None
                 else PPO_TRAIN_SEED_BASE + PPO_SEED_STRIDE * ((args.seed - 42) % 5))
    meta = {**vars(args), "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
            "reward_config": reward_cfg.__dict__, "train_seed_base_resolved": seed_base,
            "validation_seeds": [VALIDATION_SEEDS[0], VALIDATION_SEEDS[args.eval_games - 1]]}
    (lg_dir / "run_config.json").write_text(json.dumps(meta, indent=2, default=str))

    sched = (sorted({int(s) for s in args.eval_at_steps.split(",") if s.strip()}) if args.eval_at_steps
             else list(range(args.eval_every_steps, args.max_steps + 1, args.eval_every_steps)))
    if args.max_steps not in sched:
        sched.append(args.max_steps)
    sched = sorted(set(s for s in sched if s <= args.max_steps))

    eval_f = (lg_dir / "eval_metrics.csv").open("w", newline="")
    train_f = (lg_dir / "train_metrics.csv").open("w", newline="")
    eval_w = train_w = None
    t0 = time.time()
    eval_s = 0.0
    best = -float("inf")
    win_eps: list[dict] = []
    last_upd: dict = {k: float("nan") for k in UPDATE_KEYS}

    def do_eval() -> None:
        nonlocal eval_w, best, eval_s, win_eps
        te = time.time()
        m = evaluate_policy(agent, args.eval_games, args.max_pieces)
        dt = time.time() - te
        eval_s += dt
        row = {"env_steps": agent.total_steps, "episodes": agent.episodes_trained, "updates": agent.updates,
               "elapsed_s": time.time() - t0, "eval_s": dt, **m,
               "train_ep_score": float(np.mean([e["score"] for e in win_eps])) if win_eps else float("nan"),
               "train_ep_pieces": float(np.mean([e["pieces"] for e in win_eps])) if win_eps else float("nan"),
               "train_ep_topout": float(np.mean([e["terminated"] for e in win_eps])) if win_eps else float("nan"),
               **{f"last_{k}": v for k, v in last_upd.items()}}
        if eval_w is None:
            eval_w = csv.DictWriter(eval_f, fieldnames=list(row))
            eval_w.writeheader()
        eval_w.writerow(row)
        eval_f.flush()
        print(f"  [val@{agent.total_steps}] mean={m['mean_score']:.0f} med={m['median_score']:.0f} "
              f"lines={m['mean_lines']:.1f} pieces={m['mean_pieces']:.0f} top_out={m['top_out_rate']:.2f} "
              f"pts/line={m['points_per_line']:.1f} | train(stoch) score={row['train_ep_score']:.0f} "
              f"pieces={row['train_ep_pieces']:.0f} ent={last_upd.get('entropy', float('nan')):.3f} "
              f"ev={last_upd.get('explained_var', float('nan')):.2f} (eval {dt:.0f}s, {time.time() - t0:.0f}s)",
              flush=True)
        win_eps = []
        agent.save(ck_dir / f"ppo_step{agent.total_steps}.pt")
        if m["mean_score"] >= best:
            best = m["mean_score"]
            agent.best_eval_score = best
            agent.save(ck_dir / "ppo_best.pt")

    if args.eval_at_start:
        do_eval()
    env = TetrisEnv(seed=seed_base, reward_config=reward_cfg)
    obs, _ = env.reset(seed=seed_base)
    state = {"env": env, "obs": obs, "episode": 0, "seed_base": seed_base, "ep_reward": 0.0}
    stopped_on_time = False
    while agent.total_steps < args.max_steps:
        next_stop = min([s for s in sched if s > agent.total_steps] + [args.max_steps])
        n = min(args.rollout_steps, next_stop - agent.total_steps)
        ro, fin = collect_rollout(agent, state, n, args, reward_cfg)
        win_eps.extend(fin)
        upd_actor = agent.total_steps > args.critic_warmup_steps
        last_upd = ppo_update(agent, ro, update_actor=upd_actor, imitation=imitation)
        row = {"env_steps": agent.total_steps, "updates": agent.updates, "elapsed_s": time.time() - t0,
               "n_steps": n, "episodes_finished": len(fin),
               "ep_score": float(np.mean([e["score"] for e in fin])) if fin else float("nan"),
               "ep_pieces": float(np.mean([e["pieces"] for e in fin])) if fin else float("nan"),
               **last_upd}
        if train_w is None:
            train_w = csv.DictWriter(train_f, fieldnames=list(row))
            train_w.writeheader()
        train_w.writerow(row)
        train_f.flush()
        if agent.total_steps in sched:
            do_eval()
        if (time.time() - t0) / 60 > args.max_wall_minutes:
            print(f"wall-clock limit {args.max_wall_minutes} min reached at {agent.total_steps} steps", flush=True)
            stopped_on_time = True
            if agent.total_steps not in sched:
                do_eval()
            break
    agent.save(ck_dir / "ppo_final.pt")
    eval_f.close()
    train_f.close()
    summary = {"seed": args.seed, "env_steps": agent.total_steps, "episodes": agent.episodes_trained,
               "updates": agent.updates, "best_eval_score": best, "elapsed_s": time.time() - t0,
               "eval_s": eval_s, "train_s": time.time() - t0 - eval_s, "stopped_on_time": stopped_on_time,
               "init_actor": args.init_actor, "imitation_weight": args.imitation_weight}
    (lg_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print("run_summary:", json.dumps(summary), flush=True)
    return ck_dir / "ppo_final.pt"


def main(argv: Optional[list[str]] = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
