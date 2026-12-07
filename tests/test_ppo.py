"""Tests for masked PPO (tetris_rl/agents/ppo_agent.py, tetris_rl/training/train_ppo.py)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from tetris_rl.agents.dqn_agent import DQNAgent, improved_dqn_config
from tetris_rl.agents.ppo_agent import (
    PPOAgent,
    PPOConfig,
    compute_gae,
    masked_log_softmax,
    padded_logits,
)
from tetris_rl.environment import TetrisEnv
from tetris_rl.features import observation_size, placement_feature_batch, state_action_feature_size
from tetris_rl.training import train_ppo


def _env_feats(seed=0, n_moves=5):
    env = TetrisEnv(seed=seed)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(n_moves):
        env.step(int(rng.integers(0, len(env.legal_placements()))))
    return env, placement_feature_batch(env.engine, env.legal_placements())


def test_policy_is_distribution_over_legal_moves():
    agent = PPOAgent(PPOConfig(seed=0))
    for seed in range(5):
        env, feats = _env_feats(seed)
        p = agent.policy(feats)
        assert p.shape == (len(env.legal_placements()),)
        assert np.all(p > 0)
        assert p.sum() == pytest.approx(1.0, abs=1e-9)
        a, lp = agent.act(feats, explore=True)
        assert 0 <= a < len(p)
        assert lp == pytest.approx(np.log(p[a]), abs=1e-5)
        a_greedy, _ = agent.act(feats, explore=False)
        assert a_greedy == int(np.argmax(p))


def test_masked_log_softmax_sums_to_one_and_ignores_padding():
    agent = PPOAgent(PPOConfig(seed=1))
    blocks = [_env_feats(s)[1] for s in range(4)]
    a_max = max(b.shape[0] for b in blocks)
    x = torch.zeros(len(blocks), a_max, state_action_feature_size())
    m = torch.zeros(len(blocks), a_max, dtype=torch.bool)
    for i, b in enumerate(blocks):
        x[i, : len(b)] = torch.as_tensor(b)
        m[i, : len(b)] = True
    logits = padded_logits(agent.actor, x, m)
    assert logits.shape == (len(blocks), a_max)
    lp = masked_log_softmax(logits, m)
    probs = lp.exp().masked_fill(~m, 0.0)
    assert torch.allclose(probs.sum(dim=1), torch.ones(len(blocks)), atol=1e-6)
    assert float(lp.exp()[~m].sum()) == 0.0
    # padded rows must not change the legal-row distribution
    for i, b in enumerate(blocks):
        ref = agent.policy(b)
        assert np.allclose(probs[i, : len(b)].detach().numpy(), ref, atol=1e-5)
    # garbage in padding slots changes nothing
    x2 = x.clone()
    x2[~m] = 123.0
    assert torch.allclose(masked_log_softmax(padded_logits(agent.actor, x2, m), m), lp)


def test_value_shape():
    agent = PPOAgent(PPOConfig(seed=2))
    env = TetrisEnv(seed=3)
    obs, _ = env.reset(seed=3)
    assert obs.shape == (observation_size(),)
    v = agent.value(obs)
    assert isinstance(v, float)
    assert np.allclose(agent.observation(env), obs)


def test_gae_toy_case_matches_hand_computation():
    gamma, lam = 0.9, 0.8
    r = np.array([1.0, 0.0, 2.0])
    v = np.array([0.5, 0.4, 0.3])
    nv = np.array([0.4, 0.3, 99.0])  # last step terminal -> next value ignored
    term = np.array([False, False, True])
    end = np.array([False, False, True])
    adv, ret = compute_gae(r, v, nv, term, end, gamma, lam)
    d2 = 2.0 - 0.3
    d1 = 0.0 + gamma * 0.3 - 0.4
    d0 = 1.0 + gamma * 0.4 - 0.5
    a2 = d2
    a1 = d1 + gamma * lam * a2
    a0 = d0 + gamma * lam * a1
    assert np.allclose(adv, [a0, a1, a2])
    assert np.allclose(ret, adv + v)


def test_gae_truncation_bootstraps_but_cuts_trace():
    gamma, lam = 0.99, 0.95
    r = np.array([1.0, 1.0, 1.0, 1.0])
    v = np.array([2.0, 2.0, 5.0, 5.0])
    nv = np.array([2.0, 7.0, 5.0, 6.0])
    term = np.array([False, False, False, False])
    end = np.array([False, True, False, True])  # truncation after step 1, rollout boundary after 3
    adv, _ = compute_gae(r, v, nv, term, end, gamma, lam)
    d = r + gamma * nv - v
    assert adv[1] == pytest.approx(d[1])            # bootstraps from V(s_2)=7, no trace from step 2
    assert adv[0] == pytest.approx(d[0] + gamma * lam * adv[1])
    assert adv[3] == pytest.approx(d[3])
    assert adv[2] == pytest.approx(d[2] + gamma * lam * adv[3])
    # terminal: no bootstrap at all
    adv_t, _ = compute_gae(r[:1], v[:1], np.array([100.0]), np.array([True]), np.array([True]), gamma, lam)
    assert adv_t[0] == pytest.approx(1.0 - 2.0)


def test_checkpoint_round_trip(tmp_path):
    agent = PPOAgent(PPOConfig(seed=4, entropy_coef=0.003, actor_lr=1e-4))
    agent.total_steps = 1234
    env, feats = _env_feats(5)
    obs = agent.observation(env)
    path = tmp_path / "ppo.pt"
    agent.save(path)
    loaded = PPOAgent.from_checkpoint(path)
    assert np.allclose(loaded.logits(feats), agent.logits(feats))
    assert loaded.value(obs) == pytest.approx(agent.value(obs))
    assert loaded.total_steps == 1234
    assert loaded.config.entropy_coef == 0.003 and loaded.config.actor_lr == 1e-4
    assert loaded.select_action(env, explore=False) == agent.select_action(env, explore=False)


def test_actor_init_from_dqn_clone_reproduces_q_ranking(tmp_path):
    dqn = DQNAgent(improved_dqn_config(device="cpu", seed=7))
    path = tmp_path / "dqn.pt"
    dqn.save(path, include_buffer=False)
    agent = PPOAgent(PPOConfig(seed=0))
    agent.load_actor_from_dqn(path)
    env, feats = _env_feats(6)
    assert np.allclose(agent.logits(feats), dqn.q_values(feats), atol=1e-6)
    assert agent.select_action(env) == dqn.select_action(env, explore=False)
    sharp = PPOAgent(PPOConfig(seed=0))
    sharp.load_actor_from_dqn(path, logit_scale=4.0)
    assert np.allclose(sharp.logits(feats), 4.0 * dqn.q_values(feats), atol=1e-5)
    assert sharp.select_action(env) == agent.select_action(env)


def test_short_training_run_writes_outputs(tmp_path):
    ck, lg = tmp_path / "ck", tmp_path / "lg"
    args = train_ppo.parse_args([
        "--seed", "0", "--max-steps", "300", "--rollout-steps", "128", "--minibatch-size", "64",
        "--epochs", "2", "--eval-at-steps", "256,300", "--eval-games", "2", "--max-pieces", "40",
        "--checkpoint-dir", str(ck), "--log-dir", str(lg), "--eval-at-start",
    ])
    train_ppo.train(args)
    summary = json.loads((lg / "run_summary.json").read_text())
    assert summary["env_steps"] == 300
    assert (ck / "ppo_best.pt").exists() and (ck / "ppo_final.pt").exists()
    assert (ck / "ppo_step256.pt").exists()
    rows = (lg / "eval_metrics.csv").read_text().strip().splitlines()
    assert len(rows) == 1 + 3  # header + step 0, 256, 300
    loaded = PPOAgent.from_checkpoint(ck / "ppo_final.pt")
    assert loaded.total_steps == 300


def test_rollout_continues_episode_and_fills_next_values():
    agent = PPOAgent(PPOConfig(seed=0))
    args = train_ppo.parse_args(["--max-pieces", "30"])
    from tetris_rl.rewards import RewardConfig

    env = TetrisEnv(seed=11)
    obs, _ = env.reset(seed=11)
    state = {"env": env, "obs": obs, "episode": 0, "seed_base": 11, "ep_reward": 0.0}
    ro, fin = train_ppo.collect_rollout(agent, state, 100, args, RewardConfig())
    assert len(ro) == 100
    nv = np.asarray(ro.next_val)
    assert not np.isnan(nv).any()
    assert ro.end[-1]  # rollout boundary cuts GAE
    for t in range(99):
        if not ro.end[t]:
            assert nv[t] == pytest.approx(ro.val[t + 1])
        if ro.term[t]:
            assert nv[t] == 0.0
    for e in fin:
        assert e["pieces"] <= 30


def test_pygame_app_ppo_mode_headless(tmp_path):
    """--mode ppo loads a PPO checkpoint and plays greedily (no display needed for ai_step)."""
    from tetris_rl.ui.pygame_app import GameApp, parse_args

    path = tmp_path / "ppo.pt"
    PPOAgent(PPOConfig(seed=0)).save(path)
    args = parse_args(["--mode", "ppo", "--ppo-model", str(path)])
    app = GameApp(mode=args.mode, model_path=args.model, ppo_model_path=args.ppo_model, seed=3)
    assert app.ppo is not None and app.current_agent_label() == "Trained PPO"
    for _ in range(5):
        app.ai_step()
    assert app.engine.pieces_placed == 5 or app.engine.game_over
