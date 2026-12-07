"""Tests for score optimization: clear breakdown, score reward, v2 features, tuned heuristic, lookahead."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tetris_rl.agents.dqn_agent import DQNAgent, improved_dqn_config
from tetris_rl.agents.heuristic_agent import HeuristicAgent
from tetris_rl.agents.lookahead import LookaheadAgent
from tetris_rl.agents.tuned_heuristic import (
    DEFAULT_HEURISTIC_WEIGHTS,
    HEURISTIC_FEATURES,
    TunedHeuristic,
    heuristic_board_features,
)
from tetris_rl.engine import LINE_SCORES, TetrisEngine
from tetris_rl.environment import TetrisEnv
from tetris_rl.evaluation.evaluate import evaluate_agent
from tetris_rl.features import (
    N_SCORE_FEATURES,
    column_transitions,
    placement_feature_batch,
    ready_rows,
    row_transitions,
    score_features,
    state_action_feature_size,
    well_depths,
)
from tetris_rl.rewards import RewardConfig, ScoreRewardConfig, reward_config_from_name, shaped_reward
from tetris_rl.training import diagnostics as dg
from tetris_rl.training.demos import DemoSet, collect_demonstrations

# ------------------------------------------------------------------ clear breakdown


def test_clear_breakdown_explains_score():
    summ, results = evaluate_agent(HeuristicAgent(seed=0), n_games=2, seed=100_000, max_pieces=120)
    for r in results:
        assert r.score == 100 * r.clears_1 + 300 * r.clears_2 + 500 * r.clears_3 + 800 * r.clears_4
        assert r.lines_cleared == r.clears_1 + 2 * r.clears_2 + 3 * r.clears_3 + 4 * r.clears_4
    assert 100.0 <= summ.points_per_line <= 200.0
    assert sum(summ.line_share) == pytest.approx(1.0)


# ------------------------------------------------------------------ score reward


def test_score_reward_is_proportional_to_engine_score():
    cfg = reward_config_from_name("score")
    assert isinstance(cfg, ScoreRewardConfig)
    for n in range(1, 5):
        assert cfg.line_clear[n - 1] == pytest.approx(LINE_SCORES[n] / 50.0)
    base = RewardConfig()
    assert cfg.height_penalty < base.height_penalty
    assert cfg.hole_penalty == base.hole_penalty and cfg.game_over_penalty == base.game_over_penalty
    # a Tetris is worth more per line than a single, by the engine's ratio
    assert (cfg.line_clear[3] / 4) / cfg.line_clear[0] == pytest.approx(2.0)
    eng = TetrisEngine(seed=0)
    empty = np.zeros((20, 10), np.int8)
    assert shaped_reward(eng, empty, empty, 4, False, cfg) == pytest.approx(16.0 + cfg.survival_reward)


# ------------------------------------------------------------------ v2 features


def test_v2_features_on_hand_made_boards():
    b = np.zeros((20, 10), np.int8)
    b[16:20, :9] = 1  # 4 rows full except column 9
    assert ready_rows(b) == 4
    f = score_features(b)
    assert f.shape == (N_SCORE_FEATURES,)
    assert f[0] == pytest.approx(4 / 20) and f[5] == 1.0
    assert row_transitions(b) == 4 * 2 + 16 * 2
    assert column_transitions(b) == 9 + 1  # 9 filled columns: top edge only; col 9: empty->floor
    b[19, 9] = 1
    assert ready_rows(b) == 3 and score_features(b)[5] == 0.0
    assert np.allclose(well_depths(np.array([3, 0, 3, 3, 3, 3, 3, 3, 3, 3])), [0, 3, 0, 0, 0, 0, 0, 0, 0, 0])
    # edge column next to a tall neighbour is a well (walls count as full height)
    assert well_depths(np.array([0, 5] + [5] * 8))[0] == 5


def test_v2_extends_v1_without_moving_it():
    eng = TetrisEngine(seed=1)
    pl = eng.enumerate_placements()
    f1 = placement_feature_batch(eng, pl)
    f2 = placement_feature_batch(eng, pl, feature_set="v2")
    assert f1.shape[1] == state_action_feature_size() == 232
    assert f2.shape[1] == state_action_feature_size(feature_set="v2") == 232 + N_SCORE_FEATURES
    assert np.array_equal(f2[:, :232], f1)
    # heuristic recovery reads the v1 block at fixed indices in both versions
    assert np.allclose(dg.heuristic_scores_from_features(f1), dg.heuristic_scores_from_features(f2))
    with pytest.raises(ValueError):
        placement_feature_batch(eng, pl, feature_set="v9")


def test_feature_set_is_stored_and_old_checkpoints_load_as_v1(tmp_path):
    a2 = DQNAgent(improved_dqn_config(device="cpu", seed=0, feature_set="v2"))
    assert a2.feature_dim == 238
    a2.save(tmp_path / "v2.pt", include_buffer=False)
    re2 = DQNAgent.from_checkpoint(tmp_path / "v2.pt")
    assert re2.feature_set == "v2" and re2.feature_dim == 238
    env = TetrisEnv(seed=3)
    env.reset(seed=3)
    assert re2.select_action(env) == a2.select_action(env, explore=False)
    # simulate an old checkpoint: config without the feature_set key
    a1 = DQNAgent(improved_dqn_config(device="cpu", seed=0))
    a1.save(tmp_path / "v1.pt", include_buffer=False)
    ck = torch.load(tmp_path / "v1.pt", weights_only=False)
    ck["config"].pop("feature_set")
    torch.save(ck, tmp_path / "old.pt")
    old = DQNAgent.from_checkpoint(tmp_path / "old.pt")
    assert old.feature_set == "v1" and old.feature_dim == 232
    old.select_action(env)


def test_v2_demos_and_bc_shapes():
    d = DemoSet(collect_demonstrations([7101], ScoreRewardConfig(), max_pieces=15, feature_set="v2"))
    assert d.d["feats"].shape[1] == 238
    t = d.transition(len(d) - 1)
    assert t.state_action.shape == (238,)
    assert t.next_state_actions.shape[1] == 238


# ------------------------------------------------------------------ tuned heuristic


def test_tuned_heuristic_default_reproduces_heuristic_agent():
    for seed in (100_000, 100_003):
        env1, env2 = TetrisEnv(seed=seed), TetrisEnv(seed=seed)
        env1.reset(seed=seed)
        env2.reset(seed=seed)
        h, t = HeuristicAgent(seed=seed), TunedHeuristic(seed=seed)
        for _ in range(80):
            if env1.engine.game_over:
                break
            a1, a2 = h.select_action(env1), t.select_action(env2)
            assert a1 == a2
            env1.step(a1)
            env2.step(a2)


def test_heuristic_board_features_fast_path_and_json(tmp_path):
    b = np.zeros((20, 10), np.int8)
    b[15:20, :9] = 1
    b[12, 4] = 1
    full = heuristic_board_features(b, 2)
    fast = heuristic_board_features(b, 2, extra=False)
    core = [0, 1, 2, 3, 10, 11]
    assert np.allclose(full[core], fast[core])
    assert full[HEURISTIC_FEATURES.index("score_gained")] == pytest.approx(3.0)
    t = TunedHeuristic.from_vector(np.arange(len(HEURISTIC_FEATURES), dtype=float))
    t.to_json(tmp_path / "w.json", note="x")
    t2 = TunedHeuristic.from_json(tmp_path / "w.json")
    assert np.allclose(t.w, t2.w)
    assert TunedHeuristic().weights == DEFAULT_HEURISTIC_WEIGHTS


# ------------------------------------------------------------------ lookahead


@pytest.mark.parametrize("kind", ["heuristic", "dqn"])
def test_lookahead_plays_legal_moves(kind):
    if kind == "heuristic":
        ag = LookaheadAgent(heuristic=TunedHeuristic(seed=0))
    else:
        ag = LookaheadAgent(dqn=DQNAgent(improved_dqn_config(device="cpu", seed=0)))
    env = TetrisEnv(seed=5)
    env.reset(seed=5)
    for _ in range(12):
        if env.engine.game_over:
            break
        a = ag.select_action(env)
        assert 0 <= a < len(env.legal_placements())
        env.step(a)


def test_lookahead_heuristic_finds_two_move_clear():
    """Board where the best single move clears nothing but a 2-move plan clears lines."""
    env = TetrisEnv(seed=0)
    env.reset(seed=0)
    eng = env.engine
    eng.board[:] = 0
    eng.board[18:20, :8] = 1  # two rows missing columns 8-9 -> an O (2x2) clears both
    from tetris_rl.engine import PieceType

    eng.current_piece = PieceType.I
    eng.next_piece = PieceType.O
    env._refresh_legal()
    ag = LookaheadAgent(heuristic=TunedHeuristic(seed=0))
    vals = ag._heuristic_value(eng)
    a = int(np.argmax(vals))
    # after the chosen I move, the O must still be able to clear the two rows
    b1, _, _ = eng.simulate_placement(env.legal_placements()[a])
    best2 = max(eng.simulate_placement(p, b1)[1] for p in eng.enumerate_placements(PieceType.O, b1))
    assert best2 == 2
