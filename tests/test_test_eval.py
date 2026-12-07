"""Tests for the held-out test-evaluation harness (seeds registry + statistics)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from tetris_rl.agents.heuristic_agent import HeuristicAgent
from tetris_rl.evaluation import seeds as S
from tetris_rl.evaluation.test_eval import (
    TestGame,
    bootstrap_ci,
    paired_comparison,
    play_test_game,
    read_games_csv,
    score_matrix,
    summarize_games,
    two_level_bootstrap_ci,
    wilcoxon_signed_rank,
    write_games_csv,
)

ROOT = Path(__file__).resolve().parents[1]


def test_test_seeds_are_disjoint_from_every_other_range():
    assert len(S.TEST_SEEDS) == 200
    S.assert_test_seeds_disjoint(S.TEST_SEEDS)
    S.assert_train_ranges_disjoint()
    from tetris_rl.training.demos import DEMO_TRAIN_SEEDS, DEMO_VAL_SEEDS
    from tetris_rl.training.train_dqn import VALIDATION_SEEDS

    t = set(S.TEST_SEEDS)
    for other in (VALIDATION_SEEDS, DEMO_TRAIN_SEEDS, DEMO_VAL_SEEDS, S.TUNING_SEEDS, range(100)):
        assert not t & set(other)
    with pytest.raises(AssertionError):
        S.assert_test_seeds_disjoint([100_000])  # a validation seed


def test_experiment_train_seed_bases_are_registered():
    spec = importlib.util.spec_from_file_location("imit", ROOT / "scripts" / "run_imitation_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for seed, base in mod.TRAIN_SEED_BASE.items():
        assert S.TRAIN_SEED_BASES[f"imitreg_seed{seed}"] == base
    from tetris_rl.training import train_ppo

    lo = S.TRAIN_SEED_BASES["ppo"]
    assert train_ppo.PPO_TRAIN_SEED_BASE == lo
    assert lo + 5 * train_ppo.PPO_SEED_STRIDE <= lo + S.TRAIN_SEED_SPAN


def test_play_test_game_records_consistent_breakdown():
    g = play_test_game(HeuristicAgent(seed=1), 1_000_000, 150, agent_name="h")
    assert g.pieces == 150 and g.topped_out == 0
    assert g.score == 100 * g.clears_1 + 300 * g.clears_2 + 500 * g.clears_3 + 800 * g.clears_4
    assert g.lines == g.clears_1 + 2 * g.clears_2 + 3 * g.clears_3 + 4 * g.clears_4
    g2 = play_test_game(HeuristicAgent(seed=1), 1_000_000, 150, agent_name="h")
    assert g2.score == g.score  # deterministic given the per-game seed


def test_csv_round_trip(tmp_path):
    g = TestGame("a", 42, 500, 7, 1000, 10, 100, 1, 10, 0, 0, 0, 0.5)
    write_games_csv(tmp_path / "g.csv", [g, g])
    assert read_games_csv(tmp_path / "g.csv") == [g, g]


def test_bootstrap_ci_covers_mean_and_shrinks_with_n():
    rng = np.random.default_rng(0)
    x = rng.normal(10, 2, 400)
    lo, hi = bootstrap_ci(x, n_boot=2000)
    assert lo < x.mean() < hi
    lo2, hi2 = bootstrap_ci(x[:50], n_boot=2000)
    assert (hi2 - lo2) > (hi - lo)


def test_wilcoxon_matches_scipy_and_detects_shift():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(1)
    d = rng.normal(0.5, 1.0, 120).round(1)
    w, p = wilcoxon_signed_rank(d)
    ref = scipy_stats.wilcoxon(d[d != 0], zero_method="wilcox")
    assert p == pytest.approx(ref.pvalue)
    assert p < 0.01
    assert wilcoxon_signed_rank(np.zeros(10))[1] == 1.0


def test_paired_comparison_single_and_multi_seed():
    rng = np.random.default_rng(2)
    base = rng.normal(20_000, 1500, 200)
    a = base + 1000 + rng.normal(0, 300, 200)  # paired: per-game noise is shared
    res = paired_comparison(a[None], base[None], n_boot=2000)
    assert res["mean_diff"] == pytest.approx(np.mean(a - base))
    assert res["ci"][0] > 0 and res["wilcoxon_p"] < 1e-6
    assert res["ci_method"].startswith("paired bootstrap")
    # multi-seed A vs single B: two-level bootstrap, wider CI when seeds disagree
    mat = np.stack([base + 1000, base + 1000, base - 500, base + 2500])
    res2 = paired_comparison(mat, base[None], n_boot=2000)
    assert res2["k_a"] == 4 and "two-level" in res2["ci_method"]
    assert res2["mean_diff"] == pytest.approx(1000.0)
    assert (res2["ci"][1] - res2["ci"][0]) > 1000  # training-seed spread enters the CI


def test_two_level_ci_wider_than_game_level_when_seeds_differ():
    rng = np.random.default_rng(3)
    g = rng.normal(0, 1, 300)
    mat = np.stack([g + 0, g + 3, g - 3, g + 1])
    lo, hi = two_level_bootstrap_ci(mat, n_boot=2000)
    glo, ghi = bootstrap_ci(mat.mean(axis=0), n_boot=2000)
    assert (hi - lo) > 3 * (ghi - glo)


def test_summarize_and_score_matrix():
    games = [TestGame("x", t, 500, s, 100 * (s + t), s + t, 500, 0, s + t, 0, 0, 0, 1.0)
             for t in (42, 43) for s in (1, 2, 3)]
    st = summarize_games(games, n_boot=200)
    assert st["points_per_line"] == pytest.approx(100.0)
    assert st["line_share"][0] == pytest.approx(1.0)
    tss, mat = score_matrix(games, [1, 2, 3])
    assert tss == [42, 43] and mat.shape == (2, 3)
    assert mat[1, 0] == 100 * 44


def _load_runner():
    import sys

    spec = importlib.util.spec_from_file_location("rte", ROOT / "scripts" / "run_test_evaluation.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rte"] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


def test_comparisons_pair_training_seeds_only_when_appropriate():
    rte = _load_runner()
    rng = np.random.default_rng(4)
    g = rng.normal(20_000, 1000, 50)
    base = np.stack([g + 100 * k for k in range(4)])  # seeds 42..45
    summary = {500: {
        "base": {"matrix": base, "seeds": [42, 43, 44, 45], "n_games": 50},
        "derived": {"matrix": base[:1, :20] + 500, "seeds": [42], "n_games": 20},  # 1 seed, 20-game prefix
        "single": {"matrix": g[None] - 1000, "seeds": [42], "n_games": 50},       # unrelated single model
    }}
    out = rte.make_comparisons(summary, [("derived", "base", True), ("base", "single")], n_boot=200)[500]
    d, s = out
    # explicit pair: restricted to the shared seed 42 and the common 20-game prefix -> exact +500
    assert d["train_seeds"] == [42] and d["n_games"] == 20 and d["mean_diff"] == pytest.approx(500.0)
    # default pair with a single unrelated model: all 4 seeds of 'base' are kept (two-level CI)
    assert s["k_a"] == 4 and s["mean_diff"] == pytest.approx(base.mean() - (g.mean() - 1000))
