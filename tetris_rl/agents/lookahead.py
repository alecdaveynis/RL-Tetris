"""
Two-move lookahead: inference-time search over every (current, next)
placement pair using the known preview piece. No training.

Heuristic leaf (``LookaheadAgent(heuristic=...)``):
    V(a1) = max_{a2} [ w · f(board after a1, a2) with lines/score summed over both moves ]
i.e. the standard 2-ply version of a linear heuristic.

DQN leaf (``LookaheadAgent(dqn=...)``): one Bellman expansion of the agent's own Q:
    V(a1) = r(s, a1) + γ · max_{a2} Q̄(s1, a2),    Q̄(s1, a2) = mean_k Q(φ(s1, a2; preview = k))
where s1 is the board after a1 with the known next piece now current; the piece
after it is unknown, so Q is averaged over the 7 possible preview one-hots
(the 7-bag state is not used). r is the shaped training reward of the model
(delta or score mode) and a move that ends the game gets the terminal reward.
If every a1 ends the game the agent falls back to its one-step choice.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from tetris_rl.engine import LINE_SCORES, TetrisEngine
from tetris_rl.features import board_metrics, state_action_features
from tetris_rl.rewards import RewardConfig, reward_config_from_name, shaped_reward

_NEXT_ONEHOT = slice(207, 214)  # board (200) + current piece one-hot (7) -> preview one-hot


class LookaheadAgent:
    def __init__(self, dqn=None, heuristic=None, reward_config: Optional[RewardConfig] = None,
                 gamma: Optional[float] = None, label: str = "lookahead") -> None:
        if (dqn is None) == (heuristic is None):
            raise ValueError("give exactly one of dqn / heuristic")
        self.dqn = dqn
        self.heuristic = heuristic
        self.reward_config = reward_config or RewardConfig()
        self.gamma = gamma if gamma is not None else (dqn.config.gamma if dqn is not None else 1.0)
        self.label = label
        self.rng = np.random.default_rng(0)

    def name(self) -> str:
        return self.label

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _children(engine: TetrisEngine, board: np.ndarray, piece):
        return engine.enumerate_placements(piece, board)

    def _heuristic_value(self, engine: TetrisEngine) -> np.ndarray:
        h = self.heuristic
        from tetris_rl.agents.tuned_heuristic import heuristic_board_features

        p1s = engine.enumerate_placements()
        vals = np.full(len(p1s), -np.inf)
        for i, p1 in enumerate(p1s):
            b1, l1, _ = engine.simulate_placement(p1)
            p2s = engine.enumerate_placements(engine.next_piece, b1)
            best = -np.inf
            for p2 in p2s:
                b2, l2, _ = engine.simulate_placement(p2, b1)
                f = heuristic_board_features(b2, l2, extra=h.need_extra)
                # path totals for the move-level terms: lines and score of BOTH moves
                f[0] = l1 + l2
                f[10] = (LINE_SCORES.get(l1, 0) + LINE_SCORES.get(l2, 0)) / 100.0
                best = max(best, float(h.w @ f))
            vals[i] = best
        return vals

    @torch.no_grad()
    def _dqn_value(self, engine: TetrisEngine) -> np.ndarray:
        agent = self.dqn
        fs = getattr(agent, "feature_set", "v1")
        p1s = engine.enumerate_placements()
        before = board_metrics(engine.board)
        r1 = np.empty(len(p1s))
        rows: list[np.ndarray] = []
        owner: list[int] = []
        for i, p1 in enumerate(p1s):
            b1, l1, _ = engine.simulate_placement(p1)
            p2s = engine.enumerate_placements(engine.next_piece, b1)
            r1[i] = shaped_reward(engine, engine.board, b1, l1, game_over=not p2s, config=self.reward_config)
            if not p2s:
                continue
            m1 = board_metrics(b1)
            for p2 in p2s:
                rows.append(state_action_features(engine, p2, b1, m1, fs))
                owner.append(i)
        vals = r1.copy()  # terminal moves: just the (game-over) reward
        if rows:
            x = np.stack(rows).astype(np.float32)
            n = len(x)
            xk = np.repeat(x[None], 7, axis=0)  # (7, n, F)
            xk[:, :, _NEXT_ONEHOT] = 0.0
            xk[np.arange(7), :, 207 + np.arange(7)] = 1.0
            q = agent.q_values(xk.reshape(7 * n, -1), agent.online).reshape(7, n).mean(axis=0)
            owner_a = np.asarray(owner)
            best = np.full(len(p1s), -np.inf)
            np.maximum.at(best, owner_a, q)
            has = np.isfinite(best)
            vals[has] = r1[has] + self.gamma * best[has]
        return vals

    # ------------------------------------------------------------------ act

    def select_action(self, env, explore: bool = False) -> int:
        engine = env.engine
        n = len(env.legal_placements())
        if n == 0:
            raise RuntimeError("No legal actions")
        vals = self._dqn_value(engine) if self.dqn is not None else self._heuristic_value(engine)
        if not np.isfinite(vals).any():
            # (heuristic leaf) every move ends the game: fall back to the one-step policy
            base = self.dqn if self.dqn is not None else self.heuristic
            return base.select_action(env, explore=False)
        cands = np.flatnonzero(np.isclose(vals, np.max(vals)))
        return int(cands[0]) if self.dqn is not None else int(self.rng.choice(cands))


def make_agent(kind: str, path: Optional[str]):
    """Factory used by evaluation scripts. Kinds:
    tuned-heuristic:<weights.json>, lookahead-heuristic[:<weights.json>],
    lookahead-dqn:<ckpt>[@<reward-mode>]. Returns None for unknown kinds."""
    from tetris_rl.agents.dqn_agent import DQNAgent
    from tetris_rl.agents.tuned_heuristic import TunedHeuristic

    if kind == "tuned-heuristic":
        return TunedHeuristic.from_json(path, seed=0, label="tuned-heuristic")
    if kind == "lookahead-heuristic":
        h = TunedHeuristic.from_json(path, seed=0) if path else TunedHeuristic(seed=0)
        return LookaheadAgent(heuristic=h, label="lookahead-heuristic")
    if kind == "lookahead-dqn":
        ckpt, _, mode = path.partition("@")
        agent = DQNAgent.from_checkpoint(ckpt, device="cpu", explore=False)
        return LookaheadAgent(dqn=agent, reward_config=reward_config_from_name(mode or "delta"),
                              label="lookahead-dqn")
    return None


__all__ = ["LookaheadAgent", "make_agent"]
