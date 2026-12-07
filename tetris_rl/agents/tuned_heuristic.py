"""
Linear board heuristic over a named feature vector (weights tunable, e.g. by CEM).

``TunedHeuristic`` generalises the 4-feature ``HeuristicAgent`` to the
score-oriented features of feature set v2, plus a score term. With the default
weights it reproduces ``HeuristicAgent`` exactly (same scores, same tie-break
RNG usage), so it can serve both as the original teacher and as the CEM-tuned
teacher (scripts/tune_heuristic_cem.py).

    value(placement) = Σ_k w_k · f_k(board after placement, lines, score_gained)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from tetris_rl.engine import LINE_SCORES
from tetris_rl.features import board_metrics, column_transitions, ready_rows, row_transitions, well_depths

# Order matters (CEM parameter vector). Units are raw counts (no normalisation),
# matching the original heuristic's units for the first four.
HEURISTIC_FEATURES: tuple[str, ...] = (
    "lines",            # lines cleared by the placement (0..4)
    "aggregate_height",
    "holes",
    "bumpiness",
    "max_well_depth",
    "sum_well_depth",
    "row_transitions",
    "col_transitions",
    "ready_rows",       # 0..4: lines a vertical I would clear now
    "tetris_ready",     # 0/1
    "score_gained",     # engine score of the placement / 100 (1, 3, 5, 8)
    "max_height",
)
DEFAULT_HEURISTIC_WEIGHTS: dict[str, float] = {
    "lines": 0.76, "aggregate_height": -0.51, "holes": -0.36, "bumpiness": -0.18,
}


_EXTRA = ("max_well_depth", "sum_well_depth", "row_transitions", "col_transitions", "ready_rows", "tetris_ready")


def heuristic_board_features(board: np.ndarray, lines: int, extra: bool = True) -> np.ndarray:
    """Raw feature vector (len(HEURISTIC_FEATURES)) of a resulting board.
    ``extra=False`` leaves the well/transition/ready entries at 0 (fast path)."""
    m = board_metrics(board)
    if not extra:
        return np.array([lines, m["aggregate_height"], m["holes"], m["bumpiness"], 0, 0, 0, 0, 0, 0,
                         LINE_SCORES.get(int(lines), 0) / 100.0, m["max_height"]], dtype=np.float64)
    wells = well_depths(m["heights"])
    rr = ready_rows(board)
    return np.array([
        lines,
        m["aggregate_height"],
        m["holes"],
        m["bumpiness"],
        wells.max(),
        wells.sum(),
        row_transitions(board),
        column_transitions(board),
        rr,
        float(rr >= 4),
        LINE_SCORES.get(int(lines), 0) / 100.0,
        m["max_height"],
    ], dtype=np.float64)


@dataclass
class TunedHeuristic:
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_HEURISTIC_WEIGHTS))
    seed: Optional[int] = None
    label: str = "heuristic"

    def __post_init__(self) -> None:
        unknown = set(self.weights) - set(HEURISTIC_FEATURES)
        if unknown:
            raise ValueError(f"unknown heuristic features: {sorted(unknown)}")
        self.w = np.array([float(self.weights.get(k, 0.0)) for k in HEURISTIC_FEATURES])
        self.need_extra = any(float(self.weights.get(k, 0.0)) != 0.0 for k in _EXTRA)
        self.rng = np.random.default_rng(self.seed)

    @classmethod
    def from_vector(cls, vec: Sequence[float], **kw) -> "TunedHeuristic":
        return cls(weights={k: float(v) for k, v in zip(HEURISTIC_FEATURES, vec)}, **kw)

    @classmethod
    def from_json(cls, path: str | Path, **kw) -> "TunedHeuristic":
        d = json.loads(Path(path).read_text())
        return cls(weights=d["weights"] if "weights" in d else d, **kw)

    def to_json(self, path: str | Path, **extra) -> None:
        Path(path).write_text(json.dumps({"weights": self.weights, **extra}, indent=2))

    def name(self) -> str:
        return self.label

    def board_value(self, board: np.ndarray, lines: int) -> float:
        return float(self.w @ heuristic_board_features(board, lines, extra=self.need_extra))

    def placement_values(self, engine, placements) -> np.ndarray:
        vals = np.empty(len(placements))
        for i, p in enumerate(placements):
            nb, lines, _ = engine.simulate_placement(p)
            vals[i] = self.board_value(nb, lines)
        return vals

    def select_action(self, env, explore: bool = False) -> int:
        placements = env.legal_placements()
        if not placements:
            raise RuntimeError("No legal actions")
        vals = self.placement_values(env.engine, placements)
        cands = np.flatnonzero(np.isclose(vals, vals.max()))
        return int(self.rng.choice(cands))

    def choose_from_env(self, env, feats, rng) -> int:
        """Demo-collection hook (training/demos.collect_demonstrations ``chooser``)."""
        vals = self.placement_values(env.engine, env.legal_placements())
        return int(rng.choice(np.flatnonzero(np.isclose(vals, vals.max()))))


__all__ = ["DEFAULT_HEURISTIC_WEIGHTS", "HEURISTIC_FEATURES", "TunedHeuristic", "heuristic_board_features"]
