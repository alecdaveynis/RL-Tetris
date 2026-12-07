"""
Board and state-action feature extraction for Tetris-RL.

Features are computed from information available at decision time only:
board occupancy, current piece, next (preview) piece, and derived metrics.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from tetris_rl.engine import BOARD_HEIGHT, BOARD_WIDTH, PieceType, Placement, TetrisEngine


def count_holes(board: np.ndarray) -> int:
    """Empty cells with at least one filled cell above them in the same column."""
    filled = board != 0
    covered = np.logical_or.accumulate(filled, axis=0)
    return int(np.count_nonzero(covered & ~filled))


def bumpiness(heights: np.ndarray) -> int:
    """Sum of absolute differences between adjacent column heights."""
    return int(np.sum(np.abs(np.diff(heights))))


def aggregate_height(heights: np.ndarray) -> int:
    return int(np.sum(heights))


def max_height(heights: np.ndarray) -> int:
    return int(np.max(heights)) if len(heights) else 0


def board_metrics(board: np.ndarray) -> dict:
    """Compute standard board metrics (heights, aggregate height, holes, bumpiness, ...)."""
    engine_heights = _column_heights(board)
    return {
        "heights": engine_heights,
        "aggregate_height": aggregate_height(engine_heights),
        "holes": count_holes(board),
        "bumpiness": bumpiness(engine_heights),
        "max_height": max_height(engine_heights),
    }


def _column_heights(board: np.ndarray) -> np.ndarray:
    h = board.shape[0]
    filled = board != 0
    top = np.where(filled.any(axis=0), filled.argmax(axis=0), h)
    return (h - top).astype(np.float32)


def one_hot_piece(piece: PieceType, n: int = 7) -> np.ndarray:
    v = np.zeros(n, dtype=np.float32)
    v[int(piece)] = 1.0
    return v


def observation_vector(
    engine: TetrisEngine,
    board: Optional[np.ndarray] = None,
    lines_just_cleared: int = 0,
) -> np.ndarray:
    """
    Flat observation used by the Gymnasium environment.

    Layout:
      - board occupancy (H*W)
      - current piece one-hot (7)
      - next piece one-hot (7)
      - normalized column heights (W)
      - aggregate_height / (H*W)
      - holes / (H*W)
      - bumpiness / (H*W)
      - max_height / H
      - lines_just_cleared / 4
    """
    b = engine.board if board is None else board
    h, w = b.shape
    metrics = board_metrics(b)
    heights = metrics["heights"] / float(h)

    parts = [
        (b != 0).astype(np.float32).ravel(),
        one_hot_piece(engine.current_piece),
        one_hot_piece(engine.next_piece),
        heights.astype(np.float32),
        np.array(
            [
                metrics["aggregate_height"] / float(h * w),
                metrics["holes"] / float(h * w),
                metrics["bumpiness"] / float(h * w),
                metrics["max_height"] / float(h),
                lines_just_cleared / 4.0,
            ],
            dtype=np.float32,
        ),
    ]
    return np.concatenate(parts)


def observation_size(width: int = BOARD_WIDTH, height: int = BOARD_HEIGHT) -> int:
    return height * width + 7 + 7 + width + 5


def state_action_features(
    engine: TetrisEngine,
    placement: Placement,
    board: Optional[np.ndarray] = None,
    before: Optional[dict] = None,
    feature_set: str = "v1",
) -> np.ndarray:
    """
    Features for a candidate placement (resulting board + piece info).

    Used by the DQN to score each legal action independently.
    Includes resulting-board metrics and current/next piece identity.
    """
    b = engine.board if board is None else board
    new_board, lines_cleared, _ = engine.simulate_placement(placement, b)
    metrics = board_metrics(new_board)
    h, w = new_board.shape
    heights = metrics["heights"] / float(h)

    # Delta features help the network compare before/after. ``before`` (the
    # metrics of ``b``) may be passed in by batch callers to avoid recomputation.
    if before is None:
        before = board_metrics(b)

    parts = [
        (new_board != 0).astype(np.float32).ravel(),
        one_hot_piece(placement.piece),
        one_hot_piece(engine.next_piece),
        heights.astype(np.float32),
        np.array(
            [
                metrics["aggregate_height"] / float(h * w),
                metrics["holes"] / float(h * w),
                metrics["bumpiness"] / float(h * w),
                metrics["max_height"] / float(h),
                lines_cleared / 4.0,
                (metrics["holes"] - before["holes"]) / float(h * w),
                (metrics["aggregate_height"] - before["aggregate_height"]) / float(h * w),
                (metrics["bumpiness"] - before["bumpiness"]) / float(h * w),
            ],
            dtype=np.float32,
        ),
    ]
    if feature_set != "v1":
        check_feature_set(feature_set)
        parts.append(score_features(new_board, metrics["heights"]))
    return np.concatenate(parts)


def state_action_feature_size(
    width: int = BOARD_WIDTH, height: int = BOARD_HEIGHT, feature_set: str = "v1"
) -> int:
    check_feature_set(feature_set)
    return height * width + 7 + 7 + width + 8 + (N_SCORE_FEATURES if feature_set == "v2" else 0)


def placement_feature_batch(
    engine: TetrisEngine,
    placements: list[Placement],
    board: Optional[np.ndarray] = None,
    feature_set: str = "v1",
) -> np.ndarray:
    """Stack state-action features for a list of placements. Shape (N, F)."""
    if not placements:
        return np.zeros(
            (0, state_action_feature_size(engine.width, engine.height, feature_set)), dtype=np.float32
        )
    b = engine.board if board is None else board
    before = board_metrics(b)
    return np.stack(
        [state_action_features(engine, p, b, before, feature_set) for p in placements], axis=0
    )


# --------------------------------------------------------------------------
# Feature-set versions. "v1" = the original 232-d layout (all old checkpoints).
# "v2" = v1 + N_SCORE_FEATURES board features aimed at scoring (multi-line
# clears), appended at the END so the v1 block keeps its indices. The version
# is stored in the DQN checkpoint config (DQNConfig.feature_set); checkpoints
# without it are v1.
# --------------------------------------------------------------------------

FEATURE_SETS: tuple[str, ...] = ("v1", "v2")
SCORE_FEATURE_NAMES: tuple[str, ...] = (
    "max_well_depth/20",     # deepest single-column well
    "sum_well_depth/200",    # sum of all column well depths
    "row_transitions/200",   # filled<->empty changes along rows (walls count as filled)
    "col_transitions/200",   # filled<->empty changes down columns (floor counts as filled)
    "ready_rows/4",          # rows a vertical I dropped into the best column would clear now (cap 4)
    "tetris_ready",          # 1 if that number is >= 4 (a 4-deep well with full rows beside it)
)
N_SCORE_FEATURES = len(SCORE_FEATURE_NAMES)


def check_feature_set(feature_set: str) -> None:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature_set {feature_set!r}; expected one of {FEATURE_SETS}")


def well_depths(heights: np.ndarray, wall_height: Optional[float] = None) -> np.ndarray:
    """Per-column well depth: how far a column sits below BOTH neighbours
    (min(left, right) - h, floored at 0). Walls count as ``wall_height``
    (default: as tall as the board), so an edge column next to a tall stack is a well."""
    h = np.asarray(heights, dtype=np.float64)
    wall = float(BOARD_HEIGHT if wall_height is None else wall_height)
    padded = np.concatenate([[wall], h, [wall]])
    return np.maximum(0.0, np.minimum(padded[:-2], padded[2:]) - h)


def row_transitions(board: np.ndarray) -> int:
    filled = board != 0
    h = filled.shape[0]
    walled = np.concatenate([np.ones((h, 1), bool), filled, np.ones((h, 1), bool)], axis=1)
    return int(np.count_nonzero(walled[:, 1:] != walled[:, :-1]))


def column_transitions(board: np.ndarray) -> int:
    filled = board != 0
    w = filled.shape[1]
    floored = np.concatenate([filled, np.ones((1, w), bool)], axis=0)
    return int(np.count_nonzero(floored[1:] != floored[:-1]))


def ready_rows(board: np.ndarray) -> int:
    """Max over columns c of the number of consecutive rows, starting just above
    column c's surface, that are full except for column c, i.e. lines a vertical
    I-piece dropped into c would clear right now (capped at 4)."""
    filled = board != 0
    h, w = filled.shape
    top = np.where(filled.any(axis=0), filled.argmax(axis=0), h)
    others_full = filled.sum(axis=1)  # cells filled per row
    best = 0
    for c in range(w):
        k = 0
        r = top[c] - 1
        while r >= 0 and k < 4 and not filled[r, c] and others_full[r] == w - 1:
            k += 1
            r -= 1
        best = max(best, k)
        if best == 4:
            break
    return best


def score_features(board: np.ndarray, heights: Optional[np.ndarray] = None) -> np.ndarray:
    """The N_SCORE_FEATURES extra (v2) features of a board, normalised."""
    if heights is None:
        heights = _column_heights(board)
    wells = well_depths(heights)
    rr = ready_rows(board)
    cells = float(board.shape[0] * board.shape[1])
    return np.array(
        [
            wells.max() / float(board.shape[0]),
            wells.sum() / cells,
            row_transitions(board) / cells,
            column_transitions(board) / cells,
            rr / 4.0,
            float(rr >= 4),
        ],
        dtype=np.float32,
    )
