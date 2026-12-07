"""
The vectorised engine / feature code must be bit-identical to the original
row-by-row implementations, which are kept here verbatim as references.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pytest

from tetris_rl.engine import (
    PieceType,
    Placement,
    TetrisEngine,
    clear_lines,
    get_shape,
    shape_min_col,
)
from tetris_rl.environment import TetrisEnv
from tetris_rl.features import (
    _column_heights,
    count_holes,
    placement_feature_batch,
    state_action_features,
)

# ----------------------------------------------------------------- references


def ref_collides(eng, cells, b):
    for r, c in cells:
        if c < 0 or c >= eng.width or r >= eng.height:
            return True
        if r >= 0 and b[r, c] != 0:
            return True
    return False


def ref_hard_drop_row(eng, piece, rotation, col, b) -> Optional[int]:
    cells0 = eng.cells_at(piece, rotation, 0, col)
    for _, c in cells0:
        if c < 0 or c >= eng.width:
            return None
    row = -max(dr for dr, _ in get_shape(piece, rotation))
    while ref_collides(eng, eng.cells_at(piece, rotation, row, col), b):
        row -= 1
        if row < -4:
            return None
    while True:
        next_row = row + 1
        if ref_collides(eng, eng.cells_at(piece, rotation, next_row, col), b):
            final = eng.cells_at(piece, rotation, row, col)
            if ref_collides(eng, final, b):
                return None
            return row
        row = next_row
        if row > eng.height:
            return None


def ref_enumerate(eng, p, b) -> List[Placement]:
    out, seen = [], set()
    for rot in range(4):
        shape = get_shape(p, rot)
        min_c = shape_min_col(shape)
        max_c = max(c for _, c in shape)
        for col in range(-min_c, eng.width - max_c):
            landing = ref_hard_drop_row(eng, p, rot, col, b)
            if landing is None:
                continue
            cells = eng.cells_at(p, rot, landing, col)
            if not all(r >= 0 for r, _ in cells):
                continue
            key = tuple(sorted(cells))
            if key in seen:
                continue
            seen.add(key)
            out.append(Placement(rotation=rot, column=col, piece=p))
    return out


def ref_clear_lines(board) -> Tuple[int, np.ndarray]:
    h, w = board.shape
    keep = [r for r in range(h) if not np.all(board[r] != 0)]
    cleared = h - len(keep)
    if cleared == 0:
        return 0, board
    nb = np.zeros_like(board)
    nb[cleared:] = board[keep]
    return cleared, nb


def ref_count_holes(board) -> int:
    h, w = board.shape
    holes = 0
    for c in range(w):
        seen = False
        for r in range(h):
            if board[r, c] != 0:
                seen = True
            elif seen:
                holes += 1
    return holes


def ref_heights(board) -> np.ndarray:
    h, w = board.shape
    out = np.zeros(w, dtype=np.float32)
    for c in range(w):
        f = np.where(board[:, c] != 0)[0]
        out[c] = 0.0 if len(f) == 0 else float(h - int(f[0]))
    return out


# ----------------------------------------------------------------- boards


def random_boards(n: int, seed: int = 0):
    """Ragged random stacks with holes, overhangs, near-full rows, tall columns."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        b = np.zeros((20, 10), dtype=np.int8)
        heights = rng.integers(0, 21, size=10)
        if rng.random() < 0.3:
            heights = np.minimum(heights, rng.integers(0, 8))
        for c in range(10):
            for r in range(20 - heights[c], 20):
                if rng.random() < 0.85:
                    b[r, c] = rng.integers(1, 8)
        if rng.random() < 0.3:  # some full rows
            for r in rng.integers(10, 20, size=rng.integers(1, 4)):
                b[r, :] = 1
        yield b


def test_hard_drop_and_enumeration_match_reference():
    eng = TetrisEngine(seed=0)
    n_checked = 0
    for b in random_boards(400, seed=1):
        for p in PieceType:
            for rot in range(4):
                for col in range(-3, 12):
                    assert eng.hard_drop_row(p, rot, col, b) == ref_hard_drop_row(eng, p, rot, col, b)
                    n_checked += 1
            assert eng.enumerate_placements(p, b) == ref_enumerate(eng, p, b)
    assert n_checked > 100_000


def test_clear_lines_holes_heights_match_reference():
    for b in random_boards(300, seed=2):
        n1, b1 = clear_lines(b.copy())
        n2, b2 = ref_clear_lines(b.copy())
        assert n1 == n2 and np.array_equal(b1, b2)
        assert count_holes(b) == ref_count_holes(b)
        assert np.array_equal(_column_heights(b), ref_heights(b))
        assert _column_heights(b).dtype == np.float32


def test_feature_batch_matches_per_placement_features():
    eng = TetrisEngine(seed=3)
    for b in random_boards(50, seed=4):
        pl = eng.enumerate_placements(eng.current_piece, b)
        if not pl:
            continue
        batch = placement_feature_batch(eng, pl, b)
        single = np.stack([state_action_features(eng, p, b) for p in pl])
        assert np.array_equal(batch, single)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_full_games_match_reference_engine(seed):
    """Random-policy games: legal sets, boards, scores agree with the reference at every step."""
    env = TetrisEnv(seed=seed)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    steps = 0
    while not env.engine.game_over and steps < 400:
        eng = env.engine
        assert env.legal_placements() == ref_enumerate(eng, eng.current_piece, eng.board)
        a = int(rng.integers(0, len(env.legal_placements())))
        pl = env.legal_placements()[a]
        # reference simulate
        b = eng.board.copy()
        landing = ref_hard_drop_row(eng, pl.piece, pl.rotation, pl.column, b)
        for r, c in eng.cells_at(pl.piece, pl.rotation, landing, pl.column):
            if r >= 0:
                b[r, c] = int(pl.piece) + 1
        n_ref, b_ref = ref_clear_lines(b)
        sim_b, sim_n, _ = eng.simulate_placement(pl)
        assert sim_n == n_ref and np.array_equal(sim_b, b_ref)
        env.step(a)
        if not env.engine.game_over:
            assert np.array_equal(env.engine.board, b_ref)
        steps += 1
    assert steps > 10


def test_enumeration_cache_sees_in_place_board_edits():
    eng = TetrisEngine(seed=5)
    first = eng.enumerate_placements()
    eng.board[19, :] = 1
    eng.board[19, 0] = 0
    eng.board[0:19, 5] = 1  # tall wall -> fewer placements
    second = eng.enumerate_placements()
    assert second == ref_enumerate(eng, eng.current_piece, eng.board)
    assert second != first
    second.clear()  # callers get a copy; mutating it must not corrupt the cache
    assert eng.enumerate_placements() == ref_enumerate(eng, eng.current_piece, eng.board)
