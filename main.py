"""Gomoku bot ported from github.com/husus/gomokuAI-py (author: husus, MIT).

Source: source/AI.py (GomokuAI.alphaBetaPruning) + source/utils.py
(create_pattern_dict). Algorithm: minimax with alpha-beta pruning driven by a rich
shape-pattern evaluation (long-5 / live-4 / go-4 / live-3 / sleep-3 / live-2 /
sleep-2 / dead shapes), scanned in all 4 orientations (H / V / both diagonals).

Board mapping: me -> +1, opp -> -1, empty -> 0 (matches the source's boardMap:
1 = AI, -1 = human). Positive score favors `me` (the maximizing player).

Faithful to source's evaluation weights and search shape. Notes / flags:
  * DROPPED Zobrist hashing + transposition table (utils.init_zobrist /
    update_TTable) -- correctness-neutral speedup, not needed for the ladder.
  * The source evaluates INCREMENTALLY (value diff of patterns crossing the last
    move, via countPattern/evaluate). Reimplemented as an equivalent FULL-BOARD
    pattern scan using the same patternDict weights -- same weights, simpler and
    stateless. Preserves relative move strength.
  * Search depth reduced from 3 to 2 and candidate moves capped (top-12 by a cheap
    1-ply local run score) to keep each move well under a second. Candidate set =
    empty cells 1 step from any stone (matches updateBound's 8-neighborhood).
  * Patterns/lines are matched via C-level str.count (me->'1', opp->'2',
    empty->'0'); same weights, much faster than a Python sliding window.
"""

import math

N = 15
DEPTH = 2
CAND_CAP = 12


def _create_pattern_dict():
    """Verbatim port of utils.create_pattern_dict (x=+1 -> me, x=-1 -> opp)."""
    x = -1
    pd = {}
    while x < 2:
        y = -x
        pd[(x, x, x, x, x)] = 1000000 * x
        pd[(0, x, x, x, x, 0)] = 100000 * x
        pd[(0, x, x, x, 0, x, 0)] = 100000 * x
        pd[(0, x, 0, x, x, x, 0)] = 100000 * x
        pd[(0, x, x, 0, x, x, 0)] = 100000 * x
        pd[(0, x, x, x, x, y)] = 10000 * x
        pd[(y, x, x, x, x, 0)] = 10000 * x
        pd[(y, x, x, x, x, y)] = -10 * x
        pd[(0, x, x, x, 0)] = 1000 * x
        pd[(0, x, 0, x, x, 0)] = 1000 * x
        pd[(0, x, x, 0, x, 0)] = 1000 * x
        pd[(0, 0, x, x, x, y)] = 100 * x
        pd[(y, x, x, x, 0, 0)] = 100 * x
        pd[(0, x, 0, x, x, y)] = 100 * x
        pd[(y, x, x, 0, x, 0)] = 100 * x
        pd[(0, x, x, 0, x, y)] = 100 * x
        pd[(y, x, 0, x, x, 0)] = 100 * x
        pd[(x, 0, 0, x, x)] = 100 * x
        pd[(x, x, 0, 0, x)] = 100 * x
        pd[(x, 0, x, 0, x)] = 100 * x
        pd[(y, 0, x, x, x, 0, y)] = 100 * x
        pd[(y, x, x, x, y)] = -10 * x
        pd[(0, 0, x, x, 0)] = 100 * x
        pd[(0, x, x, 0, 0)] = 100 * x
        pd[(0, x, 0, x, 0)] = 100 * x
        pd[(0, x, 0, 0, x, 0)] = 100 * x
        pd[(0, 0, 0, x, x, y)] = 10 * x
        pd[(y, x, x, 0, 0, 0)] = 10 * x
        pd[(0, 0, x, 0, x, y)] = 10 * x
        pd[(y, x, 0, x, 0, 0)] = 10 * x
        pd[(0, x, 0, 0, x, y)] = 10 * x
        pd[(y, x, 0, 0, x, 0)] = 10 * x
        pd[(x, 0, 0, 0, x)] = 10 * x
        pd[(y, 0, x, 0, x, 0, y)] = 10 * x
        pd[(y, 0, x, x, 0, 0, y)] = 10 * x
        pd[(y, 0, 0, x, x, 0, y)] = 10 * x
        pd[(y, x, x, y)] = -10 * x
        x += 2
    return pd


# Map pattern ints (1=me, -1=opp, 0=empty) to single chars for str.count matching.
_CH = {1: "1", -1: "2", 0: "0"}
_PATTERNS = [("".join(_CH[v] for v in k), s)
             for k, s in _create_pattern_dict().items()]


def _line_strings(grid):
    """All rows/cols/diagonals of the grid as char strings (1=me,2=opp,0=empty)."""
    lines = []
    for r in range(N):
        lines.append("".join(_CH[v] for v in grid[r]))
    for c in range(N):
        lines.append("".join(_CH[grid[r][c]] for r in range(N)))
    for start in range(-(N - 1), N):
        chars = [_CH[grid[r][r - start]] for r in range(N) if 0 <= r - start < N]
        if len(chars) >= 4:
            lines.append("".join(chars))
    for start in range(0, 2 * N - 1):
        chars = [_CH[grid[r][start - r]] for r in range(N) if 0 <= start - r < N]
        if len(chars) >= 4:
            lines.append("".join(chars))
    return lines


def _evaluate(grid):
    score = 0
    for line in _line_strings(grid):
        for pat, val in _PATTERNS:
            if pat in line:
                score += line.count(pat) * val
    return score


def _candidates(grid):
    cells = set()
    any_stone = False
    for r in range(N):
        for c in range(N):
            if grid[r][c] != 0:
                any_stone = True
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < N and 0 <= cc < N and grid[rr][cc] == 0:
                            cells.add((rr, cc))
    if not any_stone:
        return [(7, 7)]
    return list(cells)


def _local_score(grid, r, c, stone):
    """Cheap run-length potential of placing `stone` at (r,c) -- ordering only."""
    total = 0
    for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
        run = 0
        for sgn in (1, -1):
            rr, cc = r + dr * sgn, c + dc * sgn
            while 0 <= rr < N and 0 <= cc < N and grid[rr][cc] == stone:
                run += 1
                rr += dr * sgn
                cc += dc * sgn
        total += (run + 1) ** 2
    return total


def _ordered_candidates(grid, stone, cap):
    cands = _candidates(grid)
    if len(cands) <= cap:
        return cands
    # order by combined self/opponent potential so strong cells are searched first
    cands.sort(key=lambda rc: _local_score(grid, rc[0], rc[1], 1)
               + _local_score(grid, rc[0], rc[1], -1), reverse=True)
    return cands[:cap]


def _alphabeta(grid, depth, alpha, beta, maximizing):
    if depth <= 0:
        return _evaluate(grid)
    stone = 1 if maximizing else -1
    moves = _ordered_candidates(grid, stone, CAND_CAP)
    if maximizing:
        best = -math.inf
        for r, c in moves:
            grid[r][c] = 1
            val = _alphabeta(grid, depth - 1, alpha, beta, False)
            grid[r][c] = 0
            best = max(best, val)
            alpha = max(alpha, best)
            if beta <= alpha:
                break
        return best
    else:
        best = math.inf
        for r, c in moves:
            grid[r][c] = -1
            val = _alphabeta(grid, depth - 1, alpha, beta, True)
            grid[r][c] = 0
            best = min(best, val)
            beta = min(beta, best)
            if beta <= alpha:
                break
        return best


def get_move(board, color):
    try:
        me = 1 if color == "black" else 2
        opp = 2 if me == 1 else 1
        # map to source convention: me -> +1, opp -> -1
        grid = [[1 if v == me else (-1 if v == opp else 0) for v in row] for row in board]

        best = -math.inf
        move = None
        for r, c in _ordered_candidates(grid, 1, CAND_CAP):
            grid[r][c] = 1
            val = _alphabeta(grid, DEPTH - 1, -math.inf, math.inf, False)
            grid[r][c] = 0
            if val > best:
                best = val
                move = (r, c)
        if move is not None and board[move[0]][move[1]] == 0:
            return move
    except Exception:
        pass
    if board[7][7] == 0:
        return (7, 7)
    for r in range(N):
        for c in range(N):
            if board[r][c] == 0:
                return (r, c)
    return (0, 0)
