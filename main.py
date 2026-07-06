"""Gomoku bot ported from github.com/xkien2k4/gomoku-ai (author: xkien2k4).

Source: ai/minimax.py -- the minimax + alpha-beta variant (the repo also ships an
MCTS bot in ai/mcts.py, which is NOT ported here per instructions).

Algorithm: depth-limited minimax with alpha-beta pruning. The static evaluation
scores a fixed set of run-length substring patterns over every ROW and COLUMN of
the board (see `evaluate`). Candidate moves are empty cells within 2 of any stone.
The top-level driver (`ai_move`) plays each candidate then searches to depth 2,
so the effective search is ~3 plies.

Faithful to source. Notes / flags:
  * The source's `get_all_lines` scans ROWS and COLUMNS ONLY -- it does NOT look at
    diagonals, so like the original this port is blind to diagonal threats. Kept
    faithful on purpose.
  * Source hard-codes AI=2 / PLAYER=1; here the pattern table is rebuilt from the
    actual (me, opp) stones so it works for either color.
  * Candidate moves are capped to the top `CAND_CAP` by a cheap 1-ply score at each
    node (the source explored every neighbored empty cell, which is ~37s/move on a
    full board). Kept depth 2. This is the only speed change; eval/weights faithful.
"""

import math

SIZE = 15
CAND_CAP = 12


def _stones(color):
    me = 1 if color == "black" else 2
    return me, (2 if me == 1 else 1)


def _patterns(me, opp):
    m, o, e = str(me), str(opp), "0"
    # (substring, score) -- mirrors the source's `patterns` list, generalized to (me, opp).
    return [
        (m * 5, 100000),
        (e + m * 4 + e, 10000),
        (e + m * 3 + e, 2000),
        (e + m * 2 + e, 500),
        (e + o * 4 + e, -9000),
        (o * 5, -100000),
        (e + o * 3 + e, -1500),
        (e + o * 2 + e, -300),
    ]


def _all_lines(grid):
    lines = []
    for r in range(SIZE):
        lines.append(grid[r])
    for c in range(SIZE):
        lines.append([grid[r][c] for r in range(SIZE)])
    return lines


def _evaluate(grid, patterns):
    score = 0
    for line in _all_lines(grid):
        s = "".join(map(str, line))
        for p, v in patterns:
            score += s.count(p) * v
    return score


def _candidates(grid):
    moves = set()
    for r in range(SIZE):
        for c in range(SIZE):
            if grid[r][c] != 0:
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < SIZE and 0 <= cc < SIZE and grid[rr][cc] == 0:
                            moves.add((rr, cc))
    return list(moves) if moves else [(7, 7)]


def _local_score(grid, r, c, stone):
    """Cheap potential of playing `stone` at (r,c): run-length it extends."""
    total = 0
    for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
        run = 0
        for sgn in (1, -1):
            rr, cc = r + dr * sgn, c + dc * sgn
            while 0 <= rr < SIZE and 0 <= cc < SIZE and grid[rr][cc] == stone:
                run += 1
                rr += dr * sgn
                cc += dc * sgn
        total += (run + 1) ** 2
    return total


def _ordered(grid, me, opp, cap):
    cands = _candidates(grid)
    if len(cands) <= cap:
        return cands
    cands.sort(key=lambda rc: _local_score(grid, rc[0], rc[1], me)
               + _local_score(grid, rc[0], rc[1], opp), reverse=True)
    return cands[:cap]


def _minimax(grid, depth, a, b, is_max, me, opp, patterns):
    if depth == 0:
        return _evaluate(grid, patterns)
    moves = _ordered(grid, me, opp, CAND_CAP)
    if is_max:
        best = -math.inf
        for r, c in moves:
            grid[r][c] = me
            val = _minimax(grid, depth - 1, a, b, False, me, opp, patterns)
            grid[r][c] = 0
            best = max(best, val)
            a = max(a, best)
            if b <= a:
                break
        return best
    else:
        best = math.inf
        for r, c in moves:
            grid[r][c] = opp
            val = _minimax(grid, depth - 1, a, b, True, me, opp, patterns)
            grid[r][c] = 0
            best = min(best, val)
            b = min(b, best)
            if b <= a:
                break
        return best


def get_move(board, color):
    try:
        me, opp = _stones(color)
        patterns = _patterns(me, opp)
        grid = [row[:] for row in board]

        best = -math.inf
        move = None
        for r, c in _ordered(grid, me, opp, CAND_CAP):
            grid[r][c] = me
            val = _minimax(grid, 2, -math.inf, math.inf, False, me, opp, patterns)
            grid[r][c] = 0
            if val > best:
                best = val
                move = (r, c)
        if move is not None and board[move[0]][move[1]] == 0:
            return move
    except Exception:
        pass
    # Safe fallback: center if empty, else first empty cell.
    if board[7][7] == 0:
        return (7, 7)
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                return (r, c)
    return (0, 0)
